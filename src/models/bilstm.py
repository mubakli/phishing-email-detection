"""Word-level bidirectional LSTM with additive attention."""

from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset

from src.training import epoch_metrics

PAD = "<pad>"
UNK = "<unk>"


def build_vocab(texts: Iterable[str], min_freq: int, max_vocab: int) -> dict[str, int]:
    """Build a frequency-ordered training vocabulary with stable token IDs."""
    counts = Counter(token for text in texts for token in text.split())
    counts.pop(PAD, None)
    counts.pop(UNK, None)
    tokens = sorted(
        (token for token, count in counts.items() if count >= min_freq),
        key=lambda token: (-counts[token], token),
    )
    return {token: index for index, token in enumerate([PAD, UNK, *tokens[:max_vocab - 2]])}


def encode_text(text: str, vocab: dict[str, int], max_len: int, head_len: int) -> tuple[list[str], list[int]]:
    """Keep the start and end of a long email, with one token for an empty email."""
    tokens = text.split() or [UNK]
    if len(tokens) > max_len:
        tail_len = max_len - head_len
        tokens = tokens[:head_len] + tokens[len(tokens) - tail_len:]
    return tokens, [vocab.get(token, vocab[UNK]) for token in tokens]


class BiLSTMDataset(Dataset):
    def __init__(self, texts: Iterable[str], vocab: dict[str, int], config: dict, labels=None):
        self.sequences = [encode_text(text, vocab, config["max_len"], config["head_len"])[1] for text in texts]
        self.labels = None if labels is None else list(labels)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> dict:
        sample = {"input_ids": self.sequences[index]}
        if self.labels is not None:
            sample["labels"] = self.labels[index]
        return sample


def _collate(samples: list[dict]) -> dict[str, Tensor]:
    sequences = [torch.tensor(sample["input_ids"], dtype=torch.long) for sample in samples]
    batch = {
        "input_ids": pad_sequence(sequences, batch_first=True, padding_value=0),
        "lengths": torch.tensor([len(sequence) for sequence in sequences]),
    }
    if "labels" in samples[0]:
        batch["labels"] = torch.tensor([sample["labels"] for sample in samples], dtype=torch.float32)
    return batch


def make_loader(
    texts: Iterable[str], vocab: dict[str, int], config: dict, labels=None, *, shuffle: bool = False,
) -> DataLoader:
    dataset = BiLSTMDataset(texts, vocab, config, labels)
    return DataLoader(dataset, batch_size=config["batch_size"], shuffle=shuffle, collate_fn=_collate)


class BiLSTM(nn.Module):
    def __init__(self, vocab_size: int, config: dict):
        super().__init__()
        embedding_dim = config["embedding_dim"]
        hidden_size = config["hidden_size"]
        num_layers = config["num_layers"]
        dropout = config["dropout"]
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.encoder = nn.LSTM(
            embedding_dim,
            hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        self.attention = nn.Sequential(
            nn.Linear(2 * hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1, bias=False),
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * hidden_size, 1)

    def forward(self, input_ids: Tensor, lengths: Tensor, *, return_attention: bool = False):
        embeddings = self.dropout(self.embedding(input_ids))
        # Packing keeps padding out of the recurrent state in both directions.
        packed = pack_padded_sequence(embeddings, lengths, batch_first=True, enforce_sorted=False)
        encoded, _ = self.encoder(packed)
        encoded, _ = pad_packed_sequence(encoded, batch_first=True, total_length=input_ids.size(1))
        scores = self.attention(encoded).squeeze(-1)
        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        mask = positions.unsqueeze(0) < lengths.to(input_ids.device).unsqueeze(1)
        weights = scores.masked_fill(~mask, float("-inf")).softmax(dim=1)
        pooled = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
        logits = self.classifier(self.dropout(pooled)).squeeze(-1)
        return (logits, weights) if return_attention else logits


@torch.inference_mode()
def score_bilstm(model: BiLSTM, loader: DataLoader, device: torch.device, criterion=None) -> tuple[np.ndarray, float]:
    """Score emails in split order and optionally compute their mean loss."""
    model.eval()
    probabilities = []
    loss_sum = 0.0
    for batch in loader:
        logits = model(batch["input_ids"].to(device), batch["lengths"])
        probabilities.extend(logits.sigmoid().cpu().tolist())
        if criterion is not None:
            labels = batch["labels"].to(device)
            loss_sum += criterion(logits, labels).item() * len(labels)
    mean_loss = loss_sum / len(probabilities) if len(probabilities) and criterion is not None else 0.0
    return np.asarray(probabilities), mean_loss


def train_bilstm(
    train: pd.DataFrame, val: pd.DataFrame, config: dict, device: torch.device, model_dir: Path,
) -> tuple[BiLSTM, dict[str, int], list[dict]]:
    """Train from scratch and reload the checkpoint with the best validation PR-AUC."""
    vocab = build_vocab(train["text_clean"], config["min_freq"], config["max_vocab"])
    train_loader = make_loader(train["text_clean"], vocab, config, train["label"], shuffle=True)
    val_loader = make_loader(val["text_clean"], vocab, config, val["label"])
    model = BiLSTM(len(vocab), config).to(device)
    positives = int(train["label"].sum())
    pos_weight = torch.tensor((len(train) - positives) / positives, device=device, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    checkpoint = model_dir / "model.pt"

    history = []
    best_score = -1.0
    epochs_without_improvement = 0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        loss_sum = 0.0
        for batch in train_loader:
            labels = batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["input_ids"].to(device), batch["lengths"])
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)

        probabilities, val_loss = score_bilstm(model, val_loader, device, criterion)
        record = epoch_metrics(epoch, loss_sum / len(train), val_loss, val["label"], probabilities)
        history.append(record)
        if record["val_pr_auc"] > best_score:
            best_score = record["val_pr_auc"]
            epochs_without_improvement = 0
            torch.save(model.state_dict(), checkpoint)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config["patience"]:
                print(f"Early stopping at epoch {epoch}")
                break

    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model, vocab, history
