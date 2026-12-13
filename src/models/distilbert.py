"""Head-and-tail DistilBERT fine-tuning for binary classification."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from src.training import epoch_metrics


def tokenize_head_tail(texts: list[str], tokenizer, max_len: int) -> list[list[int]]:
    """Split the token budget equally between head and tail after reserving CLS and SEP."""
    encoded = tokenizer(texts, add_special_tokens=False, return_attention_mask=False, verbose=False)
    budget = max_len - 2
    head_len = (budget + 1) // 2
    tail_len = budget - head_len
    sequences = []
    for ids in encoded["input_ids"]:
        if len(ids) > budget:
            ids = ids[:head_len] + ids[len(ids) - tail_len:]
        sequences.append([tokenizer.cls_token_id, *ids, tokenizer.sep_token_id])
    return sequences


class DistilBERTDataset(Dataset):
    def __init__(self, texts: Iterable[str], tokenizer, max_len: int, labels=None):
        texts = list(texts)
        self.sequences = []
        for start in range(0, len(texts), 256):
            self.sequences.extend(tokenize_head_tail(texts[start:start + 256], tokenizer, max_len))
        self.labels = None if labels is None else list(labels)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> dict:
        sample = {"input_ids": self.sequences[index]}
        if self.labels is not None:
            sample["labels"] = int(self.labels[index])
        return sample


def make_loader(texts: Iterable[str], tokenizer, config: dict, labels=None, *, shuffle: bool = False) -> DataLoader:
    max_len = config["max_len"]
    dataset = DistilBERTDataset(texts, tokenizer, max_len, labels)
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8 if max_len % 8 == 0 else None)
    return DataLoader(dataset, batch_size=config["batch_size"], shuffle=shuffle, collate_fn=collator)


@torch.inference_mode()
def score_distilbert(model, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, float]:
    """Score emails in split order and compute the mean loss for labeled data."""
    model.eval()
    probabilities = []
    loss_sum = 0.0
    for batch in loader:
        outputs = model(**{key: value.to(device) for key, value in batch.items()})
        scores = outputs.logits.float().softmax(dim=-1)[:, 1]
        probabilities.extend(scores.cpu().tolist())
        if outputs.loss is not None:
            loss_sum += outputs.loss.item() * len(scores)
    mean_loss = loss_sum / len(probabilities) if len(probabilities) else 0.0
    return np.asarray(probabilities), mean_loss


def train_distilbert(train: pd.DataFrame, val: pd.DataFrame, config: dict, device: torch.device, model_dir: Path):
    """Fine-tune with linear warmup and save each new best validation checkpoint."""
    tokenizer = AutoTokenizer.from_pretrained(config["pretrained_model"])
    tokenizer.save_pretrained(model_dir)
    train_loader = make_loader(train["text_clean"], tokenizer, config, train["label"], shuffle=True)
    val_loader = make_loader(val["text_clean"], tokenizer, config, val["label"])
    model = AutoModelForSequenceClassification.from_pretrained(config["pretrained_model"], num_labels=2)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"],
    )
    total_steps = len(train_loader) * config["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(config["warmup_fraction"] * total_steps), num_training_steps=total_steps,
    )
    use_amp = config["fp16"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = []
    best_score = -1.0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        loss_sum = 0.0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # A reduced scale means AMP skipped the update after finding nonfinite gradients.
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
            loss_sum += loss.item() * len(batch["labels"])

        probabilities, val_loss = score_distilbert(model, val_loader, device)
        record = epoch_metrics(epoch, loss_sum / len(train), val_loss, val["label"], probabilities)
        history.append(record)
        if record["val_pr_auc"] > best_score:
            best_score = record["val_pr_auc"]
            model.save_pretrained(model_dir)

    del scheduler, optimizer, model
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    return model, tokenizer, history
