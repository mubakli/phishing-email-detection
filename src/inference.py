"""Load saved models and score the canonical output of src.preprocess.clean_text."""

import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import yaml


class Predictor(ABC):
    """A binary phishing predictor with a threshold selected on validation data."""

    def __init__(self, threshold: float):
        self.threshold = threshold

    @abstractmethod
    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Return one phishing probability for each preprocessed email."""


class _TfidfPredictor(Predictor):
    def __init__(self, model_dir: Path, threshold: float):
        super().__init__(threshold)
        import joblib

        self.model = joblib.load(model_dir / "pipeline.joblib")

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.model.predict_proba(texts)[:, 1] if texts else np.empty(0)


class BiLSTMPredictor(Predictor):
    """Expose the BiLSTM's token-level attention alongside its predictions."""

    def __init__(self, model_dir: Path, config: dict, threshold: float):
        super().__init__(threshold)
        import torch

        from src.models.bilstm import BiLSTM
        from src.training import resolve_device

        self.config = config
        self.vocab = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
        self.device = resolve_device()
        self.model = BiLSTM(len(self.vocab), config)
        self.model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True))
        self.model.to(self.device).eval()

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        from src.models.bilstm import make_loader, score_bilstm

        loader = make_loader(texts, self.vocab, self.config)
        probabilities, _ = score_bilstm(self.model, loader, self.device)
        return probabilities

    def explain(self, text: str) -> list[tuple[str, float]]:
        """Return the retained tokens in order with their normalized attention weights."""
        import torch

        from src.models.bilstm import encode_text

        tokens, ids = encode_text(text, self.vocab, self.config["max_len"], self.config["head_len"])
        input_ids = torch.tensor([ids], device=self.device)
        lengths = torch.tensor([len(ids)])
        with torch.inference_mode():
            _, weights = self.model(input_ids, lengths, return_attention=True)
        return list(zip(tokens, weights[0].cpu().tolist()))


class _DistilBERTPredictor(Predictor):
    def __init__(self, model_dir: Path, config: dict, threshold: float):
        super().__init__(threshold)
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from src.training import resolve_device

        self.config = config
        self.device = resolve_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        from src.models.distilbert import make_loader, score_distilbert

        loader = make_loader(texts, self.tokenizer, self.config)
        probabilities, _ = score_distilbert(self.model, loader, self.device)
        return probabilities


def load_model(run_name: str) -> Predictor:
    """Load a run's weights and validation threshold from models/ and results/."""
    model_dir = Path("models") / run_name
    config = yaml.safe_load((model_dir / "config.yaml").read_text(encoding="utf-8"))
    threshold_path = Path("results") / run_name / "threshold.json"
    threshold = float(json.loads(threshold_path.read_text(encoding="utf-8"))["threshold"])

    if config["model"] == "tfidf_lr":
        return _TfidfPredictor(model_dir, threshold)
    if config["model"] == "bilstm":
        return BiLSTMPredictor(model_dir, config, threshold)
    if config["model"] == "distilbert":
        return _DistilBERTPredictor(model_dir, config, threshold)
    raise ValueError(f"Unknown model type: {config['model']}")
