"""Utilities shared by the training entry points."""

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluate import evaluate, load_split, select_threshold


def training_inputs(model_type: str) -> tuple:
    """Read CLI arguments, load splits, and optionally cap the training data."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:N (neural models)")
    parser.add_argument("--max-train-samples", type=int)
    args = parser.parse_args()
    if args.max_train_samples is not None and args.max_train_samples < 2:
        parser.error("--max-train-samples must be at least 2 for binary classification")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["model"] != model_type:
        parser.error(f"{args.config} configures {config['model']}, expected {model_type}")
    train, val, test = load_split(config)
    limit = args.max_train_samples
    if limit is not None:
        config["max_train_samples"] = limit
        if len(train) > limit:
            # Keep both classes represented even in very small smoke runs.
            required = train.groupby("label").sample(n=1, random_state=config["seed"])
            remaining = train.drop(required.index).sample(
                n=limit - len(required), random_state=config["seed"]
            )
            train = pd.concat([required, remaining]).sort_index().reset_index(drop=True)

    print(f"{config['run_name']}: {len(train)} train, {len(val)} validation, {len(test)} test")
    return config, train, val, test, args.device


def model_directory(config: dict) -> Path:
    """Create the run's model directory and persist its configuration."""
    path = Path("models") / config["run_name"]
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def resolve_device(requested: str = "auto"):
    """Prefer CUDA, then MPS, then CPU when auto-selecting a Torch device."""
    import torch

    if requested == "auto":
        if torch.cuda.is_available():
            requested = "cuda"
        elif torch.backends.mps.is_available():
            requested = "mps"
        else:
            requested = "cpu"
    return torch.device(requested)


def seed_torch(seed: int) -> None:
    """Seed the random number generators used by neural training."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def epoch_metrics(epoch: int, train_loss: float, val_loss: float, labels, probabilities) -> dict:
    """Record validation loss and scores at the end of a neural training epoch."""
    metrics = evaluate(labels, probabilities, select_threshold(labels, probabilities))
    print(
        f"Epoch {epoch}: train loss {train_loss:.4f}, validation loss {val_loss:.4f}, "
        f"validation PR-AUC {metrics['pr_auc']:.4f}, F1 {metrics['f1']:.4f}",
        flush=True,
    )
    return {
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_pr_auc": metrics["pr_auc"],
        "val_f1": metrics["f1"],
    }
