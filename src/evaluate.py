"""Shared split loading, threshold selection, and experiment reporting."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def load_split(config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the committed splits and apply the run's source filters."""
    data_dir = Path(config.get("data_dir", "data"))
    emails = pd.read_parquet(data_dir / "processed" / "emails.parquet")
    emails = emails.set_index("sample_id", drop=False, verify_integrity=True)

    def read_split(name: str) -> pd.DataFrame:
        path = data_dir / "splits" / f"{name}_ids.txt"
        ids = path.read_text(encoding="utf-8").splitlines()
        return emails.loc[ids]

    train, val, test = (read_split(name) for name in ("train", "val", "test"))
    excluded = config.get("train_exclude_sources", [])
    train = train.loc[~train["source"].isin(excluded)]
    val = val.loc[~val["source"].isin(excluded)]

    test_sources = config.get("test_sources")
    if test_sources is not None:
        labels = emails.loc[emails["source"].isin(test_sources), "label"].unique()
        selected = test["source"].isin(test_sources)
        if len(labels) == 1 and labels[0] == 1:
            selected |= test["label"].eq(0)
        test = test.loc[selected]

    return tuple(split.reset_index(drop=True) for split in (train, val, test))


def select_threshold(y_val, p_val) -> float:
    """Maximize validation F1, preferring the candidate with higher recall."""
    labels = np.asarray(y_val)
    probabilities = np.asarray(p_val, dtype=float)
    if len(labels) != len(probabilities) or not len(labels):
        raise ValueError("Expected equally sized, nonempty validation labels and probabilities")
    if not np.any(labels == 1):
        return float(probabilities.max())

    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    # The final precision and recall point has no corresponding threshold.
    precision, recall = precision[:-1], recall[:-1]
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
    best_f1 = np.isclose(f1, f1.max(), rtol=1e-12, atol=1e-15)
    best_recall = recall[best_f1].max()
    return float(thresholds[best_f1 & (recall == best_recall)][-1])


def evaluate(y_true, p, threshold) -> dict:
    """Compute binary metrics, using average precision for PR-AUC."""
    labels = np.asarray(y_true)
    probabilities = np.asarray(p, dtype=float)
    if len(labels) != len(probabilities) or not len(labels):
        raise ValueError("Expected equally sized, nonempty labels and probabilities")
    predictions = probabilities >= threshold
    tn, fp, fn, tp = map(int, confusion_matrix(labels, predictions, labels=[0, 1]).ravel())

    return {
        "accuracy": (tn + tp) / len(labels),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "roc_auc": float(roc_auc_score(labels, probabilities)) if len(np.unique(labels)) == 2 else None,
        "pr_auc": float(average_precision_score(labels, probabilities)) if tp + fn else 0.0,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def save_run(out_dir, config, y_val, p_val, val_df, y_test, p_test, test_df, history=None) -> dict:
    """Select the threshold on validation data and write the run artifacts."""
    from matplotlib import rc_context

    from src import plotstyle

    if len(y_val) != len(p_val) or len(p_val) != len(val_df):
        raise ValueError("Validation labels, probabilities, and rows must have the same length")
    if len(y_test) != len(p_test) or len(p_test) != len(test_df):
        raise ValueError("Test labels, probabilities, and rows must have the same length")

    threshold = select_threshold(y_val, p_val)
    metrics_val = evaluate(y_val, p_val, threshold)
    metrics_test = evaluate(y_test, p_test, threshold)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    for name, data in (
        ("threshold", {"threshold": threshold}),
        ("metrics_val", metrics_val),
        ("metrics_test", metrics_test),
    ):
        (out_dir / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    predictions = test_df[["sample_id", "source"]].assign(
        label=np.asarray(y_test),
        prob=np.asarray(p_test),
        pred=(np.asarray(p_test) >= threshold).astype(int),
    )
    predictions.to_csv(out_dir / "predictions_test.csv", index=False)
    with rc_context():
        plotstyle.apply()
        _plot_test(out_dir, np.asarray(y_test), np.asarray(p_test), metrics_test)
        if history:
            history_df = pd.DataFrame(history)
            history_df.to_csv(out_dir / "history.csv", index=False)
            _plot_history(out_dir, history_df)

    return {"threshold": threshold, "metrics_val": metrics_val, "metrics_test": metrics_test}


def _plot_test(out_dir: Path, labels: np.ndarray, probabilities: np.ndarray, metrics: dict) -> None:
    from matplotlib.figure import Figure

    from src import plotstyle

    figure = Figure(figsize=(5, 4), layout="constrained")
    ax = figure.subplots()
    matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    ax.imshow(matrix, cmap="Blues")
    ax.grid(False)
    for row, column in np.ndindex(matrix.shape):
        value = matrix[row, column]
        color = "white" if value > matrix.max() / 2 else "black"
        ax.text(column, row, str(value), ha="center", va="center", color=color, fontsize=12)
    ax.set(xticks=[0, 1], yticks=[0, 1], title="Test confusion matrix")
    ax.set_xticklabels(["Legitimate", "Phishing"])
    ax.set_yticklabels(["Legitimate", "Phishing"])
    ax.set(xlabel="Predicted label", ylabel="True label")
    figure.savefig(out_dir / "confusion_matrix.png", dpi=150)

    figure = Figure(figsize=(5, 4), layout="constrained")
    ax = figure.subplots()
    if np.any(labels == 1):
        precision, recall, _ = precision_recall_curve(labels, probabilities)
        ax.step(recall, precision, where="post", color=plotstyle.BLUE, label=f"AP = {metrics['pr_auc']:.3f}")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No phishing emails in this split", ha="center")
    ax.set(xlim=(0, 1), ylim=(0, 1.05), xlabel="Recall", ylabel="Precision", title="Test PR curve")
    figure.savefig(out_dir / "pr_curve.png", dpi=150)

    figure = Figure(figsize=(5, 4), layout="constrained")
    ax = figure.subplots()
    if metrics["roc_auc"] is not None:
        fpr, tpr, _ = roc_curve(labels, probabilities)
        ax.plot(fpr, tpr, color=plotstyle.BLUE, label=f"AUC = {metrics['roc_auc']:.3f}")
        ax.plot([0, 1], [0, 1], linestyle="--", color=plotstyle.GREY)
        ax.legend()
    else:
        ax.text(0.5, 0.5, "ROC requires both classes", ha="center")
    ax.set(
        xlim=(0, 1), ylim=(0, 1.05), xlabel="False positive rate",
        ylabel="True positive rate", title="Test ROC curve",
    )
    figure.savefig(out_dir / "roc_curve.png", dpi=150)


def _plot_history(out_dir: Path, history: pd.DataFrame) -> None:
    from matplotlib.figure import Figure

    from src import plotstyle

    figure = Figure(figsize=(9, 4), layout="constrained")
    loss, scores = figure.subplots(1, 2)
    epochs = history["epoch"]
    loss.plot(epochs, history["train_loss"], color=plotstyle.BLUE, marker="o", label="Training")
    loss.plot(epochs, history["val_loss"], color=plotstyle.ORANGE, marker="o", label="Validation")
    loss.set(xlabel="Epoch", ylabel="Loss", xticks=epochs, title="Loss")
    loss.legend()
    scores.plot(epochs, history["val_pr_auc"], color=plotstyle.BLUE, marker="o", label="PR-AUC")
    scores.plot(epochs, history["val_f1"], color=plotstyle.ORANGE, marker="o", label="F1")
    scores.set(xlabel="Epoch", ylim=(0, 1.05), xticks=epochs, title="Validation scores")
    scores.legend()
    figure.savefig(out_dir / "training_curves.png", dpi=150)
