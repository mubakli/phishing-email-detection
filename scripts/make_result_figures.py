"""Generate Turkish test-result figures from the run artifacts available locally."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import plotstyle as ps  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
MODEL_NAMES = {"tfidf_lr": "TF-IDF + LR", "bilstm": "BiLSTM", "distilbert": "DistilBERT"}
MAIN_METRICS = {"precision": "Kesinlik", "recall": "Duyarlılık", "f1": "F1", "pr_auc": "PR-AUC"}
CROSS_SETTINGS = {
    "xs_train_nazario": "Nazario → Nigerian",
    "xs_train_nigerian": "Nigerian → Nazario",
    "xs_holdout_ceas": "CEAS hariç tutuldu",
}
CROSS_NOTE = "Eşik doğrulama setinde seçildi; test setine dokunulmadı"


def save_figure(figure: plt.Figure, filename: str) -> None:
    """Write and close a slide-sized figure."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"savefig.bbox": None}):
        figure.savefig(FIGURES / filename)
    plt.close(figure)
    print(f"Yazıldı: results/figures/{filename}")


def read_metrics(run_name: str) -> dict:
    path = RESULTS / run_name / "metrics_test.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def main_comparison(metrics: dict) -> None:
    figure, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    x = np.arange(len(MAIN_METRICS))
    width = 0.72 / len(metrics)
    values = [run[key] for run in metrics.values() for key in MAIN_METRICS]
    lower = 0.9 if min(values) > 0.9 else 0
    ax.set(
        title="Ana modellerin test performansı",
        xticks=x, xticklabels=MAIN_METRICS.values(),
        yticks=np.linspace(lower, 1, 6), ylim=(lower, 1 + 0.07 * (1 - lower)),
    )
    ax.grid(axis="x", visible=False)
    for index, (model, run) in enumerate(metrics.items()):
        offset = (index - (len(metrics) - 1) / 2) * width
        bars = ax.bar(
            x + offset, [run[key] for key in MAIN_METRICS], width * 0.9,
            color=ps.MODEL_COLORS[model], label=MODEL_NAMES[model],
        )
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9, color=ps.TEXT)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncols=len(metrics))
    save_figure(figure, "main_comparison.png")


def cross_source(cross_metrics: dict, main_metrics: dict, *, recall: bool) -> None:
    scores = {"recall": "Duyarlılık"} if recall else {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}
    models = [
        model for model, settings in cross_metrics.items()
        if any(run.get(score) is not None for run in settings.values() for score in scores)
    ]
    if not models:
        return

    figure, axes = plt.subplots(1, len(scores), figsize=(10, 4.5), squeeze=False)
    figure.subplots_adjust(left=0.08, right=0.98, bottom=0.25, top=0.78, wspace=0.23)
    title = "Kaynaklar arası testte duyarlılık" if recall else "Kaynaklar arası testte ROC-AUC ve PR-AUC"
    figure.suptitle(title, y=0.98, fontweight="bold")
    figure.text(0.5, 0.89, CROSS_NOTE, ha="center", color=ps.TEXT2, fontsize=10)

    x = np.arange(len(CROSS_SETTINGS))
    labels = list(CROSS_SETTINGS.values())
    if not recall:
        labels = ["Nazario →\nNigerian", "Nigerian →\nNazario", "CEAS hariç\ntutuldu"]
    width = 0.75 / len(models)
    has_reference = False
    for ax, (score, label) in zip(axes[0], scores.items()):
        ax.set(xticks=x, xticklabels=labels, xlim=(-0.5, len(x) - 0.5), ylim=(0, 1.07))
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.grid(axis="x", visible=False)
        if recall:
            ax.set_ylabel(label)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        else:
            ax.set_title(label, fontsize=11)
        for index, model in enumerate(models):
            offset = (index - (len(models) - 1) / 2) * width
            color = ps.MODEL_COLORS[model]
            reference = main_metrics.get(model, {}).get(score) if recall else None
            values = [
                (position + offset, cross_metrics[model][setting].get(score))
                for position, setting in enumerate(CROSS_SETTINGS)
            ]
            points = [(position, value) for position, value in values if value is not None]
            if not points:
                continue
            positions, heights = zip(*points)
            bars = ax.bar(positions, heights, width * 0.85, color=color)
            if reference is not None:
                has_reference = True
                ax.plot(
                    np.array(positions) + 0.11, [reference] * len(positions), linestyle="none",
                    marker="D", markersize=6, markerfacecolor="white", markeredgecolor=color,
                    markeredgewidth=1.5, zorder=4,
                )
            if recall:
                ax.bar_label(bars, labels=[f"{height:.1%}" for height in heights], padding=3, fontsize=9)
            else:
                ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=7, color=ps.TEXT)

    handles = [Patch(color=ps.MODEL_COLORS[model], label=MODEL_NAMES[model]) for model in models]
    if has_reference:
        handles.append(Line2D(
            [], [], linestyle="none", marker="D", markerfacecolor="white", markeredgecolor=ps.TEXT2,
            label="Ana test (aynı dağılım)",
        ))
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.035), ncols=len(handles))
    save_figure(figure, "cross_source.png" if recall else "cross_source_auc.png")


def training_curves(histories: dict[str, pd.DataFrame]) -> None:
    figure, axes = plt.subplots(
        len(histories), 2, figsize=(10, 4.5), squeeze=False, layout="constrained",
    )
    figure.suptitle("Eğitim ve doğrulama eğrileri", fontweight="bold")
    figure.supxlabel("Dönem (epoch)", fontsize=10)
    for (model, history), (loss, auc) in zip(histories.items(), axes):
        epochs = history["epoch"]
        color = ps.MODEL_COLORS[model]
        name = MODEL_NAMES[model]
        loss.plot(epochs, history["train_loss"], color=color, marker="o", label="Eğitim")
        loss.plot(epochs, history["val_loss"], color=ps.ORANGE, marker="o", linestyle="--", label="Doğrulama")
        loss.set(title=f"{name} · Kayıp", xticks=epochs)
        loss.legend(ncols=2, fontsize=8)
        validation_auc = history["val_pr_auc"]
        lower = 0.9 if validation_auc.min() > 0.9 else 0
        auc.plot(epochs, validation_auc, color=color, marker="o")
        auc.set(
            title=f"{name} · Doğrulama PR-AUC", xticks=epochs,
            yticks=np.linspace(lower, 1, 3), ylim=(lower, 1 + 0.05 * (1 - lower)),
        )
    save_figure(figure, "training_curves_all.png")


def pr_curves(predictions: dict[str, pd.DataFrame]) -> None:
    figure, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    line_styles = {"tfidf_lr": "-", "bilstm": "--", "distilbert": ":"}
    for model, rows in predictions.items():
        if not rows["label"].eq(1).any():
            continue
        precision, recall, _ = precision_recall_curve(rows["label"], rows["prob"])
        average_precision = average_precision_score(rows["label"], rows["prob"])
        ax.step(
            recall, precision, where="post", color=ps.MODEL_COLORS[model], linestyle=line_styles[model],
            label=f"{MODEL_NAMES[model]}  (PR-AUC {average_precision:.3f})",
        )
    ax.set(
        title="Ana test setinde kesinlik ve duyarlılık", xlabel="Duyarlılık", ylabel="Kesinlik",
        xlim=(0, 1.02), ylim=(0, 1.04),
    )
    if ax.lines:
        ax.legend(loc="lower left")
    else:
        ax.text(0.5, 0.5, "Test setinde phishing örneği yok", ha="center", color=ps.TEXT2)
    save_figure(figure, "pr_curves_main.png")


def confusion_matrices(metrics: dict) -> None:
    figure, axes = plt.subplots(1, len(metrics), figsize=(10, 4.5), squeeze=False, layout="constrained")
    figure.suptitle("Ana test setinde karışıklık matrisleri", fontweight="bold")
    names = [ps.CLASS_NAMES_TR[0], "Phishing"]
    for index, ((model, run), ax) in enumerate(zip(metrics.items(), axes[0])):
        counts = np.array([[run["tn"], run["fp"]], [run["fn"], run["tp"]]])
        totals = counts.sum(axis=1, keepdims=True)
        rates = np.divide(counts, totals, out=np.zeros((2, 2)), where=totals > 0)
        colors = np.array([to_rgb(ps.CLASS_COLORS[label]) for label in (0, 1)])[:, None, :]
        shades = 1 - (1 - colors) * (0.08 + 0.58 * rates[:, :, None])
        ax.imshow(shades)
        ax.grid(False)
        ax.set(
            title=MODEL_NAMES[model], xticks=[0, 1], xticklabels=names,
            yticks=[0, 1], yticklabels=names if index == 0 else [],
            xlabel="Tahmin edilen sınıf", ylabel="Gerçek sınıf" if index == 0 else None,
        )
        for row, column in np.ndindex(counts.shape):
            percent = f"{rates[row, column]:.1%}" if totals[row, 0] else "—"
            ax.text(
                column, row, f"{counts[row, column]:d}\n({percent})",
                ha="center", va="center", color=ps.TEXT,
            )
    save_figure(figure, "confusion_main.png")


def main() -> None:
    ps.apply()
    metrics = {model: read_metrics(model) for model in MODEL_NAMES}
    metrics = {model: run for model, run in metrics.items() if run}
    cross_metrics = {
        model: {setting: read_metrics(f"{setting}_{model}") for setting in CROSS_SETTINGS}
        for model in MODEL_NAMES
    }
    predictions = {}
    histories = {}
    for model in MODEL_NAMES:
        prediction_path = RESULTS / model / "predictions_test.csv"
        if prediction_path.is_file():
            predictions[model] = pd.read_csv(prediction_path, dtype={"sample_id": str})
        history_path = RESULTS / model / "history.csv"
        if model != "tfidf_lr" and history_path.is_file():
            history = pd.read_csv(history_path).sort_values("epoch")
            if not history.empty:
                histories[model] = history

    if metrics:
        main_comparison(metrics)
        confusion_matrices(metrics)
    cross_source(cross_metrics, metrics, recall=True)
    cross_source(cross_metrics, metrics, recall=False)
    if predictions:
        pr_curves(predictions)
    if histories:
        training_curves(histories)
    else:
        print("Eğitim eğrileri atlandı: BiLSTM veya DistilBERT geçmişi yok.")


if __name__ == "__main__":
    main()
