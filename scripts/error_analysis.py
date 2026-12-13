"""Analyze main-run test errors and score the generic-spam holdout."""

from __future__ import annotations

import html
import os
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.make_result_figures import MODEL_NAMES, RESULTS, save_figure  # noqa: E402
from src import plotstyle as ps  # noqa: E402
from src.inference import load_model  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
SPAM_SIZE = 3000
SEED = 42
SPAM_COLUMNS = ["model", "source", "n", "predicted_phishing", "percent_predicted_phishing", "threshold"]


def markdown_table(headers: list[str], rows: list[tuple]) -> str:
    entities = {ord(char): f"&#{ord(char)};" for char in "\\`*[]~|"}

    def row_text(row) -> str:
        cells = [html.escape(str(cell), quote=False).translate(entities) for cell in row]
        return "| " + " | ".join(cells) + " |"

    return "\n".join([row_text(headers), row_text(["---"] * len(headers)), *map(row_text, rows)])


def source_counts(rows: pd.DataFrame) -> pd.DataFrame:
    counts = rows.groupby(["source", "label"]).agg(n=("pred", "size"), positives=("pred", "sum"))
    return counts.assign(rate=counts["positives"] / counts["n"]).reset_index()


def per_source_recall(by_model: dict[str, pd.DataFrame]) -> None:
    recall = {
        model: counts[counts["label"].eq(1)].set_index("source")["rate"]
        for model, counts in by_model.items()
        if counts["label"].eq(1).any()
    }
    if not recall:
        return

    sources = sorted(set().union(*(rates.index for rates in recall.values())))
    figure, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    x = np.arange(len(sources))
    width = 0.66 / len(recall)
    for index, (model, rates) in enumerate(recall.items()):
        offset = (index - (len(recall) - 1) / 2) * width
        rates = rates.reindex(sources)
        available = rates.notna()
        heights = rates[available]
        bars = ax.bar(
            x[available] + offset, heights, width * 0.9,
            color=ps.MODEL_COLORS[model], label=MODEL_NAMES[model],
        )
        ax.bar_label(bars, labels=[f"{rate:.1%}" for rate in heights], padding=3, fontsize=9)
    ax.set(
        title="Phishing kaynaklarına göre test duyarlılığı",
        ylabel="Duyarlılık", xticks=x, xticklabels=sources, ylim=(0, 1.07),
    )
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncols=len(recall))
    save_figure(figure, "per_source_recall.png")


def example_table(errors: pd.DataFrame, excerpts: pd.Series, *, false_negatives: bool) -> str:
    label = 1 if false_negatives else 0
    most_confident = (
        errors[errors["label"].eq(label)]
        .sort_values(["prob", "sample_id"], ascending=[false_negatives, True])
        .head(10)
    )
    if most_confident.empty:
        return "Bu grupta hata yok."

    examples = []
    for row in most_confident.itertuples(index=False):
        excerpt = excerpts.get(row.sample_id, "—")
        excerpt = " ".join(excerpt.splitlines())
        examples.append((row.sample_id, row.source, f"{row.prob:.6f}", excerpt))
    return markdown_table(["sample_id", "Kaynak", "Phishing olasılığı", "text_clean (ilk 200 karakter)"], examples)


def overlap_section(
    predictions: dict[str, pd.DataFrame], errors: dict[str, pd.DataFrame],
) -> tuple[str, str]:
    if len(predictions) < 2:
        if errors:
            model, rows = next(iter(errors.items()))
            return f"Tek model için tahmin mevcut ({MODEL_NAMES[model]}, {len(rows)} test hatası).", ""
        return "Test tahmini bulunamadı.", ""

    common_ids = set.intersection(*(set(rows["sample_id"]) for rows in predictions.values()))
    if not common_ids:
        return "Modellerin ortak test örneği yok.", ""

    error_ids = {model: set(rows["sample_id"]) & common_ids for model, rows in errors.items()}
    shared = len(set.intersection(*error_ids.values()))
    breakdown = []
    for model, ids in error_ids.items():
        other_ids = set().union(*(other for name, other in error_ids.items() if name != model))
        breakdown.append((MODEL_NAMES[model], len(ids), len(ids - other_ids)))
    observation = f"{len(common_ids)} ortak test örneğinin {shared} tanesinde tüm modeller hata yaptı."
    table = markdown_table(["Model", "Ortak örneklerde hata", "Yalnızca bu modelin hatası"], breakdown)
    return f"{observation}\n\n{table}", observation


def score_spam_holdout() -> tuple[pd.DataFrame, list[str]]:
    holdout_path = PROCESSED / "spam_holdout.parquet"
    if not holdout_path.is_file():
        return pd.DataFrame(columns=SPAM_COLUMNS), ["Spam holdout dosyası bulunamadı."]

    sample = pd.read_parquet(holdout_path, columns=["source", "text_clean"])
    if len(sample) > SPAM_SIZE:
        sample, _ = train_test_split(sample, train_size=SPAM_SIZE, stratify=sample["source"], random_state=SEED)

    rows = []
    skipped = []
    for model, name in MODEL_NAMES.items():
        if model != "tfidf_lr":
            try:
                import_module("torch")
            except (ImportError, OSError, RuntimeError):
                skipped.append(f"{name} atlandı. PyTorch yerel ortamda yüklenemedi.")
                continue
        try:
            predictor = load_model(model)
        except FileNotFoundError:
            skipped.append(f"{name} atlandı. Yerel model veya eşik dosyası eksik.")
            continue
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            skipped.append(f"{name} atlandı. Model yüklenemedi ({type(exc).__name__}).")
            continue

        probabilities = predictor.predict_proba(sample["text_clean"].tolist())
        scored = sample.assign(predicted_phishing=probabilities >= predictor.threshold)
        totals = scored.groupby("source")["predicted_phishing"].agg(["size", "sum"])
        for source, total in totals.iterrows():
            n, flagged = int(total["size"]), int(total["sum"])
            rows.append((model, source, n, flagged, 100 * flagged / n, predictor.threshold))
    return pd.DataFrame(rows, columns=SPAM_COLUMNS), skipped


def main() -> None:
    ps.apply()
    RESULTS.mkdir(parents=True, exist_ok=True)
    predictions = {}
    for model in MODEL_NAMES:
        path = RESULTS / model / "predictions_test.csv"
        if path.is_file():
            predictions[model] = pd.read_csv(path, dtype={"sample_id": str})
    counts = {model: source_counts(rows) for model, rows in predictions.items()}
    errors = {model: rows[rows["label"] != rows["pred"]] for model, rows in predictions.items()}

    report = ["# Test hata analizi"]
    observations = []
    email_path = PROCESSED / "emails.parquet"
    excerpts = pd.Series(dtype=str)
    error_ids = set().union(*(rows["sample_id"] for rows in errors.values()))
    if error_ids:
        if email_path.is_file():
            email_text = pd.read_parquet(
                email_path, columns=["sample_id", "text_clean"], filters=[("sample_id", "in", sorted(error_ids))],
            )
            excerpts = email_text.set_index("sample_id")["text_clean"].fillna("—").str.slice(0, 200)
        else:
            report.append("İşlenmiş e-posta dosyası bulunamadığı için metin alıntıları boş bırakıldı.")
    if not predictions:
        report.append("Ana model test tahmini bulunamadı.")
    for model, rows in predictions.items():
        name = MODEL_NAMES[model]
        report.append(f"## {name}")
        report.append("### Kaynağa göre test sonuçları")
        source_rows = [
            (row.source, "Phishing" if row.label else "Meşru", row.n, row.positives,
             row.n - row.positives, "Duyarlılık" if row.label else "Yanlış pozitif oranı",
             f"{row.rate:.2%}")
            for row in counts[model].itertuples(index=False)
        ]
        report.append(markdown_table(
            ["Kaynak", "Gerçek sınıf", "Örnek", "Phishing tahmini", "Meşru tahmini", "Ölçüt", "Oran"],
            source_rows,
        ))
        for is_fn, title in [(True, "Yanlış negatifler"), (False, "Yanlış pozitifler")]:
            report.append(f"### {title} · En emin 10 tahmin")
            report.append(example_table(errors[model], excerpts, false_negatives=is_fn))
        fn = errors[model]["label"].eq(1).sum()
        fp = errors[model]["label"].eq(0).sum()
        observations.append(f"{name}, {len(rows)} test örneğinde {fn} yanlış negatif ve {fp} yanlış pozitif üretti.")

    overlap, observation = overlap_section(predictions, errors)
    report.extend(["## Modeller arasında hata örtüşmesi", overlap])
    if observation:
        observations.append(observation)
    per_source_recall(counts)

    spam, skipped = score_spam_holdout()
    spam.to_csv(RESULTS / "spam_false_alarm.csv", index=False)
    report.extend([
        "## Genel spam üzerinde phishing alarmı",
        f"Her model aynı spam örneklemiyle değerlendirildi. Kaynağa göre katmanlı örneklemenin "
        f"hedefi {SPAM_SIZE} e-posta ve rastgelelik tohumu {SEED}. Her modelin kayıtlı eşiği kullanıldı.",
    ])
    if not spam.empty:
        spam_rows = [
            (MODEL_NAMES[row.model], row.source, row.n, row.predicted_phishing,
             f"{row.percent_predicted_phishing:.2f}%", f"{row.threshold:.6f}")
            for row in spam.itertuples(index=False)
        ]
        report.append(markdown_table(
            ["Model", "Kaynak", "Örnek", "Phishing tahmini", "Phishing tahmini (%)", "Eşik"],
            spam_rows,
        ))
        for model, rows in spam.groupby("model", sort=False):
            n, flagged = rows["n"].sum(), rows["predicted_phishing"].sum()
            observations.append(f"{MODEL_NAMES[model]}, genel spam örneklerinin {flagged}/{n} "
                                f"tanesini ({flagged / n:.2%}) phishing olarak işaretledi.")
    if skipped:
        report.append("\n".join(f"- {reason}" for reason in skipped))

    report.append("## Gözlemler")
    report.append("\n".join(f"- {line}" for line in observations) or "Özetlenecek ölçüm bulunamadı.")
    (RESULTS / "error_analysis.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")
    print("Yazıldı: results/error_analysis.md ve results/spam_false_alarm.csv")


if __name__ == "__main__":
    # The inference loader resolves its model and results directories from the working directory.
    os.chdir(ROOT)
    main()
