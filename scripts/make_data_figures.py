"""Dataset figures for the slides / report -> results/figures/.

Usage: python scripts/make_data_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import plotstyle as ps  # noqa: E402

ps.apply()
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "results/figures"


def source_counts(df: pd.DataFrame, spam: pd.DataFrame) -> None:
    kept = df.groupby("source").agg(n=("label", "size"), label=("label", "first"))
    kept["spam"] = spam.groupby("source").size().reindex(kept.index).fillna(0).astype(int)
    kept = kept.sort_values(["label", "n"])
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    y = np.arange(len(kept))
    colors = [ps.CLASS_COLORS[l] for l in kept["label"]]
    ax.barh(y, kept["n"], color=colors, height=0.6)
    ax.barh(y, kept["spam"], left=kept["n"] + kept["n"].max() * 0.004, color=ps.GREY, height=0.6,
            hatch="////", edgecolor="white", linewidth=0)
    for yi, (n, s) in enumerate(zip(kept["n"], kept["spam"])):
        ax.text(n + s + kept["n"].max() * 0.01, yi, f"{n:,}" + (f"  (+{s:,} spam çıkarıldı)" if s else ""),
                va="center", fontsize=9, color=ps.TEXT)
    ax.set_yticks(y, kept.index)
    ax.set_xlabel("E-posta sayısı (temizleme sonrası)")
    ax.set_xlim(0, (kept["n"] + kept["spam"]).max() * 1.45)
    ax.set_title("Kaynak corpus başına e-posta sayısı")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ps.ORANGE, label="Phishing / dolandırıcılık (1)"),
                       Patch(color=ps.BLUE, label="Meşru (0)"),
                       Patch(facecolor=ps.GREY, hatch="////", edgecolor="white", label="Genel spam (eğitimde yok)")],
              loc="lower right", fontsize=9)
    ax.grid(axis="y", visible=False)
    fig.savefig(OUT / "data_sources.png")
    plt.close(fig)


def length_hist(df: pd.DataFrame) -> None:
    ntok = df["text_clean"].str.split().str.len()
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    bins = np.logspace(np.log10(5), np.log10(20_000), 50)
    for lab in (0, 1):
        x = ntok[df["label"] == lab]
        ax.hist(x, bins=bins, weights=np.full(len(x), 100 / len(x)), histtype="step", lw=2,
                color=ps.CLASS_COLORS[lab], label=f"{ps.CLASS_NAMES_TR[lab]} (medyan {int(x.median())})")
    ax.axvline(256, color=ps.TEXT, lw=1.2, ls="--")
    ax.text(270, ax.get_ylim()[1] * 0.9, "≈256 token\n(DistilBERT girdisi)", fontsize=9, color=ps.TEXT)
    ax.set_xscale("log")
    ax.set_xlabel("Temizlenmiş metin uzunluğu (kelime/token, log ölçek)")
    ax.set_ylabel("E-postaların %'si")
    ax.set_title("E-posta uzunluk dağılımı")
    ax.legend(fontsize=9)
    fig.savefig(OUT / "data_lengths.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(ROOT / "data/processed/emails.parquet")
    spam = pd.read_parquet(ROOT / "data/processed/spam_holdout.parquet")
    source_counts(df, spam)
    length_hist(df)
    print("wrote", sorted(p.name for p in OUT.glob("data_*.png")))


if __name__ == "__main__":
    main()
