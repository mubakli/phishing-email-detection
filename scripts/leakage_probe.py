"""Source-leakage probe.

In this dataset the label is fully determined by the source corpus (all phishing comes from
Nazario / Nigerian_Fraud, all legitimate mail from Enron / Ling / CEAS_08 / SpamAssasin). A model can
therefore reach high scores by recognising *which corpus* a text comes from. This probe trains a
TF-IDF + logistic regression to predict the source and lists the most indicative tokens per source,
so that pure corpus artifacts (owner names, company names, list tags) can be masked in
configs/data.yaml (mask_terms). Topic words that are genuinely part of the content are NOT masked;
that remaining confound is reported as a limitation and measured by the cross-source experiments.

Usage: python scripts/leakage_probe.py   ->  data/reports/leakage_probe.md
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    df = pd.read_parquet(ROOT / "data/processed/emails.parquet")
    ids = {s: set((ROOT / f"data/splits/{s}_ids.txt").read_text().split()) for s in ("train", "val")}
    tr, va = df[df.sample_id.isin(ids["train"])], df[df.sample_id.isin(ids["val"])]
    vec = TfidfVectorizer(max_features=50_000, sublinear_tf=True, token_pattern=r"\S+")
    xtr, xva = vec.fit_transform(tr.text_clean), vec.transform(va.text_clean)
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(xtr, tr.source)
    rep = classification_report(va.source, clf.predict(xva), digits=3)
    vocab = np.array(vec.get_feature_names_out())
    lines = ["# Source-leakage probe", "",
             "TF-IDF + LR trained to predict the **source corpus** (not the label). Validation report:", "",
             "```", rep, "```", "", "## Top-20 tokens per source", ""]
    for i, src in enumerate(clf.classes_):
        top = vocab[np.argsort(clf.coef_[i])[::-1][:20]]
        lines.append(f"- **{src}**: " + ", ".join(f"`{t}`" for t in top))
    out = ROOT / "data/reports/leakage_probe.md"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
