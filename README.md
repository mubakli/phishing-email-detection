# Phishing E-mail Detection — Does the Model Learn Phishing or the Dataset?

🇹🇷 [Türkçe sürüm / Turkish version](README_TR.md)

Deep Learning course term project. **TR:** E-posta metninden phishing/dolandırıcılık tespiti; klasik
TF-IDF+LR, sıfırdan eğitilen BiLSTM+Attention ve ince ayarlı DistilBERT karşılaştırması, kaynaklar arası
genelleme analizi ve canlı Gradio demosu.

**Task.** Binary classification of e-mails: `1 = phishing / fraud`, `0 = legitimate`.
**Key point.** The popular Kaggle phishing dataset mixes _generic spam_ with phishing and draws every
phishing e-mail from different corpora than the legitimate ones. We (1) separate spam from phishing,
(2) remove corpus artifacts and near-duplicate leakage, and (3) test whether models still work when the
phishing _source_ changes (cross-source evaluation).

| Model                                              | Type               | Where trained |
| -------------------------------------------------- | ------------------ | ------------- |
| TF-IDF (1–2 gram) + Logistic Regression            | classical baseline | local CPU     |
| BiLSTM + additive attention (from scratch)         | RNN                | Colab T4      |
| DistilBERT (`distilbert-base-uncased`, fine-tuned) | Transformer        | Colab T4      |

Results: [`results/summary.md`](results/summary.md) · error analysis: [`results/error_analysis.md`](results/error_analysis.md) ·
report: [`reports/technical_report.md`](reports/technical_report.md) · data: [`DATASET_CARD.md`](DATASET_CARD.md) ·
literature: [`reports/literature.md`](reports/literature.md)

## Repository layout

```
configs/      data.yaml + one YAML per experiment (main and cross-source runs)
src/          preprocess.py (shared cleaning), evaluate.py, training.py, inference.py, models/
scripts/      prepare_data.py, leakage_probe.py, train_*.py, run_experiments.py, make_summary.py,
              make_data_figures.py, make_result_figures.py, error_analysis.py
notebooks/    colab_train.ipynb (GPU training of BiLSTM + DistilBERT)
app/          Gradio demo (app.py), demo examples
data/         splits/ and reports/ are committed; raw/ and processed/ are generated (gitignored)
results/      metrics, predictions, plots per run; summary.md; figures/
reports/      literature.md, technical_report.md
slides/       presentation
```

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. data: downloads the Kaggle dataset (no account needed), cleans, de-duplicates, splits
python scripts/prepare_data.py            # -> data/processed/*.parquet, data/splits/*_ids.txt, data/reports/
python scripts/leakage_probe.py           # -> data/reports/leakage_probe.md
python scripts/make_data_figures.py

# 2. classical baseline (CPU, a few minutes)
python scripts/run_experiments.py --models tfidf_lr

# 3. neural models: open notebooks/colab_train.ipynb in Colab (T4 GPU) and "Run all"
#    (or locally with a GPU: pip install torch transformers && python scripts/run_experiments.py --models bilstm distilbert)
#    then unzip the exported phishing_training.zip into the repo root.

# 4. tables, figures, error analysis
python scripts/make_summary.py
python scripts/make_result_figures.py
python scripts/error_analysis.py

# 5. demo (local only, http://127.0.0.1:7860)
python app/app.py
```

Tests (also run by GitHub Actions on every push and pull request, Python 3.11 and 3.13):

```bash
pip install pytest
python -m pytest -q
```

`prepare_data.py` is deterministic: the Colab notebook regenerates the splits and asserts they are
identical to the committed `data/splits/*_ids.txt`, so every model is trained and tested on the same rows.
Model weights are not committed (size); they are produced by the commands above.

### Run the demo with the trained models (no training needed)

The trained weights are published as release assets
([v1.0](https://github.com/mubakli/phishing-email-detection/releases/tag/v1.0)), checksums verified on download:

```bash
pip install -r requirements.txt torch transformers   # torch/transformers only needed for BiLSTM + DistilBERT
python scripts/download_models.py                    # -> models/tfidf_lr, models/bilstm, models/distilbert
python app/app.py                                    # http://127.0.0.1:7860
```

For a private repo the script falls back to the GitHub CLI (`gh auth login`). The demo loads every model it finds;
without `torch` it runs with TF-IDF + LR only.

## Main results (test set)

| Model              | Precision | Recall |    F1 | PR-AUC | Recall, Nazario→Nigerian | Spam flagged as phishing |
| ------------------ | --------: | -----: | ----: | -----: | -----------------------: | -----------------------: |
| TF-IDF + LR        |     0.993 |  0.979 | 0.986 |  0.997 |                     0.03 |                    4.8 % |
| BiLSTM + Attention |     0.996 |  0.951 | 0.973 |  0.995 |                     0.01 |                    7.9 % |
| DistilBERT         |     0.989 |  0.985 | 0.987 |  0.998 |                     0.22 |                   16.6 % |

All models are near-perfect on the same distribution but recall collapses when the phishing source changes;
the pre-trained DistilBERT generalises best yet also flags the most generic spam. Details:
[`reports/technical_report.md`](reports/technical_report.md).

## Method in one paragraph

Six public corpora (Nazario, Nigerian fraud, Enron, Ling-Spam, CEAS-2008, SpamAssassin) →
label mapping (generic spam excluded) → unified normalisation (`src/preprocess.py`) → exact and MinHash
near-duplicate removal/grouping → 70/15/15 grouped split stratified by source. Each model is selected on
validation PR-AUC; the decision threshold is chosen on validation (max F1) and frozen before the test set is
touched. Metrics: precision, recall, F1, ROC-AUC, **PR-AUC** (class ratio ≈ 1:8), confusion matrix.

## Safety

The demo never renders e-mail HTML, never opens attachments and never fetches URLs (shown defanged as
`hxxp://example[.]com`). It binds to `127.0.0.1` only. Demo examples come from the public test split with
addresses replaced by `user@example.com`.
