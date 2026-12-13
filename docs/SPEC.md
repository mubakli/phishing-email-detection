# Project Spec (internal contract for all code in this repo)

Phishing e-mail detection — Deep Learning course term project. Solo project.
Local machine: Apple M1, **no PyTorch locally**. All neural training runs on **Google Colab (T4 GPU)**
via `notebooks/colab_train.ipynb`. Classical baseline + data prep + summary run locally (CPU, sklearn).

## Data (produced by `scripts/prepare_data.py`, owned by the lead — do not modify)
- Raw: Kaggle `naserabdullahalam/phishing-email-dataset` v1, per-source CSVs, downloaded with
  `kagglehub.dataset_download(...)` (works anonymously).
- `data/processed/emails.parquet` (gitignored) columns:
  `sample_id, source, original_label, label, subject, body, text_clean, group_id`
  - `label`: 1 = phishing/fraud (all rows of `Nazario`, `Nigerian_Fraud`), 0 = legitimate (label-0 rows of
    `Enron`, `Ling`, `CEAS_08`, `SpamAssasin`). Generic spam (label-1 rows of the four ham corpora) is excluded.
  - `text_clean`: normalized model input (lowercased, URLs→`<url>`, e-mails→`<email>`, digits→`0`,
    unified tokenization, source artifacts masked). **Every model uses `text_clean` only.**
- `data/processed/spam_holdout.parquet`: same columns, generic spam rows (label=0 by our definition is NOT
  claimed; use only for the "spam false-alarm" analysis: fraction predicted phishing).
- `data/splits/{train,val,test}_ids.txt`: one `sample_id` per line, 70/15/15, stratified by source,
  grouped by near-duplicate `group_id`, seed 42. Committed. All models use exactly these.
- Inference preprocessing: `from src.preprocess import clean_text; clean_text(subject, body) -> str`.

## Experiments (config-driven)
Each run is defined by a YAML in `configs/` and writes to `results/<run_name>/`.
Common config keys:
```yaml
run_name: distilbert            # results/<run_name>/
model: tfidf_lr | bilstm | distilbert
seed: 42
train_exclude_sources: []       # cross-source: drop these sources from TRAIN and VAL
test_sources: null              # null = full test split; list = only test rows of these sources
                                #   (+ all negative test rows if only positive sources are listed)
```
Cross-source runs (required):
- `xs_train_nazario`: exclude `Nigerian_Fraud` from train/val; test on test rows of `Nigerian_Fraud` + all negative test rows.
- `xs_train_nigerian`: exclude `Nazario` …; test on `Nazario` + negatives.
- `xs_holdout_ceas`: exclude `CEAS_08` from train/val; test on `CEAS_08` negatives + all positive test rows.

## Evaluation (`src/evaluate.py`)
```python
def select_threshold(y_val, p_val) -> float   # max F1 on val; tie-break higher recall
def evaluate(y_true, p, threshold) -> dict   # accuracy, precision, recall, f1, roc_auc, pr_auc, tn, fp, fn, tp
def save_run(out_dir, config, y_val, p_val, val_df, y_test, p_test, test_df, history=None) -> dict
```
`save_run` writes to `results/<run_name>/`:
`config.yaml, threshold.json, metrics_val.json, metrics_test.json, predictions_test.csv`
(`sample_id,source,label,prob,pred`), `confusion_matrix.png, pr_curve.png, roc_curve.png`,
and if `history` (list of dicts with `epoch, train_loss, val_loss, val_pr_auc, val_f1`) → `history.csv, training_curves.png`.
Test set is never used for any choice. Plots: matplotlib, dpi 150, readable fonts.

## Models
| run | model | key settings |
|---|---|---|
| tfidf_lr | TF-IDF(1–2 gram, max 50k, sublinear) + LogisticRegression(class_weight=balanced), C∈{0.1,1,10} on val PR-AUC | local |
| bilstm | from scratch: word vocab (min_freq 2, max 30k), emb 128, 2-layer BiLSTM 128, attention pooling, dropout 0.3, BCEWithLogits(pos_weight), Adam 1e-3, max_len 400 (head 300 + tail 100 tokens), 8 epochs, early stop on val PR-AUC | Colab |
| distilbert | `distilbert-base-uncased`, max_len 256 = [CLS] + 127 head + 127 tail tokens + [SEP], AdamW 2e-5, wd 0.01, 10% warmup, 3 epochs, batch 32, fp16, best epoch by val PR-AUC | Colab |

## Repo layout
`src/` library code, `scripts/` CLIs (`python scripts/train_x.py --config configs/x.yaml`), `app/app.py` Gradio,
`notebooks/` analysis + `colab_train.ipynb`, `reports/` markdown, `results/` committed metrics/plots (no weights).
Python 3.10+ compatible (Colab is 3.11/3.12). Type hints, short docstrings, no over-engineering.
