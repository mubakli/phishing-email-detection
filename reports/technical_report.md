# Technical Report — Phishing E-mail Detection: Does the Model Learn Phishing or the Dataset?

Deep Learning course term project. All numbers below are produced by the scripts in this repository and can be
regenerated (see `README.md → Reproduce`). Tables: `results/summary.md`; error analysis: `results/error_analysis.md`.

## 1. Problem

Phishing e-mails try to steal credentials or money through social engineering. We classify the **text of an e-mail
(subject + body)** as `1 = phishing / fraud` or `0 = legitimate`.

Published results on public phishing datasets often reach 98–99 % accuracy. Our research question is whether such
scores reflect *phishing knowledge* or *dataset artifacts*. We therefore pair a standard model comparison with a
leakage audit and cross-source experiments.

## 2. Data

Kaggle *Phishing Email Dataset* (naserabdullahalam, v1). We use the six per-source CSVs; checksums and provenance are
documented in [`DATASET_CARD.md`](../DATASET_CARD.md).

**Label decision.** In four corpora (CEAS_08, Enron, Ling, SpamAssassin) label 1 is *generic spam*, not phishing.
We keep only Nazario (phishing) and Nigerian_Fraud (advance-fee fraud) as positives, label-0 rows of the other four as
negatives, and move generic spam (31,007 rows after cleaning) to a separate holdout used only for analysis.

**Pipeline** (`scripts/prepare_data.py`, `src/preprocess.py`): unified text format (HTML stripping, quote markers,
contractions, URL/e-mail/digit placeholders), masking of corpus-identifying names, removal of near-empty e-mails,
exact de-duplication (1,646 rows) and MinHash-LSH near-duplicate grouping (Jaccard ≥ 0.9; 2,066 rows in groups).
Splits are 70/15/15, **grouped** by near-duplicate cluster and stratified by source (seed 42), so no near-copy crosses
the train/test boundary.

| Split | Legitimate | Phishing | Phishing share |
|---|---:|---:|---:|
| train | 26,632 | 3,346 | 11.2 % |
| val | 5,707 | 717 | 11.2 % |
| test | 5,709 | 718 | 11.2 % |

**Leakage probe** (`scripts/leakage_probe.py`). A TF-IDF classifier predicts the *source corpus* with 96.6 %
accuracy, i.e. every corpus has a strong stylistic fingerprint. After our cleaning, the top tokens for the phishing
corpora are genuine content (`account`, `click`, `verify`, `password` / `bank`, `funds`, `urgent`, `transaction`),
while format artifacts (quote markers, list tags, corpus names) were removed. Because every positive comes from two
corpora and every negative from four others, source and label remain confounded — which motivates §5.

## 3. Models

| | TF-IDF + LR | BiLSTM + Attention | DistilBERT |
|---|---|---|---|
| Role | classical baseline | RNN trained from scratch | pre-trained Transformer, fine-tuned |
| Input | word 1–2-grams | 400 tokens (300 head + 100 tail), vocab 30k | 256 WordPiece tokens (127 head + 127 tail) |
| Architecture | L2-regularised logistic regression | Embedding 128 → 2× BiLSTM 128 (dropout 0.3) → additive attention pooling → linear | `distilbert-base-uncased` (6 layers, 768-d, 12 heads, ~66 M params) → [CLS] → linear (2 classes) |
| Loss | log-loss | BCEWithLogits, `pos_weight` = neg/pos ≈ 8 | cross-entropy |
| Optimiser | liblinear / lbfgs | Adam, lr 1e-3, batch 64 | AdamW, lr 2e-5, wd 0.01, 10 % warm-up + linear decay, batch 32, fp16 |
| Epochs | — | ≤ 8, early stopping (patience 2) | 3 |
| Hardware | laptop CPU | Colab T4 | Colab T4 |

**Why these models.** TF-IDF+LR tests how far surface word statistics go. The BiLSTM reads the e-mail as a sequence
in both directions and its attention weights give a per-token explanation (shown in the demo). DistilBERT brings
language knowledge from pre-training on general text, which we expect to help most when the phishing *style* changes.
Head + tail truncation is used because phishing cues (links, signatures, calls to action) are often at the end.

**Protocol.** All models use the same split ID files. The best epoch is chosen by validation PR-AUC; the decision
threshold is chosen on validation (max F1) and frozen; the test set is used once per run. The Colab notebook
regenerates the splits and asserts that they are byte-identical to the committed ones.

## 4. Results — same distribution (random grouped split)

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | FP | FN | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + LR | 0.993 | 0.979 | 0.986 | 0.998 | 0.997 | 5 | 15 | 0.63 |
| BiLSTM + Attention | 0.996 | 0.951 | 0.973 | 0.999 | 0.995 | 3 | 35 | 0.96 |
| DistilBERT | 0.989 | **0.985** | **0.987** | **0.999** | **0.998** | 8 | **11** | 0.61 |

Test set: 5,709 legitimate, 718 phishing. All three models are near-perfect; DistilBERT misses the fewest phishing
e-mails, the BiLSTM is the most conservative (fewest false alarms, most misses).

**Training curves** (`results/figures/training_curves_all.png`). BiLSTM validation loss is lowest at epoch 3 and then
rises while training loss keeps falling — overfitting; early stopping ended training at epoch 7 and the best
validation PR-AUC epoch (5) was kept. DistilBERT converges within 1–2 epochs and stays stable (val loss 0.010 → 0.007).

The TF-IDF+LR baseline is within 0.1 F1 points of DistilBERT. A linear bag-of-words model being this good is itself a
warning sign that the task, as posed by this dataset, is largely solvable from source-specific vocabulary.

## 5. Results — cross-source generalisation

To separate phishing knowledge from source identity, we hold one corpus out of training completely and test on it.
Thresholds are still chosen on validation data of the training distribution.

| Experiment | Model | Recall | Precision | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|
| Train Nazario only → test includes Nigerian | TF-IDF + LR | 0.029 | 0.700 | 0.974 | 0.765 |
| | BiLSTM | 0.012 | 0.500 | 0.923 | 0.451 |
| | DistilBERT | **0.225** | **0.940** | **0.985** | **0.861** |
| Train Nigerian only → test includes Nazario | TF-IDF + LR | **0.249** | 1.000 | 0.943 | 0.750 |
| | BiLSTM | 0.183 | 0.955 | 0.898 | 0.593 |
| | DistilBERT | 0.218 | 1.000 | **0.976** | **0.793** |
| CEAS_08 (legitimate) never seen in training | TF-IDF + LR | 0.983 | 0.955 | 0.997 | 0.996 |
| | BiLSTM | 0.969 | 0.928 | 0.995 | 0.988 |
| | DistilBERT | 0.982 | **0.975** | **0.999** | **0.997** |

Findings:

1. **Recall collapses when the phishing source changes** — from ≈ 0.98 to 0.01–0.25 for every model. A model trained
   on credential-phishing (Nazario) does not recognise advance-fee fraud (Nigerian) and vice versa.
2. **Ranking survives better than the threshold.** ROC-AUC stays at 0.90–0.99, so the models still rank many unseen
   phishing e-mails above legitimate ones, but the validation-chosen threshold does not transfer. Calibration or a
   small amount of target-domain data would recover part of the gap.
3. **Pre-training helps most out of distribution.** DistilBERT has the best ROC-AUC and PR-AUC in every cross-source
   setting (e.g. PR-AUC 0.86 vs 0.77 / 0.45 for Nazario → Nigerian). The BiLSTM, trained from scratch on ~30k e-mails,
   generalises worst.
4. **Unseen legitimate mail is easier.** Holding out CEAS_08 costs little recall but raises false alarms
   (18–54 of 2,568), DistilBERT again being the most robust.

## 6. Error analysis

Full details: [`results/error_analysis.md`](../results/error_analysis.md) (most-confident errors per model, recall
by source, false-alarm rate by source). Key observations:

- **Generic spam vs phishing — a trade-off.** On a stratified sample of 3,000 generic-spam e-mails (never used in
  training) the models flag **TF-IDF 4.8 %, BiLSTM 7.9 %, DistilBERT 16.6 %** as phishing (Enron spam is hardest:
  9–20 %). The model that generalises best to unseen phishing styles (§5) is also the one that most often mistakes
  ordinary spam for phishing: it has learned a broader notion of "suspicious e-mail" rather than corpus vocabulary.
  In a real inbox spam is far more common than phishing, so this would need a spam filter in front or a 3-class model.
- **Label noise in the dataset.** The most confident "missed phishing" e-mails are the same for all three models and
  several are not phishing at all — e.g. a `Nigerian_Fraud` row about buying costumes and a penny-stock promotion.
  These are labelling errors in the source corpus, so part of the remaining test error is not model error.
- **Hard phishing.** Real misses are very short e-mails whose content was an image or a link in the original HTML
  ("we're having some trouble with your current billing information"), obfuscated text (zero-width characters
  between letters in a fake voice-mail notice) and phishing written as a plausible IT/maintenance announcement.
- **False alarms** on legitimate mail are genuine account notifications (a credit-card year-end summary, a mailbox
  size warning) and marketing that uses the same vocabulary as phishing; DistilBERT also flags some non-English
  (Spanish/German) e-mails.
- **Error overlap.** Of 6,427 test e-mails, 11 are misclassified by all three models; the BiLSTM has the most errors
  unique to itself (22), DistilBERT 8 and TF-IDF 4 — the models fail on partly different e-mails, suggesting an
  ensemble could help.

## 7. Demo

`python app/app.py` starts a Gradio app on `127.0.0.1:7860` (local only). The user pastes subject + body, picks an
example, or uploads an `.eml` file (≤ 2 MB). Each model reports its probability, the frozen threshold and the
decision; the BiLSTM shows attention-highlighted tokens, TF-IDF shows the ten n-grams contributing most to the
decision. Safety: HTML is never rendered, attachments are never opened, URLs are defanged and never fetched.

## 8. Limitations and future work

- English only; corpora are old (2000s–2010s); only two phishing sources.
- Text only — no headers, sender reputation, URL or attachment analysis, which real filters rely on heavily.
- Source and label are confounded by construction of the dataset; cross-source tests measure but do not remove this.
- Future: recent phishing collections (e.g. phishing_pot), LLM-generated phishing, threshold calibration and domain
  adaptation, multilingual (Turkish) data.

## 9. Reproducibility

- Data version and SHA-256 checksums are pinned in `configs/data.yaml`; `prepare_data.py` fails on mismatch.
- Split ID files are committed; the Colab run regenerated them and confirmed they are identical.
- TF-IDF results were produced both locally and on Colab and are identical.
- Every run stores its config, per-epoch history, validation/test metrics, threshold and test predictions under
  `results/<run>/`. Model weights are not committed (size); they are produced by `notebooks/colab_train.ipynb`.
- Seeds fixed to 42; GPU non-determinism can change neural results in the third decimal.

## References

See [`reports/literature.md`](literature.md) for the related-work survey (25 references).
