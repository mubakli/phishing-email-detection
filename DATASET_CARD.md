# Dataset Card — Phishing vs. Legitimate E-mail

## Provenance
- **Source:** Kaggle, *Phishing Email Dataset* by Naser Abdullah Alam —
  <https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset>, version 1.
- **Download:** `kagglehub.dataset_download("naserabdullahalam/phishing-email-dataset/versions/1")`
  (works without a Kaggle account). Downloaded 2026-12-13. Raw files are **not** committed (`data/raw/` is gitignored).
- **Files used:** the six per-source CSVs. The merged `phishing_email.csv` is **not** used, because it loses
  the source of each row (needed for leakage analysis and cross-source tests).

| File | SHA-256 |
|---|---|
| CEAS_08.csv | `22375e7d5f5a8229dbe987914ee9b3705656c590038662a7df6054629b376074` |
| Enron.csv | `99933d3233510cf5dc2ee7768ddc609425cb8002bf5d7691d9a7157ffa5fd318` |
| Ling.csv | `c133792260f18b251e9377b9cb31bef226322af6dc0d79841f61c67489929eca` |
| Nazario.csv | `b8fbc4158fbdfaff1ed98584c43d72e283c6352d7ade4d457d34c1d79488d184` |
| Nigerian_Fraud.csv | `f5d6930763cae6feeae6484131c79655a7440abbb97d6f51eab757aea4e6ab4b` |
| SpamAssasin.csv | `3bfe8f8abff89f69a98456be50413c2fcb20a476141116dd84ee1507b980c00e` |

- **Licensing:** the Kaggle page aggregates public research corpora; each keeps its original terms
  (Enron corpus — public domain via FERC release; SpamAssassin public corpus; Ling-Spam; CEAS 2008 challenge;
  Nazario phishing corpus; Nigerian fraud corpus). Used here for non-commercial academic coursework only.
  Check the Kaggle page for the license currently shown before redistributing anything.

## Raw composition (as downloaded)
| Source | Rows | `label=0` | `label=1` | Meaning of `label=1` (verified by reading samples) |
|---|---:|---:|---:|---|
| Nazario | 1,565 | 0 | 1,565 | phishing (credential theft, fake invoices, mailbox warnings) |
| Nigerian_Fraud | 3,332 | 0 | 3,332 | advance-fee ("419") fraud — social-engineering scam |
| CEAS_08 | 39,154 | 17,312 | 21,842 | generic spam |
| Enron | 29,767 | 15,791 | 13,976 | generic spam |
| SpamAssasin | 5,809 | 4,091 | 1,718 | generic spam |
| Ling | 2,859 | 2,401 | 458 | generic spam |

## Label decision (the core design choice)
The Kaggle description calls label 1 "spam (phishing)", but in four of the six corpora label 1 is **generic
spam** (ads, pharmacy, newsletters), which is not phishing. We define:

- **1 = phishing / fraud:** every row of `Nazario` and `Nigerian_Fraud`.
- **0 = legitimate:** label-0 rows of `Enron`, `Ling`, `CEAS_08`, `SpamAssasin`.
- **Generic spam is excluded** from training/evaluation and stored as `data/processed/spam_holdout.parquet`
  for one analysis: *how often does a phishing detector flag ordinary spam?*

**Consequence — source confounding.** Every positive comes from two corpora and every negative from four
others. A model can score well by recognising the corpus instead of phishing. We address this by
(1) a unified text format, (2) masking corpus-identifying names, (3) a source-prediction leakage probe, and
(4) cross-source experiments (train on one phishing corpus, test on the other). See
`data/reports/leakage_probe.md` and the results section of the report.

## Preprocessing (`src/preprocess.py`, identical in training and in the demo)
1. Remove mailing-list subject tags (`[ILUG]`), MIME encoded-words, reply quote markers (`>`).
2. HTML → plain text with a version-independent regex stripper (comments/script/style/head removed, tags dropped,
   entities decoded); nothing is rendered or fetched. (BeautifulSoup was dropped: Python 3.13's `html.parser` crashed on
   malformed character references in this corpus.)
3. Lowercase; unify contractions/possessives (Enron/Ling are pre-tokenized: `enron ' s`, `do n't`).
4. URLs → `<url>`, e-mail addresses → `<email>` (also the space-separated forms `http : / / www . x . com`).
5. Digits → `0`; corpus names from `configs/data.yaml: mask_terms` → `<name>`.
6. Tokenize to words/punctuation, join with single spaces, collapse repeated punctuation.

## Cleaning, de-duplication and split (`scripts/prepare_data.py`)
- Near-empty e-mails (< 5 tokens) dropped; exact duplicates of the cleaned text dropped (1,600+ rows,
  mostly Enron).
- **Near-duplicates:** MinHash LSH on word 5-shingles, Jaccard ≥ 0.9; each cluster gets a `group_id` and a
  whole group always goes to the same split (prevents template phishing mails leaking into test).
- **Label conflicts** (same/near-same text with different labels): checked, none found.
- **Split:** 70 / 15 / 15 by group, stratified by source, seed 42. Committed as `data/splits/*_ids.txt`.
- Exact counts per stage and per split: `data/reports/data_report.md` (generated).

## Final dataset (after cleaning)
| | train | val | test |
|---|---:|---:|---:|
| legitimate (0) | 26,632 | 5,707 | 5,709 |
| phishing/fraud (1) | 3,346 | 717 | 718 |

Class ratio ≈ 1 : 8 → we report **PR-AUC, precision, recall and F1**, not only accuracy.

## Known limitations
- Positives and negatives come from different corpora and different periods (Enron 2000–2002,
  SpamAssassin 2002, CEAS 2008, Nazario up to 2020s); topic differences remain after masking.
- English only. Headers/sender metadata are not available for all sources and are therefore not used.
- Nigerian fraud mails are very formulaic; Nazario phishing is the harder, more realistic positive class.
