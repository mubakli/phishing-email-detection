"""Build the processed dataset and the frozen train/val/test splits.

Steps (every removal is counted in data/reports/data_report.md):
 1. load the six per-source CSVs (Kaggle dataset, downloaded with kagglehub)
 2. map labels: positive sources -> 1, ham rows -> 0, generic spam -> spam_holdout (not used for training)
 3. clean text (src/preprocess.clean_text), drop near-empty e-mails
 4. drop exact duplicates (same cleaned text)
 5. group near-duplicates (MinHash LSH, Jaccard >= 0.9); groups with conflicting labels are dropped
 6. split 70/15/15 by group, stratified by source (a near-duplicate group never crosses splits)

Usage:  python scripts/prepare_data.py [--config configs/data.yaml] [--raw-dir DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocess import clean_text  # noqa: E402


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def get_raw_dir(cfg: dict, raw_dir: str | None) -> Path:
    if raw_dir:
        return Path(raw_dir)
    import kagglehub

    handle = f"{cfg['kaggle_dataset']}/versions/{cfg['kaggle_version']}"
    return Path(kagglehub.dataset_download(handle, force_download=True))


def find_csv(raw: Path, name: str) -> Path:
    """Locate <name>.csv in the raw folder (some mirrors/caches nest the files one level deeper)."""
    hits = sorted(raw.rglob(f"{name}.csv"))
    if not hits:
        listing = "\n".join(str(p) for p in sorted(raw.rglob("*"))[:50])
        raise FileNotFoundError(f"{name}.csv not found under {raw}. Contents:\n{listing}")
    return hits[0]


def verify_checksums(raw: Path, cfg: dict) -> None:
    """Stop if the downloaded CSVs differ from the version documented in DATASET_CARD.md."""
    bad = []
    for name, expected in cfg.get("sha256", {}).items():
        got = hashlib.sha256(find_csv(raw, name).read_bytes()).hexdigest()
        status = "ok" if got == expected else f"MISMATCH (got {got[:12]}..., expected {expected[:12]}...)"
        print(f"checksum {name}.csv: {status}", flush=True)
        if got != expected:
            bad.append(name)
    if bad:
        raise ValueError(f"Downloaded CSVs differ from dataset version 1: {bad}. Splits would not match.")


def load_sources(raw: Path, cfg: dict) -> pd.DataFrame:
    frames = []
    for src in cfg["positive_sources"] + cfg["ham_sources"]:
        df = pd.read_csv(find_csv(raw, src))
        df["raw_index"] = np.arange(len(df))
        df["source"] = src
        # Enron.csv has a few malformed rows whose "label" is a text fragment -> drop them
        df["original_label"] = pd.to_numeric(df["label"], errors="coerce")
        frames.append(df[["source", "raw_index", "original_label", "subject", "body"]])
    return pd.concat(frames, ignore_index=True)


def union_find_groups(n: int, pairs: list[tuple[int, int]]) -> np.ndarray:
    parent = np.arange(n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)])


def near_duplicate_groups(texts: list[str], cfg: dict) -> np.ndarray:
    from datasketch import MinHash, MinHashLSH

    k, num_perm = cfg["near_dup"]["shingle"], cfg["near_dup"]["num_perm"]
    lsh = MinHashLSH(threshold=cfg["near_dup"]["threshold"], num_perm=num_perm)
    pairs: list[tuple[int, int]] = []
    for i, text in enumerate(texts):
        toks = text.split()
        shingles = {" ".join(toks[j : j + k]) for j in range(max(1, len(toks) - k + 1))}
        m = MinHash(num_perm=num_perm, seed=1)
        m.update_batch([s.encode("utf-8") for s in shingles])
        for j in lsh.query(m):
            pairs.append((int(j), i))
        lsh.insert(i, m)
    return union_find_groups(len(texts), pairs)


def grouped_split(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """Assign whole groups to train/val/test, separately for each source (stratification)."""
    rng = np.random.default_rng(cfg["seed"])
    split = pd.Series(index=df.index, dtype=object)
    group_source = df.groupby("group_id")["source"].agg(lambda s: s.mode().iloc[0])
    sizes = df.groupby("group_id").size()
    fr = cfg["split"]
    for src in sorted(group_source.unique()):
        groups = np.array(sorted(group_source[group_source == src].index))
        rng.shuffle(groups)
        cum = np.cumsum(sizes.loc[groups].to_numpy()) / sizes.loc[groups].sum()
        assign = np.where(cum <= fr["train"], "train", np.where(cum <= fr["train"] + fr["val"], "val", "test"))
        mapping = dict(zip(groups, assign))
        sel = df["group_id"].isin(groups)
        split[sel] = df.loc[sel, "group_id"].map(mapping)
    return split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--raw-dir", default=None, help="folder with the per-source CSVs (default: kagglehub)")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    raw = get_raw_dir(cfg, args.raw_dir)
    print(f"raw data: {raw}")
    verify_checksums(raw, cfg)
    out_dir, split_dir, rep_dir = ROOT / "data/processed", ROOT / "data/splits", ROOT / "data/reports"
    for d in (out_dir, split_dir, rep_dir):
        d.mkdir(parents=True, exist_ok=True)

    log: list[tuple[str, str]] = []
    df = load_sources(raw, cfg)
    log.append(("raw rows", df.groupby("source").size().to_dict()))
    bad = df["original_label"].isna()
    log.append(("malformed rows (non-numeric label) dropped", df[bad].groupby("source").size().to_dict()))
    df = df[~bad].copy()
    df["original_label"] = df["original_label"].astype(int)

    is_pos_src = df["source"].isin(cfg["positive_sources"])
    df["label"] = np.where(is_pos_src, 1, 0)
    spam = df[~is_pos_src & (df["original_label"] == 1)].copy()
    df = df[is_pos_src | (df["original_label"] == 0)].copy()
    log.append(("generic spam moved to spam_holdout", spam.groupby("source").size().to_dict()))

    df["sample_id"] = [sha1(f"{s}|{i}")[:16] for s, i in zip(df["source"], df["raw_index"])]
    df["text_clean"] = [clean_text(s, b) for s, b in zip(df["subject"], df["body"])]
    short = df["text_clean"].str.split().str.len() < cfg["min_tokens"]
    log.append((f"near-empty (< {cfg['min_tokens']} tokens) dropped", df[short].groupby("source").size().to_dict()))
    df = df[~short].reset_index(drop=True)

    df["text_hash"] = df["text_clean"].map(sha1)
    conflict_hash = df.groupby("text_hash")["label"].nunique()
    conflict_hash = set(conflict_hash[conflict_hash > 1].index)
    n_conf_exact = df["text_hash"].isin(conflict_hash).sum()
    df = df[~df["text_hash"].isin(conflict_hash)]
    dup = df.duplicated("text_hash", keep="first")
    log.append(("exact duplicates dropped", df[dup].groupby("source").size().to_dict()))
    df = df[~dup].reset_index(drop=True)

    df["group_id"] = near_duplicate_groups(df["text_clean"].tolist(), cfg)
    n_labels = df.groupby("group_id")["label"].transform("nunique")
    conflicts = df[n_labels > 1]
    conflicts[["sample_id", "source", "label", "group_id", "subject"]].to_csv(rep_dir / "conflicts.csv", index=False)
    log.append(("label conflicts dropped (exact + near-dup)", f"{n_conf_exact} exact, {len(conflicts)} near-dup"))
    df = df[n_labels == 1].reset_index(drop=True)
    gsize = df.groupby("group_id")["group_id"].transform("size")
    df["group_id"] = df["group_id"].map(lambda g: f"g{g}")
    log.append(("rows in near-duplicate groups (size > 1)", int((gsize > 1).sum())))

    df["split"] = grouped_split(df, cfg)
    cols = ["sample_id", "source", "original_label", "label", "subject", "body", "text_clean", "group_id"]
    df[cols].to_parquet(out_dir / "emails.parquet", index=False)
    for name in ("train", "val", "test"):
        ids = sorted(df.loc[df["split"] == name, "sample_id"])
        (split_dir / f"{name}_ids.txt").write_text("\n".join(ids) + "\n")

    spam["sample_id"] = [sha1(f"{s}|{i}")[:16] for s, i in zip(spam["source"], spam["raw_index"])]
    spam["text_clean"] = [clean_text(s, b) for s, b in zip(spam["subject"], spam["body"])]
    spam = spam[spam["text_clean"].str.split().str.len() >= cfg["min_tokens"]]
    spam = spam.drop_duplicates("text_clean")
    spam["group_id"] = ""
    spam[cols].to_parquet(out_dir / "spam_holdout.parquet", index=False)

    write_report(df, spam, log, rep_dir / "data_report.md")
    print((rep_dir / "data_report.md").read_text())


def write_report(df: pd.DataFrame, spam: pd.DataFrame, log: list, path: Path) -> None:
    lines = ["# Data report", "", "Generated by `scripts/prepare_data.py`. Do not edit by hand.", "", "## Pipeline log", ""]
    lines += [f"- **{k}**: {v}" for k, v in log]
    tab = pd.crosstab(df["source"], df["split"]).reindex(columns=["train", "val", "test"])
    tab["total"] = tab.sum(axis=1)
    tab["label"] = df.groupby("source")["label"].first()
    lines += ["", "## Final counts (source x split)", "", tab.to_markdown(), ""]
    lab = pd.crosstab(df["label"], df["split"]).reindex(columns=["train", "val", "test"])
    lines += ["## Class balance (label x split)", "", lab.to_markdown(), ""]
    ntok = df["text_clean"].str.split().str.len()
    desc = ntok.groupby(df["source"]).describe(percentiles=[0.5, 0.9])[["mean", "50%", "90%", "max"]].round(0)
    lines += ["## Length in tokens after cleaning", "", desc.to_markdown(), ""]
    lines += [f"## Spam holdout (generic spam, not used for training): {len(spam)} rows", "",
              spam.groupby("source").size().to_frame("rows").to_markdown(), ""]
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
