"""Export redacted examples from the public test split and spam holdout."""

import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MAX_BODY_CHARS = 1500
COLUMNS = ["sample_id", "subject", "body", "source", "label", "original_label"]
TEST_EXAMPLES = (
    ("0c9e45aa3e235852", "Nazario", 1),
    ("1a8838efc6091267", "Nazario", 1),
    ("27c257ef2723b767", "Nazario", 1),
    ("3c900d5107ee136f", "Nigerian_Fraud", 1),
    ("37d8d762d45a409f", "Nigerian_Fraud", 1),
    ("009c0159a8261470", "Enron", 0),
    ("28d9bd43140e7bba", "Ling", 0),
)
SPAM_EXAMPLE = "03a7c95695822c89"
EMAIL_ADDRESS = re.compile(r"[\w.!#$%&'*+/=?^_`{|}~+-]+[ \t]*@[ \t]*[\w-]+(?:[ \t]*\.[ \t]*[\w-]+)*")
WEB_URL = re.compile(r"\b(?:https?\s*:\s*/\s*/\s*|ftp\s*:\s*/\s*/\s*|www\s*\.\s*)[^\s<>\"']+", re.I)


def redact(value: str) -> str:
    """Replace addresses and use a reserved example URL for original links."""
    return WEB_URL.sub("https://example.com/", EMAIL_ADDRESS.sub("user@example.com", value)).strip()


def export_example(row: pd.Series, label: int | None) -> dict:
    subject = redact(row["subject"])
    body = redact(row["body"])
    if len(body) > MAX_BODY_CHARS:
        body = body[: MAX_BODY_CHARS - 1].rstrip() + "…"
    return {"subject": subject, "body": body, "source": row["source"], "label": label}


def main() -> None:
    data = ROOT / "data"
    test_ids = set((data / "splits" / "test_ids.txt").read_text(encoding="utf-8").splitlines())
    emails = pd.read_parquet(data / "processed" / "emails.parquet", columns=COLUMNS).set_index("sample_id")
    examples = []
    for sample_id, source, label in TEST_EXAMPLES:
        if sample_id not in test_ids:
            raise ValueError(f"Example {sample_id} is missing from the test split")
        row = emails.loc[sample_id]
        if (row["source"], row["label"]) != (source, label):
            raise ValueError(f"Source or label changed for test example {sample_id}")
        examples.append(export_example(row, label))

    spam = pd.read_parquet(data / "processed" / "spam_holdout.parquet", columns=COLUMNS).set_index("sample_id")
    row = spam.loc[SPAM_EXAMPLE]
    if row["source"] != "CEAS_08" or row["original_label"] != 1 or SPAM_EXAMPLE in test_ids:
        raise ValueError(f"Example {SPAM_EXAMPLE} is not in the expected generic spam holdout")
    examples.append(export_example(row, None))

    path = ROOT / "app" / "examples" / "examples.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(examples, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
