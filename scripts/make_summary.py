"""Collect test results in CSV and Markdown summaries."""

import csv
import json
from pathlib import Path

COLUMNS = {
    "run_name": "Run",
    "threshold": "Threshold",
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
    "tn": "TN",
    "fp": "FP",
    "fn": "FN",
    "tp": "TP",
}


def markdown_table(rows: list[dict]) -> str:
    def format_value(value) -> str:
        if value is None:
            return "—"
        return f"{value:.4f}" if isinstance(value, float) else str(value)

    body = ["| " + " | ".join(COLUMNS.values()) + " |", "|" + " --- |" * len(COLUMNS)]
    body.extend("| " + " | ".join(format_value(row[key]) for key in COLUMNS) + " |" for row in rows)
    return "\n".join(body)


def main() -> None:
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    rows = []
    for metrics_path in sorted(results_dir.glob("*/metrics_test.json")):
        run_dir = metrics_path.parent
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        threshold = json.loads((run_dir / "threshold.json").read_text(encoding="utf-8"))
        rows.append({"run_name": run_dir.name, "threshold": threshold["threshold"], **metrics})

    with (results_dir / "summary.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(COLUMNS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    main_runs = [row for row in rows if not row["run_name"].startswith("xs_")]
    cross_source = [row for row in rows if row["run_name"].startswith("xs_")]
    (results_dir / "summary.md").write_text(
        f"# Test results\n\n## Main runs\n\n{markdown_table(main_runs)}\n\n"
        f"## Cross-source runs\n\n{markdown_table(cross_source)}\n",
        encoding="utf-8",
    )
    print(f"Summarized {len(rows)} runs in {results_dir}")


if __name__ == "__main__":
    main()
