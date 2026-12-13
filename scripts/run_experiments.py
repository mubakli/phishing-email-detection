"""Run main and cross-source experiments for the selected models."""

import argparse
import subprocess
import sys
from pathlib import Path

MODELS = ("tfidf_lr", "bilstm", "distilbert")
CROSS_SOURCE_RUNS = ("xs_train_nazario", "xs_train_nigerian", "xs_holdout_ceas")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    args = parser.parse_args()

    scripts_dir = Path(__file__).resolve().parent
    for model in args.models:
        runs = (model, *(f"{experiment}_{model}" for experiment in CROSS_SOURCE_RUNS))
        for run in runs:
            print(f"Running {run}", flush=True)
            subprocess.run(
                [sys.executable, str(scripts_dir / f"train_{model}.py"), "--config", f"configs/{run}.yaml"],
                check=True,
            )


if __name__ == "__main__":
    main()
