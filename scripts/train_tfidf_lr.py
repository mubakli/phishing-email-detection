"""Train and evaluate the TF-IDF baseline."""

import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate import save_run
from src.models.tfidf_lr import train_tfidf_lr
from src.training import model_directory, training_inputs


def main() -> None:
    config, train, val, test, _ = training_inputs("tfidf_lr")
    model = train_tfidf_lr(train, val, config)
    joblib.dump(model, model_directory(config) / "pipeline.joblib")
    save_run(
        Path("results") / config["run_name"], config,
        val["label"], model.predict_proba(val["text_clean"])[:, 1], val,
        test["label"], model.predict_proba(test["text_clean"])[:, 1], test,
    )


if __name__ == "__main__":
    main()
