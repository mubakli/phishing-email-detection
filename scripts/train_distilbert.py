"""Fine-tune and evaluate DistilBERT."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate import save_run
from src.training import model_directory, resolve_device, seed_torch, training_inputs


def main() -> None:
    config, train, val, test, requested_device = training_inputs("distilbert")
    from src.models.distilbert import make_loader, score_distilbert, train_distilbert

    device = resolve_device(requested_device)
    print(f"Device: {device}")
    seed_torch(config["seed"])
    model, tokenizer, history = train_distilbert(train, val, config, device, model_directory(config))
    p_val, _ = score_distilbert(model, make_loader(val["text_clean"], tokenizer, config), device)
    p_test, _ = score_distilbert(model, make_loader(test["text_clean"], tokenizer, config), device)
    save_run(
        Path("results") / config["run_name"], config,
        val["label"], p_val, val, test["label"], p_test, test, history,
    )


if __name__ == "__main__":
    main()
