"""Train and evaluate the attention BiLSTM."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate import save_run
from src.training import model_directory, resolve_device, seed_torch, training_inputs


def main() -> None:
    config, train, val, test, requested_device = training_inputs("bilstm")
    from src.models.bilstm import make_loader, score_bilstm, train_bilstm

    device = resolve_device(requested_device)
    print(f"Device: {device}")
    seed_torch(config["seed"])
    model_dir = model_directory(config)
    model, vocab, history = train_bilstm(train, val, config, device, model_dir)
    (model_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

    p_val, _ = score_bilstm(model, make_loader(val["text_clean"], vocab, config), device)
    p_test, _ = score_bilstm(model, make_loader(test["text_clean"], vocab, config), device)
    save_run(
        Path("results") / config["run_name"], config,
        val["label"], p_val, val, test["label"], p_test, test, history,
    )


if __name__ == "__main__":
    main()
