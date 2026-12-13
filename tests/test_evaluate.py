import numpy as np
import pandas as pd
import pytest

from src.evaluate import evaluate, save_run, select_threshold


def test_select_threshold_maximizes_f1():
    assert select_threshold([1, 1, 0, 1, 0, 0], [0.95, 0.9, 0.8, 0.7, 0.6, 0.5]) == 0.7


def test_select_threshold_breaks_f1_tie_with_higher_recall():
    assert select_threshold([1, 0, 0, 1], [0.9, 0.8, 0.7, 0.6]) == 0.6


def test_select_threshold_treats_equal_probabilities_as_one_group():
    threshold = select_threshold([1, 0, 1, 0], [0.8, 0.8, 0.6, 0.1])
    assert threshold == 0.6


def test_evaluate_binary_metrics_use_inclusive_threshold():
    metrics = evaluate([0, 0, 1, 1], [0.1, 0.8, 0.7, 0.4], threshold=0.7)

    assert metrics == pytest.approx({
        "accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1": 0.5,
        "roc_auc": 0.5, "pr_auc": 7 / 12, "tn": 1, "fp": 1, "fn": 1, "tp": 1,
    })


def test_evaluate_legitimate_only_split():
    metrics = evaluate([0, 0], [0.1, 0.8], threshold=0.5)

    assert metrics["roc_auc"] is None
    assert metrics["pr_auc"] == metrics["precision"] == metrics["recall"] == metrics["f1"] == 0.0
    assert (metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]) == (1, 1, 0, 0)


def test_save_run_applies_validation_threshold_to_test_rows(tmp_path):
    val = pd.DataFrame({"sample_id": ["v1", "v2"], "source": ["Enron", "Nazario"], "label": [0, 1]})
    test = pd.DataFrame(
        {"sample_id": ["t1", "t2"], "source": ["Nazario", "Enron"], "label": [1, 0]},
        index=[10, 5],
    )
    history = [{"epoch": 1, "train_loss": 0.5, "val_loss": 0.4, "val_pr_auc": 1.0, "val_f1": 1.0}]
    report = save_run(tmp_path, {"run_name": "test"}, val["label"], [0.4, 0.9], val,
                      test["label"], np.array([0.8, 0.3]), test, history)

    assert report["threshold"] == 0.9
    assert report["metrics_test"]["fn"] == 1
    predictions = pd.read_csv(tmp_path / "predictions_test.csv")
    assert list(predictions.columns) == ["sample_id", "source", "label", "prob", "pred"]
    assert predictions["sample_id"].tolist() == ["t1", "t2"]
    assert predictions["pred"].tolist() == [0, 0]
    for plot in ("confusion_matrix", "pr_curve", "roc_curve", "training_curves"):
        assert (tmp_path / f"{plot}.png").stat().st_size > 0
    assert pd.read_csv(tmp_path / "history.csv").to_dict("records") == history
