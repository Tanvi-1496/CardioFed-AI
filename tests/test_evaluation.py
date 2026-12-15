import numpy as np
import pytest
from scipy.special import softmax
from sklearn import metrics as reference

from cardiofed.evaluation.calibration import (
    TEMPERATURES,
    best_temperature,
    calibrated_probabilities,
    temperature_losses,
)
from cardiofed.evaluation.metrics import (
    bootstrap_macro_f1,
    brier_score,
    confusion_matrix,
    confusion_metrics,
    evaluate_probabilities,
)


@pytest.fixture
def scored():
    rng = np.random.default_rng(0)
    labels = rng.choice(5, 600, p=(0.6, 0.1, 0.1, 0.1, 0.1))
    logits = rng.normal(size=(600, 5)) + 2 * np.eye(5)[labels]
    return logits, labels


def test_metrics_agree_with_scikit_learn(scored):
    logits, labels = scored
    p = softmax(logits, axis=1)
    y = p.argmax(1)
    result = evaluate_probabilities(p, labels)
    macro = {"average": "macro"}
    assert result["accuracy"] == pytest.approx(reference.accuracy_score(labels, y))
    assert result["macro_f1"] == pytest.approx(reference.f1_score(labels, y, **macro))
    assert result["precision"] == pytest.approx(reference.precision_score(labels, y, **macro))
    assert result["sensitivity"] == pytest.approx(reference.recall_score(labels, y, **macro))
    assert result["roc_auc"] == pytest.approx(
        reference.roc_auc_score(labels, p, multi_class="ovr", **macro)
    )
    assert np.array_equal(result["confusion"], reference.confusion_matrix(labels, y))
    binary = reference.confusion_matrix(labels == 2, y == 2)
    assert result["per_class"][2]["specificity"] == pytest.approx(binary[0, 0] / binary[0].sum())


def test_summed_hospital_matrices_equal_pooled_metrics(scored):
    logits, labels = scored
    y = logits.argmax(1)
    parts = np.array_split(np.arange(600), 4)
    total = sum(confusion_matrix(labels[p], y[p]) for p in parts)
    assert confusion_metrics(total) == confusion_metrics(confusion_matrix(labels, y))


def test_calibration_extremes():
    labels = np.array([0, 1, 2, 3])
    perfect = np.eye(5)[labels]
    assert brier_score(perfect, labels) == 0
    assert evaluate_probabilities(perfect, labels)["ece"] == pytest.approx(0)
    wrong = np.eye(5)[(labels + 1) % 5]
    assert brier_score(wrong, labels) == 2
    assert evaluate_probabilities(wrong, labels)["ece"] == pytest.approx(1)


def test_federated_temperature_matches_pooled_and_fixes_overconfidence(scored):
    logits, labels = scored
    overconfident = logits * 4
    parts = np.array_split(np.arange(600), 4)
    shared = best_temperature([temperature_losses(overconfident[p], labels[p]) for p in parts])
    assert shared == best_temperature([temperature_losses(overconfident, labels)])
    assert TEMPERATURES[0] < shared < TEMPERATURES[-1]
    before = evaluate_probabilities(calibrated_probabilities(overconfident, 1), labels)
    after = evaluate_probabilities(calibrated_probabilities(overconfident, shared), labels)
    assert after["ece"] < before["ece"]
    assert after["accuracy"] == before["accuracy"]


def test_bootstrap_interval_contains_the_estimate(scored):
    logits, labels = scored
    y = logits.argmax(1)
    low, high = bootstrap_macro_f1(labels, y, np.arange(600) // 2, repeats=200)
    assert low < confusion_metrics(confusion_matrix(labels, y))["macro_f1"] < high
