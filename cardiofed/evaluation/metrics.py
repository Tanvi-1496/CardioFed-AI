"""Classification and calibration metrics.

Averages are macro averages over classes: each rhythm counts equally, however rare it is.
"""

import numpy as np
from sklearn.metrics import roc_auc_score

from cardiofed.constants import CLASSES, NUM_CLASSES


def confusion_matrix(labels: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    """Rows are true classes and columns are predicted classes."""
    flat = np.asarray(labels) * NUM_CLASSES + np.asarray(predictions)
    return np.bincount(flat, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)


def _ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    return np.divide(top, bottom, out=np.zeros(len(top)), where=bottom > 0)


def confusion_metrics(confusion: np.ndarray) -> dict:
    """Everything that follows from a confusion matrix alone.

    Hospitals send confusion matrices, not predictions, so the server can add them up and get
    exact global metrics. Classes with no true examples are left out of the macro averages.
    """
    confusion = np.asarray(confusion, dtype=float)
    hit = np.diag(confusion)
    actual, predicted, total = confusion.sum(1), confusion.sum(0), confusion.sum()
    precision = _ratio(hit, predicted)
    sensitivity = _ratio(hit, actual)
    specificity = _ratio(total - actual - predicted + hit, total - actual)
    f1 = _ratio(2 * hit, actual + predicted)
    present = actual > 0
    return {
        "accuracy": float(hit.sum() / total),
        "precision": float(precision[present].mean()),
        "sensitivity": float(sensitivity[present].mean()),
        "specificity": float(specificity[present].mean()),
        "macro_f1": float(f1[present].mean()),
        "per_class": [
            {
                "class": CLASSES[i],
                "support": int(actual[i]),
                "precision": float(precision[i]),
                "sensitivity": float(sensitivity[i]),
                "specificity": float(specificity[i]),
                "f1": float(f1[i]),
            }
            for i in range(NUM_CLASSES)
        ],
    }


def brier_score(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """Multi-class Brier score: mean squared distance to the one-hot label, from 0 to 2."""
    return float(((probabilities - np.eye(NUM_CLASSES)[labels]) ** 2).sum(1).mean())


def reliability_bins(probabilities: np.ndarray, labels: np.ndarray, bins: int = 15) -> list[dict]:
    """Confidence against accuracy of the top prediction, in equal-width confidence bins."""
    confidence = probabilities.max(1)
    correct = probabilities.argmax(1) == labels
    index = np.clip(np.ceil(confidence * bins).astype(int) - 1, 0, bins - 1)
    output = []
    for value in range(bins):
        rows = index == value
        count = int(rows.sum())
        output.append(
            {
                "lower": value / bins,
                "upper": (value + 1) / bins,
                "count": count,
                "confidence": float(confidence[rows].mean()) if count else None,
                "accuracy": float(correct[rows].mean()) if count else None,
            }
        )
    return output


def expected_calibration_error(reliability: list[dict]) -> float:
    total = sum(b["count"] for b in reliability)
    gaps = (b["count"] * abs(b["accuracy"] - b["confidence"]) for b in reliability if b["count"])
    return float(sum(gaps) / total)


def macro_auc(probabilities: np.ndarray, labels: np.ndarray) -> float | None:
    """One-versus-rest ROC-AUC, averaged over classes with both positives and negatives."""
    scores = [
        roc_auc_score(labels == i, probabilities[:, i])
        for i in range(NUM_CLASSES)
        if 0 < (labels == i).sum() < len(labels)
    ]
    return float(np.mean(scores)) if scores else None


def evaluate_probabilities(probabilities: np.ndarray, labels: np.ndarray) -> dict:
    confusion = confusion_matrix(labels, probabilities.argmax(1))
    reliability = reliability_bins(probabilities, labels)
    return {
        "records": len(labels),
        **confusion_metrics(confusion),
        "roc_auc": macro_auc(probabilities, labels),
        "brier": brier_score(probabilities, labels),
        "ece": expected_calibration_error(reliability),
        "reliability": reliability,
        "confusion": confusion.tolist(),
    }


def bootstrap_macro_f1(
    labels: np.ndarray,
    predictions: np.ndarray,
    patients: np.ndarray,
    repeats: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """95% percentile interval for macro F1, resampling patients rather than records."""
    rng = np.random.default_rng(seed)
    _, owner = np.unique(patients, return_inverse=True)
    count = owner.max() + 1
    per_patient = np.zeros((count, NUM_CLASSES, NUM_CLASSES))
    np.add.at(per_patient, (owner, labels, predictions), 1)
    scores = [
        confusion_metrics(np.tensordot(weights, per_patient, 1))["macro_f1"]
        for weights in rng.multinomial(count, np.full(count, 1 / count), size=repeats)
    ]
    low, high = np.percentile(scores, (2.5, 97.5))
    return float(low), float(high)
