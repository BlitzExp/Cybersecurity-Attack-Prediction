"""Deterministic split-conformal prediction sets and probability diagnostics."""

import numpy as np
from sklearn.metrics import confusion_matrix

from revision_data import CLASSES


def conformal_sets(calibration, labels, test, alpha, mondrian):
    """Use the finite-sample rank with ties included and an infinity sentinel."""
    scores = 1.0 - calibration[np.arange(len(labels)), labels].astype(np.float64)
    thresholds = []
    sizes = []
    for class_id in range(len(CLASSES)):
        reference = scores[labels == class_id] if mondrian else scores
        size = len(reference)
        rank = int(np.ceil((size + 1) * (1 - alpha)))
        threshold = np.partition(reference, rank - 1)[rank - 1] if rank <= size else None
        thresholds.append(None if threshold is None else float(threshold))
        sizes.append(size)
    limits = np.array([np.inf if t is None else t for t in thresholds])
    raw = (1.0 - test.astype(np.float64)) <= limits
    return raw, thresholds, sizes


def reliability(probability, events, n_bins):
    indices = np.minimum((probability * n_bins).astype(int), n_bins - 1)
    counts = np.bincount(indices, minlength=n_bins)
    predicted = np.bincount(indices, weights=probability, minlength=n_bins)
    observed = np.bincount(indices, weights=events, minlength=n_bins)
    rows = [
        {"bin": int(i), "n": int(counts[i]), "mean_probability": predicted[i] / counts[i],
         "event_rate": observed[i] / counts[i]}
        for i in np.flatnonzero(counts)
    ]
    return float(np.abs(predicted - observed).sum() / len(probability)), rows


def evaluate(calibration, y_cal, probabilities, y, groups, scenarios, config, mondrian):
    for matrix in (calibration, probabilities):
        if (not np.isfinite(matrix).all() or matrix.min() < 0 or matrix.max() > 1
                or not np.allclose(matrix.sum(axis=1), 1, atol=1e-6, rtol=0)):
            raise ValueError("Classifier outputs must be finite probability vectors")
    raw, thresholds, cal_sizes = conformal_sets(
        calibration, y_cal, probabilities, config["alpha"], mondrian
    )
    n = len(y)
    rows = np.arange(n)
    top = probabilities.argmax(axis=1)
    correct = top == y
    true_probabilities = probabilities[rows, y].astype(np.float64)
    top_probabilities = probabilities[rows, top]
    sizes = raw.sum(axis=1)
    contains_truth = raw[rows, y]
    empty = sizes == 0
    fallback = empty & (top_probabilities >= config["fallback_min_probability"])
    final_hit = contains_truth | (fallback & correct)
    final_size = sizes + fallback
    assert not np.any(contains_truth & empty)

    def metrics(index):
        raw_hit = contains_truth[index]
        accepted = fallback[index]
        point_hit = correct[index]
        return {
            "n": len(raw_hit),
            "point_correct": int(point_hit.sum()),
            "point_accuracy": float(point_hit.mean()),
            "raw_hits": int(raw_hit.sum()),
            "raw_coverage": float(raw_hit.mean()),
            "raw_empty_count": int(empty[index].sum()),
            "raw_empty_rate": float(empty[index].mean()),
            "raw_mean_size": float(sizes[index].mean()),
            "raw_multiple_rate": float((sizes[index] > 1).mean()),
            "fallback_count": int(accepted.sum()),
            "fallback_rate": float(accepted.mean()),
            "fallback_correct": int((accepted & point_hit).sum()),
            "fallback_accuracy": float(point_hit[accepted].mean()) if accepted.any() else None,
            "final_hits": int(final_hit[index].sum()),
            "final_coverage": float(final_hit[index].mean()),
            "final_mean_size": float(final_size[index].mean()),
            "final_empty_rate": float((final_size[index] == 0).mean()),
        }

    cm = confusion_matrix(y, top, labels=range(len(CLASSES)))
    support = cm.sum(axis=1)
    positive = cm.sum(axis=0)
    true_positive = np.diag(cm)
    f1 = np.divide(2 * true_positive, support + positive,
                   out=np.zeros(len(CLASSES)), where=(support + positive) > 0)
    precision = np.divide(true_positive, positive,
                          out=np.zeros(len(CLASSES)), where=positive > 0)

    overall = metrics(slice(None))
    overall["macro_f1"] = float(f1[support > 0].mean())
    overall["log_loss"] = float(-np.log(np.maximum(true_probabilities, 1e-15)).mean())
    overall["brier"] = float(
        (np.square(probabilities.astype(np.float64)).sum(axis=1) - 2 * true_probabilities + 1).mean()
    )
    bins = config["calibration_bins"]
    overall["top_ece"], top_reliability = reliability(top_probabilities, correct, bins)
    per_class = []
    probability_reliability = {"Top label": top_reliability}
    for i, name in enumerate(CLASSES):
        actual = y == i
        probability = probabilities[:, i]
        ece, probability_reliability[name] = reliability(probability, actual, bins)
        if support[i]:
            per_class.append({
                "name": name, **metrics(actual), "precision": float(precision[i]),
                "f1": float(f1[i]), "ovr_ece": ece,
                "ovr_brier": float(np.square(probability.astype(np.float64) - actual).mean()),
                "positive_mean_probability": float(probability[actual].mean()),
            })
    overall["macro_ovr_ece"] = float(np.mean([item["ovr_ece"] for item in per_class]))
    per_scenario = [
        {"name": name, "class": CLASSES[label], **metrics(groups == i)}
        for i, (name, label) in enumerate(scenarios) if np.any(groups == i)
    ]
    return {
        "overall": overall,
        "per_class": per_class,
        "per_scenario": per_scenario,
        "reliability": probability_reliability,
        "confusion": cm.tolist(),
        "conformal": {"thresholds": thresholds, "reference_sizes": cal_sizes},
    }
