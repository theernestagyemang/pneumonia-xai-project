"""Operating threshold selection on validation data and error categorisation."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_curve

CATEGORIES: tuple[str, ...] = ("TP", "FP", "FN", "TN")


def threshold_for_sensitivity(labels: np.ndarray, probs: np.ndarray, min_sensitivity: float = 0.90) -> dict:
    """Highest-specificity threshold whose sensitivity is at least ``min_sensitivity``.

    Must be computed on validation data and then applied unchanged to the test
    set. A case is called positive when ``prob >= threshold``.
    """
    fpr, tpr, thresholds = roc_curve(labels, probs)
    # tpr and fpr never decrease as the threshold falls, so the first index
    # meeting the sensitivity target also has the lowest false positive rate.
    index = int(np.argmax(tpr >= min_sensitivity))
    return {
        "threshold": float(thresholds[index]),
        "rule": f"max specificity subject to sensitivity >= {min_sensitivity}",
        "val_sensitivity": float(tpr[index]),
        "val_specificity": float(1 - fpr[index]),
    }


def categorize(labels: np.ndarray, probs: np.ndarray, threshold: float) -> np.ndarray:
    """Label each case TP, FP, FN or TN at ``threshold``."""
    predicted = probs >= threshold
    actual = labels == 1
    out = np.empty(labels.shape, dtype=object)
    out[predicted & actual] = "TP"
    out[predicted & ~actual] = "FP"
    out[~predicted & actual] = "FN"
    out[~predicted & ~actual] = "TN"
    return out


def sample_cases(
    categories: np.ndarray,
    probs: np.ndarray,
    per_category: int,
    wanted: tuple[str, ...] = ("TP", "FP", "FN"),
    mode: str = "random",
    seed: int = 0,
) -> dict[str, list[int]]:
    """Pick case indices per category for visual audit.

    ``random`` draws a seeded uniform sample, which is what supports general
    statements in a discussion chapter. ``confident`` takes the most
    confidently wrong (or right) cases, which is useful for spotting
    systematic failure modes but is not representative.
    """
    rng = np.random.default_rng(seed)
    picked: dict[str, list[int]] = {}
    for category in wanted:
        indices = np.flatnonzero(categories == category)
        if indices.size == 0:
            picked[category] = []
            continue
        if mode == "random":
            chosen = rng.choice(indices, size=min(per_category, indices.size), replace=False)
        elif mode == "confident":
            # Positive calls: highest probability first; negative calls: lowest.
            descending = category in ("TP", "FP")
            order = np.argsort(-probs[indices] if descending else probs[indices], kind="stable")
            chosen = indices[order[:per_category]]
        else:
            raise ValueError("mode must be 'random' or 'confident'")
        picked[category] = sorted(int(i) for i in chosen)
    return picked
