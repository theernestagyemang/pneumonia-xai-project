"""Metric computation and reporting for the pneumonia classifier.

Given the clinical setting and the severe class imbalance, plain accuracy is
misleading. We therefore report accuracy, precision, recall (sensitivity),
specificity, F1 and ROC AUC, treating PNEUMONIA as the positive class. All
calculations go through scikit-learn and are guarded against the degenerate
single class case so they never raise on an unusual batch.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .dataset import POSITIVE_CLASS_INDEX
from .utils import get_logger

logger = get_logger()


@dataclass
class EvaluationResult:
    """Structured container for a full evaluation pass."""

    loss: float
    accuracy: float
    precision: float
    recall: float
    specificity: float
    f1: float
    auc: float
    confusion_matrix: list[list[int]] = field(default_factory=list)
    class_names: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a JSON serializable dictionary."""
        return {
            "loss": self.loss,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "specificity": self.specificity,
            "f1": self.f1,
            "auc": self.auc,
            "confusion_matrix": self.confusion_matrix,
            "class_names": list(self.class_names),
        }

    def summary(self) -> str:
        """Return a human readable multi line summary string."""
        lines = [
            f"Accuracy    : {self.accuracy:.4f}",
            f"Precision   : {self.precision:.4f}  (PNEUMONIA positive)",
            f"Recall      : {self.recall:.4f}  (sensitivity, true positive rate)",
            f"Specificity : {self.specificity:.4f}  (true negative rate)",
            f"F1 score    : {self.f1:.4f}",
            f"AUC-ROC     : {self.auc:.4f}",
            f"Loss        : {self.loss:.4f}",
        ]
        if self.confusion_matrix:
            lines.append("Confusion matrix [rows=true, cols=pred]:")
            header = "            " + "  ".join(f"{c:>10}" for c in self.class_names)
            lines.append(header)
            for name, row in zip(self.class_names, self.confusion_matrix):
                cells = "  ".join(f"{v:>10d}" for v in row)
                lines.append(f"{name:>10}  {cells}")
        return "\n".join(lines)


@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run the model over a loader and gather labels, predictions and probs.

    Args:
        model: The trained model (set to eval mode internally).
        loader: The DataLoader to iterate over.
        device: The compute device.
        criterion: Optional loss function; if given the mean loss is
            returned, otherwise the loss is reported as 0.

    Returns:
        A tuple ``(y_true, y_pred, y_prob, mean_loss)`` where ``y_prob`` is
        the predicted probability of the positive (PNEUMONIA) class.
    """
    model.eval()
    all_labels: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    running_loss = 0.0
    sample_count = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        # Keep the ground truth labels on the CPU. Round tripping them
        # through an accelerator (then back via .numpy()) can race on MPS
        # and yield uninitialized memory, so the original tensor is the one
        # we record. A separate device copy is made only for the loss.
        labels_on_device = labels.to(device)

        logits = model(images)
        if criterion is not None:
            loss = criterion(logits, labels_on_device)
            running_loss += loss.item() * images.size(0)
        sample_count += images.size(0)

        probabilities = torch.softmax(logits, dim=1)
        predictions = torch.argmax(logits, dim=1)

        # Copy out of torch owned storage so the arrays stay valid after the
        # backing tensors are freed on the next iteration.
        all_labels.append(labels.numpy().copy())
        all_preds.append(predictions.detach().cpu().numpy().copy())
        all_probs.append(
            probabilities[:, POSITIVE_CLASS_INDEX].detach().cpu().numpy().copy()
        )

    mean_loss = running_loss / max(sample_count, 1)
    return (
        np.concatenate(all_labels),
        np.concatenate(all_preds),
        np.concatenate(all_probs),
        mean_loss,
    )


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute binary ROC AUC, returning NaN when only one class is present.

    ROC AUC is undefined if the labels contain a single class, so we guard
    against that to keep validation passes from crashing on a homogeneous
    batch. The positive class scores in ``y_prob`` are passed directly,
    which keeps the call unambiguously binary for scikit-learn.

    Args:
        y_true: Ground truth binary labels.
        y_prob: Predicted probability of the positive class.

    Returns:
        The ROC AUC, or ``float('nan')`` when it cannot be computed.
    """
    if np.unique(y_true).size < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def _specificity_from_confusion(
    cm: np.ndarray, positive_index: int = POSITIVE_CLASS_INDEX
) -> float:
    """Derive specificity (true negative rate) from a 2x2 confusion matrix.

    Specificity is ``TN / (TN + FP)`` where the negative class is the one
    that is not the positive index. Returns 0 when there are no true
    negatives or false positives to divide by.

    Args:
        cm: A 2x2 confusion matrix with rows as truth and columns as
            predictions, ordered by class index.
        positive_index: The column and row index of the positive class.

    Returns:
        The specificity in the range [0, 1].
    """
    negative_index = 1 - positive_index
    true_negative = cm[negative_index, negative_index]
    false_positive = cm[negative_index, positive_index]
    denominator = true_negative + false_positive
    if denominator == 0:
        return 0.0
    return float(true_negative / denominator)


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module | None = None,
    class_names: tuple[str, ...] = ("NORMAL", "PNEUMONIA"),
    verbose: bool = False,
) -> EvaluationResult:
    """Evaluate a model and compute the full suite of metrics.

    Args:
        model: The trained model.
        loader: The DataLoader to evaluate on (for example the test set).
        device: The compute device.
        criterion: Optional loss function for reporting loss.
        class_names: Ordered class names matching label indices.
        verbose: If True, print the formatted metric report.

    Returns:
        A populated :class:`EvaluationResult`.
    """
    y_true, y_pred, y_prob, mean_loss = collect_predictions(
        model, loader, device, criterion
    )

    # Force a full 2x2 matrix even if a class is missing from this split so
    # specificity and the report stay well defined.
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    result = EvaluationResult(
        loss=float(mean_loss),
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(
            precision_score(
                y_true, y_pred, pos_label=POSITIVE_CLASS_INDEX, zero_division=0
            )
        ),
        recall=float(
            recall_score(
                y_true, y_pred, pos_label=POSITIVE_CLASS_INDEX, zero_division=0
            )
        ),
        specificity=_specificity_from_confusion(cm),
        f1=float(
            f1_score(
                y_true, y_pred, pos_label=POSITIVE_CLASS_INDEX, zero_division=0
            )
        ),
        auc=_safe_auc(y_true, y_prob),
        confusion_matrix=cm.tolist(),
        class_names=class_names,
    )

    if verbose:
        logger.info("Evaluation results:\n%s", result.summary())

    return result


def save_metrics(result: EvaluationResult, path: str) -> None:
    """Write an evaluation result to a JSON file.

    Args:
        result: The evaluation result to persist.
        path: Destination JSON path.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result.to_dict(), handle, indent=2)
