"""Pneumonia detection with Explainable AI.

A modular PyTorch pipeline for detecting pneumonia from pediatric chest
X-rays using a transfer-learning ResNet50 backbone, with Grad-CAM based
visual explanations to verify the model attends to clinically relevant
lung regions.
"""

from __future__ import annotations

__version__ = "1.0.0"

__all__ = [
    "dataset",
    "model",
    "train",
    "evaluate",
    "explain",
    "utils",
]
