"""Helper utilities: reproducibility, device selection, checkpoints, metering.

Everything that does not belong to a single pipeline stage (data, model,
train, evaluate, explain) lives here so the other modules stay focused.
"""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn

# ImageNet normalization statistics. The ResNet50 backbone was pretrained
# on ImageNet, so inputs must be normalized with these exact values.
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Seed every source of randomness for reproducible runs.

    Args:
        seed: The integer seed applied to Python, NumPy and PyTorch.
        deterministic: When True, force cuDNN into deterministic mode. This
            can slow training slightly but guarantees repeatable results.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        # cuDNN benchmark must be off for determinism; benchmark picks the
        # fastest kernel per shape which introduces nondeterminism.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Seed a DataLoader worker process.

    Passed as ``worker_init_fn`` so that data shuffling and augmentation
    are reproducible across multi process loading. The base seed is derived
    by PyTorch from the generator, so we only need to propagate it here.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device(prefer: str | None = None) -> torch.device:
    """Select the best available compute device.

    Order of preference is CUDA, then Apple Silicon MPS, then CPU. Pass
    ``prefer`` to force a specific device string (for example "cpu").

    Args:
        prefer: Optional explicit device string. If given and available it
            is used directly.

    Returns:
        The selected ``torch.device``.
    """
    if prefer is not None:
        return torch.device(prefer)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return the total and trainable parameter counts of a model.

    Args:
        model: The module to inspect.

    Returns:
        A tuple of (total parameters, trainable parameters).
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def get_logger(name: str = "pneumonia_xai") -> logging.Logger:
    """Create or fetch a console logger with a consistent format.

    Args:
        name: The logger name.

    Returns:
        A configured ``logging.Logger`` that writes to stdout once.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


class AverageMeter:
    """Track a running average of a streamed scalar (for example a loss)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Clear all accumulated statistics."""
        self.value: float = 0.0
        self.sum: float = 0.0
        self.count: int = 0
        self.average: float = 0.0

    def update(self, value: float, n: int = 1) -> None:
        """Add a new observation.

        Args:
            value: The observed scalar (already averaged over the batch).
            n: The number of samples this value represents (batch size).
        """
        self.value = value
        self.sum += value * n
        self.count += n
        self.average = self.sum / max(self.count, 1)


@dataclass
class TrainingHistory:
    """Container that records per epoch training and validation metrics."""

    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    val_auc: list[float] = field(default_factory=list)
    learning_rate: list[float] = field(default_factory=list)

    def update(
        self,
        train_loss: float,
        val_loss: float,
        train_acc: float,
        val_acc: float,
        val_auc: float,
        learning_rate: float,
    ) -> None:
        """Append one epoch worth of metrics."""
        self.train_loss.append(train_loss)
        self.val_loss.append(val_loss)
        self.train_acc.append(train_acc)
        self.val_acc.append(val_acc)
        self.val_auc.append(val_auc)
        self.learning_rate.append(learning_rate)

    def to_dict(self) -> dict[str, list[float]]:
        """Return the history as a plain dictionary for serialization."""
        return {
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "train_acc": self.train_acc,
            "val_acc": self.val_acc,
            "val_auc": self.val_auc,
            "learning_rate": self.learning_rate,
        }


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Persist model (and optional optimizer) state to disk.

    Args:
        path: Destination file path.
        model: The model whose ``state_dict`` is saved.
        optimizer: Optional optimizer whose state is also saved.
        epoch: Optional epoch index stored alongside the weights.
        extra: Optional dictionary of additional values to store.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload: dict[str, Any] = {"model_state_dict": model.state_dict()}
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if epoch is not None:
        payload["epoch"] = epoch
    if extra is not None:
        payload["extra"] = extra
    # Write to a temporary file and rename it into place. The rename is
    # atomic, so a crash or kill mid-save leaves the previous checkpoint
    # intact instead of a truncated file that cannot be loaded.
    tmp_path = f"{path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device | None = None,
) -> dict[str, Any]:
    """Restore model (and optional optimizer) state from disk.

    Args:
        path: Source checkpoint file path.
        model: The model to load weights into (modified in place).
        optimizer: Optional optimizer to restore.
        map_location: Where to map the loaded tensors (for example "cpu").

    Returns:
        The full checkpoint dictionary that was loaded.
    """
    checkpoint: dict[str, Any] = torch.load(path, map_location=map_location)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint


class EarlyStopping:
    """Stop training when a monitored metric stops improving.

    The monitored quantity is assumed to be a loss by default (lower is
    better). Set ``mode`` to "max" to monitor a score such as AUC.
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 1e-4,
        mode: str = "min",
    ) -> None:
        """Configure the stopping criterion.

        Args:
            patience: Number of epochs with no improvement before stopping.
            min_delta: Minimum change that counts as an improvement.
            mode: "min" to minimize the metric, "max" to maximize it.
        """
        if mode not in {"min", "max"}:
            raise ValueError("mode must be either 'min' or 'max'")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score: float | None = None
        self.should_stop = False

    def _is_improvement(self, score: float) -> bool:
        """Return True if ``score`` improves on the best seen so far."""
        if self.best_score is None:
            return True
        if self.mode == "min":
            return score < self.best_score - self.min_delta
        return score > self.best_score + self.min_delta

    def step(self, score: float) -> bool:
        """Update internal state with a new metric value.

        Args:
            score: The latest value of the monitored metric.

        Returns:
            True if this step was an improvement (and a checkpoint should
            be saved), False otherwise.
        """
        if self._is_improvement(score):
            self.best_score = score
            self.counter = 0
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False
