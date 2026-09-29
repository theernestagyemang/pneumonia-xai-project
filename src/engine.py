"""Architecture agnostic training engine.

The same functions train every backbone, which is what makes the ResNet50
versus DenseNet121 comparison fair. Training runs in two phases:

1. ``warmup``: backbone frozen, only the new head trains. This stops large
   gradients from the randomly initialised head from damaging the
   pretrained features.
2. ``finetune``: stages from ``unfreeze_from`` onward train with a lower
   backbone learning rate, cosine decay and early stopping.

Model selection uses validation AUROC, which does not depend on a decision
threshold; ties within ``min_delta`` go to the lower validation loss. The
operating threshold is chosen later, on the validation set, in evaluation.

Each piece (``train_one_epoch``, ``validate``, ``compute_metrics``,
``make_scheduler``) can be called on its own from a notebook; ``fit`` wires
them together.
"""

from __future__ import annotations

import contextlib
import csv
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .architectures import (
    ArchSpec,
    build_param_groups,
    configure_trainable,
    set_train_mode,
)
from .dataset import CLASS_NAMES, POSITIVE_CLASS_INDEX
from .repro import peak_memory_gb, seed_epoch
from .utils import count_parameters, get_logger, save_checkpoint

logger = get_logger()

HISTORY_FIELDS: tuple[str, ...] = (
    "epoch",
    "phase",
    "train_loss",
    "train_auroc",
    "val_loss",
    "val_auroc",
    "val_auprc",
    "val_sensitivity",
    "val_specificity",
    "val_balanced_accuracy",
    "lr_head",
    "lr_backbone",
    "epoch_seconds",
    "memory_gb",
    "is_best",
)


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


@dataclass
class PhaseConfig:
    """One training phase."""

    name: str
    epochs: int
    unfreeze_from: int
    head_lr: float
    backbone_lr: float
    cosine: bool
    early_stopping: bool


@dataclass
class FitConfig:
    """Everything :func:`fit` needs besides the model and data."""

    seed: int
    phases: list[PhaseConfig] = field(default_factory=list)
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0
    patience: int = 6
    min_delta: float = 1e-4
    min_lr_factor: float = 0.01
    accum_steps: int = 1
    grad_clip_norm: float | None = 1.0
    amp: bool = False
    # Limits training batches per epoch (smoke tests); validation is never truncated.
    max_batches: int | None = None
    tensorboard: bool = False
    show_progress: bool = True


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def compute_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    """Threshold free and fixed threshold metrics for the positive class.

    The 0.5 threshold metrics are only for monitoring. With a class weighted
    loss the probabilities are not calibrated to prevalence, so the reported
    operating point must be chosen on validation data during evaluation.
    """
    metrics = {
        "auroc": float("nan"),
        "auprc": float("nan"),
        "sensitivity": float("nan"),
        "specificity": float("nan"),
        "balanced_accuracy": float("nan"),
    }
    if labels.size == 0:
        return metrics
    preds = (probs >= threshold).astype(int)
    positives = labels == POSITIVE_CLASS_INDEX
    if positives.any() and (~positives).any():
        metrics["auroc"] = float(roc_auc_score(labels, probs))
        metrics["auprc"] = float(average_precision_score(labels, probs))
    if positives.any():
        metrics["sensitivity"] = float((preds[positives] == 1).mean())
    if (~positives).any():
        metrics["specificity"] = float((preds[~positives] == 0).mean())
    metrics["balanced_accuracy"] = float(
        np.nanmean([metrics["sensitivity"], metrics["specificity"]])
    )
    return metrics


# --------------------------------------------------------------------------
# One epoch of training and one validation pass
# --------------------------------------------------------------------------


def _autocast(device: torch.device, amp: bool):
    """Mixed precision on CUDA only; MPS and CPU run in float32."""
    if amp and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def _positive_probs(logits: torch.Tensor) -> np.ndarray:
    probs = torch.softmax(logits.detach().float(), dim=1)[:, POSITIVE_CLASS_INDEX]
    return probs.cpu().numpy().copy()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    frozen_modules: list[nn.Module] | None = None,
    accum_steps: int = 1,
    grad_clip_norm: float | None = None,
    scaler: torch.amp.GradScaler | None = None,
    amp: bool = False,
    max_batches: int | None = None,
    show_progress: bool = True,
) -> dict:
    """Train for one epoch with optional gradient accumulation.

    Gradient accumulation reproduces the *gradient* of a larger batch, but
    BatchNorm still normalises over each micro batch. Keep the micro batch
    at 16 or above where memory allows.

    Returns:
        ``loss`` (sample weighted mean) and ``auroc`` computed on the
        augmented training images in train mode, so it is a monitoring
        signal only.
    """
    set_train_mode(model, frozen_modules or [])
    scaler = scaler or torch.amp.GradScaler(device.type, enabled=False)
    num_batches = len(loader) if max_batches is None else min(len(loader), max_batches)

    optimizer.zero_grad(set_to_none=True)
    loss_sum, seen = 0.0, 0
    all_probs, all_labels = [], []

    progress = tqdm(loader, total=num_batches, desc="train", leave=False, disable=not show_progress)
    for step, (images, labels) in enumerate(progress):
        if step >= num_batches:
            break
        images = images.to(device, non_blocking=True)
        targets = labels.to(device, non_blocking=True)

        with _autocast(device, amp):
            logits = model(images)
            loss = criterion(logits, targets)
        scaler.scale(loss / accum_steps).backward()

        if (step + 1) % accum_steps == 0 or step + 1 == num_batches:
            if grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(
                    [p for g in optimizer.param_groups for p in g["params"]], grad_clip_norm
                )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        batch = images.size(0)
        loss_sum += loss.item() * batch
        seen += batch
        # Labels are recorded from the CPU tensor; reading back device copies
        # on MPS has produced corrupted values in this project before.
        all_labels.append(labels.numpy().copy())
        all_probs.append(_positive_probs(logits))
        progress.set_postfix(loss=f"{loss_sum / seen:.4f}")

    labels_np = np.concatenate(all_labels) if all_labels else np.array([])
    probs_np = np.concatenate(all_probs) if all_probs else np.array([])
    return {
        "loss": loss_sum / max(seen, 1),
        "auroc": compute_metrics(labels_np, probs_np)["auroc"],
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int | None = None,
    show_progress: bool = True,
) -> dict:
    """Evaluate on a loader and return metrics plus the raw probabilities."""
    model.eval()
    num_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    loss_sum, seen = 0.0, 0
    all_probs, all_labels = [], []

    for step, (images, labels) in enumerate(
        tqdm(loader, total=num_batches, desc="val", leave=False, disable=not show_progress)
    ):
        if step >= num_batches:
            break
        images = images.to(device, non_blocking=True)
        logits = model(images)
        loss_sum += criterion(logits, labels.to(device)).item() * images.size(0)
        seen += images.size(0)
        all_labels.append(labels.numpy().copy())
        all_probs.append(_positive_probs(logits))

    labels_np = np.concatenate(all_labels)
    probs_np = np.concatenate(all_probs)
    result = compute_metrics(labels_np, probs_np)
    result.update(loss=loss_sum / max(seen, 1), labels=labels_np, probs=probs_np)
    return result


# --------------------------------------------------------------------------
# Model selection and logging
# --------------------------------------------------------------------------


class ModelSelector:
    """Track the best epoch by validation AUROC, breaking ties by loss.

    ``bad_epochs`` counts epochs without improvement and drives early
    stopping; it is reset at the start of each phase.
    """

    def __init__(self, min_delta: float = 1e-4) -> None:
        self.min_delta = min_delta
        self.best_auroc = -math.inf
        self.best_loss = math.inf
        self.best_epoch: int | None = None
        self.bad_epochs = 0

    def update(self, auroc: float, loss: float, epoch: int) -> bool:
        """Record an epoch and return True if it is the new best."""
        if math.isnan(auroc):
            improved = False
        elif auroc > self.best_auroc + self.min_delta:
            improved = True
        else:
            improved = abs(auroc - self.best_auroc) <= self.min_delta and loss < self.best_loss

        if improved:
            self.best_auroc, self.best_loss, self.best_epoch = auroc, loss, epoch
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return improved

    def state_dict(self) -> dict:
        return dict(vars(self))

    def load_state_dict(self, state: dict) -> None:
        vars(self).update(state)


class HistoryLogger:
    """Append per epoch rows to a CSV (flushed every epoch) and TensorBoard."""

    def __init__(self, run_dir: str, append: bool, tensorboard: bool, keep_through_epoch: int = 0) -> None:
        self.path = os.path.join(run_dir, "history.csv")
        exists = append and os.path.exists(self.path)
        if exists:
            # A run killed after logging an epoch but before saving last.pt
            # would repeat that epoch on resume; drop rows the checkpoint
            # does not cover.
            with open(self.path, newline="", encoding="utf-8") as handle:
                kept = [r for r in csv.DictReader(handle) if int(r["epoch"]) <= keep_through_epoch]
            with open(self.path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
                writer.writeheader()
                writer.writerows(kept)
        self._handle = open(self.path, "a" if exists else "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._handle, fieldnames=HISTORY_FIELDS)
        if not exists:
            self._writer.writeheader()
        self._tb = None
        if tensorboard:
            # Imported lazily: TensorBoard is optional and not always installed.
            from torch.utils.tensorboard import SummaryWriter

            self._tb = SummaryWriter(log_dir=os.path.join(run_dir, "tensorboard"))

    def log(self, row: dict) -> None:
        self._writer.writerow(row)
        self._handle.flush()
        if self._tb is not None:
            for key, value in row.items():
                if isinstance(value, (int, float)) and key != "epoch":
                    self._tb.add_scalar(key, value, row["epoch"])
            self._tb.flush()

    def close(self) -> None:
        self._handle.close()
        if self._tb is not None:
            self._tb.close()


# --------------------------------------------------------------------------
# Phases and the full fit
# --------------------------------------------------------------------------


def make_scheduler(optimizer: torch.optim.Optimizer, phase: PhaseConfig, min_lr_factor: float):
    """Per epoch cosine decay to ``min_lr_factor`` of each group's LR, or constant.

    A fixed schedule is used instead of ReduceLROnPlateau so the learning
    rate does not depend on noise in the (small) validation set. If early
    stopping ends the phase, the LR simply has not fully decayed.
    """

    def factor(epoch_index: int) -> float:
        if not phase.cosine or phase.epochs <= 1:
            return 1.0
        progress = min(epoch_index / (phase.epochs - 1), 1.0)
        return min_lr_factor + (1 - min_lr_factor) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=factor)


def _group_lr(optimizer: torch.optim.Optimizer, part: str) -> float:
    for group in optimizer.param_groups:
        if group["name"].startswith(part):
            return group["lr"]
    return 0.0


def fit(
    model: nn.Module,
    spec: ArchSpec,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
    config: FitConfig,
    run_dir: str,
    run_metadata: dict,
    resume: bool = False,
) -> dict:
    """Run every phase, checkpointing ``best.pt`` (by val AUROC) and ``last.pt``.

    ``last.pt`` is written after every epoch and at each phase boundary, so a
    crashed or interrupted run continues with ``resume=True``. Because every
    epoch is reseeded from ``(seed, epoch)``, a resumed run matches an
    uninterrupted one wherever the kernels themselves are deterministic.

    Returns:
        The run summary, also written to ``summary.json``.
    """
    os.makedirs(run_dir, exist_ok=True)
    model.to(device)
    best_path = os.path.join(run_dir, "best.pt")
    last_path = os.path.join(run_dir, "last.pt")

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device), label_smoothing=config.label_smoothing
    )
    scaler = torch.amp.GradScaler(device.type, enabled=config.amp and device.type == "cuda")
    selector = ModelSelector(config.min_delta)

    next_phase, next_epoch, global_epoch = 0, 1, 0
    resume_state = None
    if resume:
        resume_state = torch.load(last_path, map_location=device)
        model.load_state_dict(resume_state["model_state_dict"])
        extra = resume_state["extra"]
        next_phase, next_epoch = extra["next_phase"], extra["next_epoch"]
        global_epoch = extra["global_epoch"]
        selector.load_state_dict(extra["selector"])
        scaler.load_state_dict(extra["scaler"])
        logger.info("Resuming at phase %d, epoch %d (global %d)", next_phase, next_epoch, global_epoch)

    history = HistoryLogger(
        run_dir, append=resume, tensorboard=config.tensorboard, keep_through_epoch=global_epoch
    )
    start_time = time.time()

    try:
        for phase_index, phase in enumerate(config.phases):
            if phase_index < next_phase:
                continue

            frozen = configure_trainable(model, spec, phase.unfreeze_from)
            optimizer = torch.optim.AdamW(
                build_param_groups(model, spec, phase.head_lr, phase.backbone_lr, config.weight_decay)
            )
            scheduler = make_scheduler(optimizer, phase, config.min_lr_factor)
            first_epoch = 1
            selector.bad_epochs = 0

            if resume_state is not None and phase_index == next_phase and next_epoch > 1:
                optimizer.load_state_dict(resume_state["optimizer_state_dict"])
                scheduler.load_state_dict(resume_state["extra"]["scheduler"])
                selector.bad_epochs = resume_state["extra"]["selector"]["bad_epochs"]
                first_epoch = next_epoch

            total, trainable = count_parameters(model)
            logger.info(
                "Phase '%s': unfreeze_from=%d, %s / %s params trainable, head_lr=%.1e backbone_lr=%.1e",
                phase.name, phase.unfreeze_from, f"{trainable:,}", f"{total:,}",
                phase.head_lr, phase.backbone_lr,
            )

            stopped_early = False
            for epoch_in_phase in range(first_epoch, phase.epochs + 1):
                global_epoch += 1
                seed_epoch(config.seed, global_epoch, train_loader)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                tic = time.time()

                train_stats = train_one_epoch(
                    model, train_loader, criterion, optimizer, device,
                    frozen_modules=frozen,
                    accum_steps=config.accum_steps,
                    grad_clip_norm=config.grad_clip_norm,
                    scaler=scaler,
                    amp=config.amp,
                    max_batches=config.max_batches,
                    show_progress=config.show_progress,
                )
                memory = peak_memory_gb(device)
                # Validation always covers the full split: val rows are ordered by
                # class, so a truncated pass could contain a single class.
                val_stats = validate(
                    model, val_loader, criterion, device, show_progress=config.show_progress
                )

                is_best = selector.update(val_stats["auroc"], val_stats["loss"], global_epoch)
                if is_best:
                    save_checkpoint(
                        best_path, model, epoch=global_epoch,
                        extra={
                            **run_metadata,
                            "phase": phase.name,
                            "val_metrics": {
                                k: v for k, v in val_stats.items() if k not in ("labels", "probs")
                            },
                        },
                    )

                row = {
                    "epoch": global_epoch,
                    "phase": phase.name,
                    "train_loss": train_stats["loss"],
                    "train_auroc": train_stats["auroc"],
                    "val_loss": val_stats["loss"],
                    "val_auroc": val_stats["auroc"],
                    "val_auprc": val_stats["auprc"],
                    "val_sensitivity": val_stats["sensitivity"],
                    "val_specificity": val_stats["specificity"],
                    "val_balanced_accuracy": val_stats["balanced_accuracy"],
                    "lr_head": _group_lr(optimizer, "head"),
                    "lr_backbone": _group_lr(optimizer, "backbone"),
                    "epoch_seconds": time.time() - tic,
                    "memory_gb": memory,
                    "is_best": int(is_best),
                }
                history.log(row)
                logger.info(
                    "Epoch %3d [%s] train_loss %.4f | val_loss %.4f auroc %.4f auprc %.4f "
                    "sens %.3f spec %.3f | %.0fs %.1fGB%s",
                    global_epoch, phase.name, row["train_loss"], row["val_loss"],
                    row["val_auroc"], row["val_auprc"], row["val_sensitivity"],
                    row["val_specificity"], row["epoch_seconds"], memory,
                    "  <- best" if is_best else "",
                )

                scheduler.step()
                stopped_early = (
                    phase.early_stopping and selector.bad_epochs >= config.patience
                )
                phase_done = stopped_early or epoch_in_phase == phase.epochs
                _save_last(
                    last_path, model, optimizer, scheduler, scaler, selector,
                    next_phase=phase_index + 1 if phase_done else phase_index,
                    next_epoch=1 if phase_done else epoch_in_phase + 1,
                    global_epoch=global_epoch,
                )
                if stopped_early:
                    logger.info(
                        "Early stopping: no val AUROC improvement for %d epochs", config.patience
                    )
                    break
    finally:
        history.close()

    summary = {
        **run_metadata,
        "best_epoch": selector.best_epoch,
        "best_val_auroc": selector.best_auroc,
        "best_val_loss": selector.best_loss,
        "epochs_run": global_epoch,
        "wall_clock_seconds_this_session": time.time() - start_time,
        "fit_config": asdict(config),
    }
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def _save_last(path, model, optimizer, scheduler, scaler, selector, next_phase, next_epoch, global_epoch):
    save_checkpoint(
        path, model, optimizer, epoch=global_epoch,
        extra={
            "next_phase": next_phase,
            "next_epoch": next_epoch,
            "global_epoch": global_epoch,
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "selector": selector.state_dict(),
            "class_names": list(CLASS_NAMES),
        },
    )
