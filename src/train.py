"""Training loop with weighted loss, early stopping and checkpointing.

The trainer fine tunes the ResNet50 produced by :func:`src.model.build_model`
(``layer4`` plus the custom head are trainable, the rest is frozen). It uses
an Adam optimizer at a low learning rate suitable for transfer learning, a
class weighted cross entropy loss to counter the imbalance, and early
stopping on the validation loss so it keeps the best generalizing weights.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .evaluate import evaluate_model
from .utils import (
    AverageMeter,
    EarlyStopping,
    TrainingHistory,
    get_logger,
    save_checkpoint,
)

logger = get_logger()


@dataclass
class TrainConfig:
    """Hyperparameters and runtime options for a training run."""

    epochs: int = 25
    # Low learning rate is deliberate: we are fine tuning pretrained weights,
    # not training from scratch.
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    early_stopping_patience: int = 5
    checkpoint_path: str = "outputs/checkpoints/best_model.pt"
    # Optional gradient norm clipping for stability; None disables it.
    grad_clip_norm: float | None = None


def _run_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip_norm: float | None,
    epoch: int,
    total_epochs: int,
) -> tuple[float, float]:
    """Train the model for a single epoch.

    Args:
        model: The model to optimize.
        loader: The training DataLoader.
        criterion: The class weighted loss function.
        optimizer: The optimizer.
        device: The compute device.
        grad_clip_norm: Optional max gradient norm for clipping.
        epoch: The current epoch index (1 based) for logging.
        total_epochs: Total epochs for the progress description.

    Returns:
        A tuple of (mean training loss, training accuracy) for the epoch.
    """
    model.train()
    loss_meter = AverageMeter()
    correct = 0
    total = 0

    progress = tqdm(
        loader,
        desc=f"Epoch {epoch:>2d}/{total_epochs} [train]",
        leave=False,
    )
    for images, labels in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()

        if grad_clip_norm is not None:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()

        loss_meter.update(loss.item(), n=images.size(0))
        predictions = torch.argmax(logits.detach(), dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
        progress.set_postfix(loss=f"{loss_meter.average:.4f}")

    accuracy = correct / max(total, 1)
    return loss_meter.average, accuracy


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
    config: TrainConfig,
    class_names: tuple[str, ...] = ("NORMAL", "PNEUMONIA"),
) -> TrainingHistory:
    """Train the model with weighted loss and early stopping on val loss.

    Args:
        model: The model to train (moved to ``device`` internally).
        train_loader: Training data loader.
        val_loader: Validation data loader.
        class_weights: Per class weights for the loss, addressing imbalance.
        device: The compute device.
        config: Training hyperparameters and options.
        class_names: Ordered class names for metric reporting.

    Returns:
        The recorded :class:`TrainingHistory`.
    """
    model.to(device)

    # Weighted cross entropy penalizes mistakes on the rarer NORMAL class
    # more heavily, preventing the model from defaulting to the majority
    # PNEUMONIA prediction.
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    # Adam is applied only to parameters that require gradients, namely
    # layer4 and the custom head. Frozen early stages are skipped entirely.
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(
        trainable_params,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    # Early stopping monitors validation loss; lower is better.
    stopper = EarlyStopping(
        patience=config.early_stopping_patience, mode="min"
    )
    history = TrainingHistory()
    best_val_loss = float("inf")

    logger.info(
        "Starting training for up to %d epochs (lr=%.1e, patience=%d)",
        config.epochs,
        config.learning_rate,
        config.early_stopping_patience,
    )

    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc = _run_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            config.grad_clip_norm,
            epoch,
            config.epochs,
        )

        # Validation pass reuses the shared evaluation routine so train and
        # test metrics are always computed identically.
        val_result = evaluate_model(
            model, val_loader, device, criterion, class_names
        )

        history.update(
            train_loss=train_loss,
            val_loss=val_result.loss,
            train_acc=train_acc,
            val_acc=val_result.accuracy,
            val_auc=val_result.auc,
            learning_rate=optimizer.param_groups[0]["lr"],
        )

        logger.info(
            "Epoch %2d/%d | train_loss %.4f acc %.4f | "
            "val_loss %.4f acc %.4f auc %.4f",
            epoch,
            config.epochs,
            train_loss,
            train_acc,
            val_result.loss,
            val_result.accuracy,
            val_result.auc,
        )

        # Save the checkpoint whenever validation loss improves.
        improved = stopper.step(val_result.loss)
        if improved:
            best_val_loss = val_result.loss
            save_checkpoint(
                config.checkpoint_path,
                model,
                optimizer,
                epoch=epoch,
                extra={
                    "best_val_loss": best_val_loss,
                    "class_names": list(class_names),
                },
            )
            logger.info(
                "  New best val_loss = %.4f, checkpoint saved to %s",
                best_val_loss,
                config.checkpoint_path,
            )

        if stopper.should_stop:
            logger.info(
                "Early stopping at epoch %d (no val_loss improvement in "
                "%d epochs)",
                epoch,
                config.early_stopping_patience,
            )
            break

    logger.info("Training complete. Best val_loss = %.4f", best_val_loss)
    return history
