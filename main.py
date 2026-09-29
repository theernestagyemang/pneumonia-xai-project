"""Entry point for the pneumonia detection and explainability pipeline.

This script runs the full pipeline end to end in a single linear flow:

    1. Set the random seed for strict reproducibility.
    2. Load the train, validation and test DataLoaders.
    3. Build the transfer learning ResNet50.
    4. Train it with weighted loss and early stopping.
    5. Evaluate the best checkpoint on the held out test set.
    6. Run the Grad-CAM explainer on a single test image.

Example::

    python main.py --epochs 20
    python main.py --skip-train          # reuse an existing checkpoint
"""

from __future__ import annotations

import argparse
import json
import os

import torch
from torch import nn

from src.dataset import build_dataloaders
from src.evaluate import evaluate_model, save_metrics
from src.explain import explain_image
from src.model import build_model, get_gradcam_target_layer
from src.train import TrainConfig, train_model
from src.utils import (
    count_parameters,
    get_device,
    get_logger,
    load_checkpoint,
    set_seed,
)

logger = get_logger()


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for the pipeline."""
    parser = argparse.ArgumentParser(
        description="Pneumonia detection from chest X-rays with Grad-CAM.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Reproducibility and hardware.
    parser.add_argument("--seed", type=int, default=42, help="Global random seed.")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Force a device (cuda, mps, cpu). Auto detected if omitted.",
    )

    # Data.
    parser.add_argument(
        "--data-root",
        type=str,
        default="chest_xray",
        help="Directory containing train, val and test subfolders.",
    )
    parser.add_argument("--image-size", type=int, default=224, help="Input size.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument(
        "--num-workers", type=int, default=4, help="DataLoader workers."
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.15,
        help="Fraction of train held out for validation when splitting.",
    )
    parser.add_argument(
        "--use-official-val",
        action="store_true",
        help="Use the dataset's tiny official val split instead of splitting.",
    )

    # Model.
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Train the ResNet50 backbone from scratch (not recommended).",
    )
    parser.add_argument(
        "--dropout", type=float, default=0.5, help="Classifier head dropout."
    )

    # Training.
    parser.add_argument("--epochs", type=int, default=25, help="Max epochs.")
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Adam learning rate for the trainable (layer4 + head) params.",
    )
    parser.add_argument(
        "--weight-decay", type=float, default=0.0, help="Optimizer weight decay."
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Early stopping patience in epochs (on validation loss).",
    )
    parser.add_argument(
        "--grad-clip-norm",
        type=float,
        default=None,
        help="Optional max gradient norm for clipping. Disabled if omitted.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip training and load an existing checkpoint instead.",
    )

    # Outputs.
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/checkpoints/best_model.pt",
        help="Checkpoint path to save to or load from.",
    )
    parser.add_argument(
        "--metrics-path",
        type=str,
        default="outputs/metrics/test_metrics.json",
        help="Where to write test set metrics JSON.",
    )
    parser.add_argument(
        "--history-path",
        type=str,
        default="outputs/metrics/history.json",
        help="Where to write the training history JSON.",
    )
    parser.add_argument(
        "--gradcam-path",
        type=str,
        default="outputs/gradcam/test_sample.png",
        help="Where to write the single image Grad-CAM visualization.",
    )

    return parser.parse_args()


def main() -> None:
    """Run the full train, evaluate and explain pipeline."""
    args = parse_args()

    # Step 1: strict reproducibility across Python, NumPy and PyTorch.
    set_seed(args.seed)
    device = get_device(args.device)
    logger.info("Using device: %s", device)

    # Step 2: data. Pinned memory only helps for CUDA transfers.
    data = build_dataloaders(
        data_root=args.data_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_fraction=args.val_fraction,
        use_official_val=args.use_official_val,
        seed=args.seed,
        pin_memory=device.type == "cuda",
    )
    logger.info("Train class counts: %s", data.train_class_counts)
    logger.info(
        "Class weights: %s",
        {
            name: round(float(w), 4)
            for name, w in zip(data.class_names, data.class_weights)
        },
    )

    # Step 3: model.
    model = build_model(
        num_classes=len(data.class_names),
        pretrained=not args.no_pretrained,
        trainable_from="layer4",
        dropout=args.dropout,
    )
    model.to(device)
    total, trainable = count_parameters(model)
    logger.info(
        "Model built: %s total params, %s trainable", f"{total:,}", f"{trainable:,}"
    )

    # Step 4: train (unless reusing an existing checkpoint).
    if not args.skip_train:
        config = TrainConfig(
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            early_stopping_patience=args.patience,
            checkpoint_path=args.checkpoint,
            grad_clip_norm=args.grad_clip_norm,
        )
        history = train_model(
            model=model,
            train_loader=data.train_loader,
            val_loader=data.val_loader,
            class_weights=data.class_weights,
            device=device,
            config=config,
            class_names=data.class_names,
        )
        os.makedirs(os.path.dirname(os.path.abspath(args.history_path)), exist_ok=True)
        with open(args.history_path, "w", encoding="utf-8") as handle:
            json.dump(history.to_dict(), handle, indent=2)
        logger.info("Training history written to %s", args.history_path)

    # Reload the best checkpoint so evaluation and explanation use the early
    # stopped best weights rather than the final epoch.
    if os.path.exists(args.checkpoint):
        load_checkpoint(args.checkpoint, model, map_location=device)
        logger.info("Loaded best checkpoint from %s", args.checkpoint)
    elif args.skip_train:
        raise FileNotFoundError(
            f"--skip-train was set but no checkpoint exists at {args.checkpoint}."
        )

    # Step 5: evaluate on the held out test set.
    criterion = nn.CrossEntropyLoss(weight=data.class_weights.to(device))
    result = evaluate_model(
        model, data.test_loader, device, criterion, data.class_names, verbose=True
    )
    save_metrics(result, args.metrics_path)
    logger.info("Test metrics written to %s", args.metrics_path)

    # Step 6: Grad-CAM on a single test image to verify the model attends to
    # clinically relevant lung regions.
    images, labels = next(iter(data.test_loader))
    single_image = images[0:1]
    info = explain_image(
        model=model,
        input_tensor=single_image,
        target_layer=get_gradcam_target_layer(model),
        device=device,
        output_path=args.gradcam_path,
        class_names=data.class_names,
        true_label=int(labels[0].item()),
    )
    logger.info(
        "Grad-CAM written to %s | true=%s predicted=%s confidence=%.3f",
        info["output_path"],
        data.class_names[info["true_label"]],
        info["predicted_name"],
        info["confidence"],
    )

    logger.info("Pipeline finished.")


if __name__ == "__main__":
    main()
