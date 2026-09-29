"""Load trained checkpoints and run batched predictions over manifest records."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from .architectures import build_model
from .data import ManifestDataset, build_transforms
from .engine import validate


def load_trained_model(checkpoint_path: str, device: torch.device) -> tuple[nn.Module, dict]:
    """Rebuild the architecture recorded in ``best.pt`` and load its weights.

    Returns:
        The model in eval mode on ``device`` and the checkpoint metadata
        (arch, seed, training args, manifest hash, validation metrics).
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    metadata = checkpoint["extra"]
    model = build_model(
        metadata["arch"], pretrained=False, dropout=metadata["args"]["dropout"]
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), metadata


def predict_records(
    model: nn.Module,
    records: list[dict],
    cache_dir: str,
    device: torch.device,
    image_size: int = 224,
    batch_size: int = 32,
) -> np.ndarray:
    """Return P(positive class) for each record, in record order."""
    loader = DataLoader(
        ManifestDataset(records, cache_dir, build_transforms(False, image_size)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    result = validate(model, loader, nn.CrossEntropyLoss(), device, show_progress=False)
    return result["probs"]


def load_model_inputs(records: list[dict], cache_dir: str, image_size: int = 224) -> torch.Tensor:
    """Preprocess records exactly as in evaluation into a (B, 3, H, W) batch."""
    dataset = ManifestDataset(records, cache_dir, build_transforms(False, image_size))
    return torch.stack([dataset[i][0] for i in range(len(records))])


def load_display_image(record: dict, max_side: int = 768) -> np.ndarray:
    """Load the original radiograph as grayscale in [0, 1], true aspect ratio.

    The model saw a square resize of the whole image (no crop), so a map on
    the model grid maps to this image by scaling each axis independently.
    """
    with Image.open(record["path"]) as image:
        image.draft("L", (max_side, max_side))
        image = image.convert("L")
        scale = max_side / max(image.size)
        if scale < 1:
            new_size = (round(image.width * scale), round(image.height * scale))
            image = image.resize(new_size, Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.float32) / 255.0

