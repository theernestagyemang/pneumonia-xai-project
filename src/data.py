"""Manifest backed datasets, transforms and loaders.

Images are decoded once into a square grayscale PNG cache (keyed by MD5), so
each epoch reads small files instead of full resolution JPEGs. The cache is
a plain resize without cropping: every pixel of the original radiograph maps
to the network input by a simple scale, which keeps Grad-CAM maps directly
comparable with the original image and with bounding boxes later on. The
cost is a mild aspect ratio distortion, applied identically to every split.
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from .dataset import CLASS_NAMES, compute_class_weights
from .utils import IMAGENET_MEAN, IMAGENET_STD, seed_worker


def cache_path(cache_dir: str, md5: str) -> str:
    """Return the cached PNG path for an image hash."""
    return os.path.join(cache_dir, f"{md5}.png")


def prepare_cache(records: list[dict], cache_dir: str, size: int = 256) -> None:
    """Create the resized grayscale cache for the given records (idempotent).

    Runs in the main process before any DataLoader starts, so workers only
    ever read finished files.
    """
    os.makedirs(cache_dir, exist_ok=True)
    missing = [r for r in records if not os.path.exists(cache_path(cache_dir, r["md5"]))]
    for record in tqdm(missing, desc=f"Caching {size}px images", disable=not missing):
        with Image.open(record["path"]) as image:
            # draft() lets the JPEG decoder downscale in the DCT domain, which
            # is much faster than decoding at full resolution.
            image.draft("L", (size, size))
            image = image.convert("L").resize((size, size), Image.Resampling.LANCZOS)
            tmp = cache_path(cache_dir, record["md5"]) + ".tmp"
            image.save(tmp, format="PNG")
            os.replace(tmp, cache_path(cache_dir, record["md5"]))


class ManifestDataset(Dataset):
    """Dataset over manifest records, reading from the PNG cache."""

    def __init__(self, records: list[dict], cache_dir: str, transform) -> None:
        self.records = records
        self.cache_dir = cache_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        record = self.records[index]
        with Image.open(cache_path(self.cache_dir, record["md5"])) as image:
            image = image.convert("L")
        return self.transform(image), record["label"]


def build_transforms(train: bool, image_size: int = 224, hflip: bool = False, augment: bool = True):
    """Build the training or evaluation transform.

    Horizontal flipping is off by default: it mirrors cardiac position and
    laterality markers, producing anatomically implausible radiographs, and
    the benefit for chest X-ray classification is contested. Enable it with
    ``hflip=True`` if you run it as an ablation.

    ``augment=False`` on the training split drops the random crop, affine
    jitter and colour jitter, leaving only the deterministic resize used for
    evaluation, while the image still goes through the training DataLoader
    (shuffled, class-weighted loss). This isolates the effect of augmentation
    from every other difference between train and eval loading, for the
    with/without-augmentation ablation.
    """
    if not train or not augment:
        steps = [transforms.Resize((image_size, image_size))]
    else:
        steps = [
            # Mild crops only: aggressive crops can remove the lung bases or
            # apices where consolidation appears.
            transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomAffine(degrees=10, translate=(0.04, 0.04)),
        ]
        if hflip:
            steps.append(transforms.RandomHorizontalFlip(p=0.5))
        steps.append(transforms.ColorJitter(brightness=0.15, contrast=0.15))

    steps += [
        # Replicate the single channel so ImageNet pretrained stems apply.
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
    return transforms.Compose(steps)


@dataclass
class TrainValLoaders:
    """Loaders and class statistics needed for training (never the test set)."""

    train_loader: DataLoader
    val_loader: DataLoader
    class_weights: torch.Tensor
    train_class_counts: dict[str, int]
    val_class_counts: dict[str, int]


def _class_counts(records: list[dict]) -> dict[str, int]:
    counts = Counter(r["label"] for r in records)
    return {name: counts.get(i, 0) for i, name in enumerate(CLASS_NAMES)}


def build_train_val_loaders(
    records: list[dict],
    cache_dir: str,
    batch_size: int,
    num_workers: int,
    seed: int,
    device: torch.device,
    image_size: int = 224,
    hflip: bool = False,
    augment: bool = True,
) -> TrainValLoaders:
    """Build the training and validation loaders from the manifest.

    ``persistent_workers`` stays False so that :func:`src.repro.seed_epoch`
    can re-seed worker augmentation streams at every epoch.
    """
    train_records = [r for r in records if r["split"] == "train"]
    val_records = [r for r in records if r["split"] == "val"]
    common = dict(
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        persistent_workers=False,
    )

    train_loader = DataLoader(
        ManifestDataset(train_records, cache_dir, build_transforms(True, image_size, hflip, augment)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        generator=torch.Generator().manual_seed(seed),
        **common,
    )
    val_loader = DataLoader(
        ManifestDataset(val_records, cache_dir, build_transforms(False, image_size)),
        batch_size=batch_size,
        shuffle=False,
        **common,
    )
    return TrainValLoaders(
        train_loader=train_loader,
        val_loader=val_loader,
        class_weights=compute_class_weights([r["label"] for r in train_records]),
        train_class_counts=_class_counts(train_records),
        val_class_counts=_class_counts(val_records),
    )
