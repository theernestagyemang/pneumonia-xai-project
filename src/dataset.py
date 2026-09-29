"""Data loading, augmentation and class balance handling.

The Paul Mooney chest X-ray dataset ships with a directory layout of::

    <root>/train/{NORMAL,PNEUMONIA}
    <root>/val/{NORMAL,PNEUMONIA}
    <root>/test/{NORMAL,PNEUMONIA}

The provided ``val`` split contains only 16 images, which is far too small
for reliable early stopping. This module therefore carves a proper
stratified validation set out of the training data by default, while still
exposing the option to use the original split.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder

from .utils import IMAGENET_MEAN, IMAGENET_STD, seed_worker

# Class index convention enforced by ImageFolder (alphabetical):
#   0 -> NORMAL, 1 -> PNEUMONIA
# Pneumonia is therefore the positive class for clinical metrics.
CLASS_NAMES: tuple[str, str] = ("NORMAL", "PNEUMONIA")
POSITIVE_CLASS_INDEX: int = 1


@dataclass
class DataBundle:
    """Everything downstream stages need from the data layer."""

    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    class_names: tuple[str, ...]
    class_weights: torch.Tensor
    train_class_counts: dict[str, int]


def build_train_transforms(image_size: int = 224) -> Callable:
    """Build the augmentation pipeline used during training.

    Aggressive augmentation is applied to the training split only. It
    discourages the network from latching onto dataset specific shortcuts
    (for example scanner text or framing) and mitigates the domain mismatch
    that can arise from the heavy class imbalance. Validation and test data
    are left untouched so evaluation stays faithful to the real images.

    Args:
        image_size: The square resolution fed to the network.

    Returns:
        A composed torchvision transform.
    """
    return transforms.Compose(
        [
            # Every image is resized to a fixed 224x224 square so batches are
            # uniform and match the ResNet50 input contract.
            transforms.Resize((image_size, image_size)),
            # Horizontal flip and rotation up to 15 degrees are the core
            # geometric augmentations requested for this project. They make
            # the classifier invariant to mirroring and patient positioning.
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            # Mild photometric jitter adds robustness to exposure and
            # contrast differences between X-ray machines.
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            # Force three channels so grayscale X-rays match the ResNet
            # input contract regardless of how the file was encoded.
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_eval_transforms(image_size: int = 224) -> Callable:
    """Build the deterministic pipeline used for validation and testing.

    No randomness is applied so that evaluation and Grad-CAM are stable.

    Args:
        image_size: The square resolution fed to the network.

    Returns:
        A composed torchvision transform.
    """
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def compute_class_weights(targets: list[int], num_classes: int = 2) -> torch.Tensor:
    """Compute inverse frequency weights to counter class imbalance.

    Weight for class ``c`` is ``N / (num_classes * count_c)`` where ``N`` is
    the total sample count. The rarer NORMAL class therefore receives a
    larger weight so the loss does not collapse to always predicting
    pneumonia.

    Args:
        targets: The list of integer class labels in the training set.
        num_classes: The number of classes.

    Returns:
        A float tensor of shape ``(num_classes,)`` with the class weights.
    """
    counts = Counter(targets)
    total = len(targets)
    weights = torch.ones(num_classes, dtype=torch.float32)
    for cls in range(num_classes):
        class_count = counts.get(cls, 0)
        if class_count > 0:
            weights[cls] = total / (num_classes * class_count)
    return weights


def _stratified_split_indices(
    targets: list[int],
    val_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Split indices into train and validation, preserving class ratios.

    Args:
        targets: Integer label for every sample, indexed by position.
        val_fraction: Fraction of each class to place in validation.
        seed: Seed for the shuffle so splits are reproducible.

    Returns:
        A tuple of (train indices, validation indices).
    """
    generator = torch.Generator().manual_seed(seed)
    by_class: dict[int, list[int]] = {}
    for index, label in enumerate(targets):
        by_class.setdefault(label, []).append(index)

    train_indices: list[int] = []
    val_indices: list[int] = []
    for label, indices in by_class.items():
        permutation = torch.randperm(len(indices), generator=generator).tolist()
        shuffled = [indices[p] for p in permutation]
        n_val = int(round(len(shuffled) * val_fraction))
        val_indices.extend(shuffled[:n_val])
        train_indices.extend(shuffled[n_val:])

    return sorted(train_indices), sorted(val_indices)


def build_dataloaders(
    data_root: str,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
    val_fraction: float = 0.15,
    use_official_val: bool = False,
    seed: int = 42,
    pin_memory: bool = True,
) -> DataBundle:
    """Create train, validation and test dataloaders.

    By default a stratified validation set is split out of the training
    directory because the official validation split is too small. The
    validation subset uses deterministic evaluation transforms while the
    training subset uses augmentation, even though both come from the same
    underlying folder.

    Args:
        data_root: Path containing ``train``, ``val`` and ``test`` folders.
        image_size: Square input resolution.
        batch_size: Mini batch size for all loaders.
        num_workers: Number of DataLoader worker processes.
        val_fraction: Fraction of training data reserved for validation
            when ``use_official_val`` is False.
        use_official_val: If True, use the dataset's own ``val`` folder
            instead of splitting from train.
        seed: Seed controlling the split and worker initialization.
        pin_memory: Whether to pin host memory for faster GPU transfer.

    Returns:
        A populated :class:`DataBundle`.
    """
    train_tf = build_train_transforms(image_size)
    eval_tf = build_eval_transforms(image_size)

    # The test set always uses the official split and eval transforms.
    test_dataset = ImageFolder(root=f"{data_root}/test", transform=eval_tf)

    # A single generator drives shuffling so runs are reproducible.
    generator = torch.Generator().manual_seed(seed)

    if use_official_val:
        train_dataset = ImageFolder(root=f"{data_root}/train", transform=train_tf)
        val_dataset = ImageFolder(root=f"{data_root}/val", transform=eval_tf)
        train_targets = [label for _, label in train_dataset.samples]
    else:
        # Build two views of the same training folder: one augmented for
        # training and one deterministic for validation. We then index each
        # view with disjoint stratified subsets so no image leaks between
        # the splits.
        train_view = ImageFolder(root=f"{data_root}/train", transform=train_tf)
        val_view = ImageFolder(root=f"{data_root}/train", transform=eval_tf)
        all_targets = [label for _, label in train_view.samples]

        train_idx, val_idx = _stratified_split_indices(
            all_targets, val_fraction=val_fraction, seed=seed
        )
        train_dataset = Subset(train_view, train_idx)
        val_dataset = Subset(val_view, val_idx)
        train_targets = [all_targets[i] for i in train_idx]

    class_weights = compute_class_weights(train_targets, num_classes=len(CLASS_NAMES))
    counts = Counter(train_targets)
    train_class_counts = {
        CLASS_NAMES[cls]: counts.get(cls, 0) for cls in range(len(CLASS_NAMES))
    }

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        worker_init_fn=seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
    )

    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        class_names=CLASS_NAMES,
        class_weights=class_weights,
        train_class_counts=train_class_counts,
    )
