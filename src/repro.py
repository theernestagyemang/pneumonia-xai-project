"""Reproducibility helpers: global seeding, per epoch reseeding, environment capture.

Bit exact repeatability holds only on the same hardware, driver and library
versions. CPU and CUDA (with deterministic algorithms) repeat exactly; Apple
MPS kernels are not guaranteed deterministic, so MPS runs are repeatable only
up to small numerical differences. Report results as mean and standard
deviation over several seeds rather than relying on a single run.
"""

from __future__ import annotations

import os
import platform
import random
import sys
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch and request deterministic kernels.

    Args:
        seed: Global seed.
        deterministic: If True, disable cuDNN autotuning and ask PyTorch to
            use deterministic algorithms. ``warn_only`` is used because a few
            CUDA backward kernels (for example adaptive average pooling) have
            no deterministic implementation; PyTorch then warns instead of
            raising, and the run is documented as not bit exact.
    """
    # Must be set before the first CUDA call for deterministic cuBLAS.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)


def seed_epoch(seed: int, epoch: int, loader: DataLoader | None = None) -> None:
    """Reseed all generators at the start of an epoch.

    Making every epoch a pure function of ``(seed, epoch, weights)`` means a
    run resumed from ``last.pt`` sees exactly the same shuffling, augmentation
    and dropout masks as an uninterrupted run. The DataLoader must be built
    with ``persistent_workers=False`` so workers are re-seeded from the
    loader generator each epoch.

    Args:
        seed: The run seed.
        epoch: The global (1 based) epoch index.
        loader: Training loader whose shuffling generator is reseeded.
    """
    epoch_seed = seed * 10_000 + epoch
    random.seed(epoch_seed)
    np.random.seed(epoch_seed % 2**32)
    torch.manual_seed(epoch_seed)
    if loader is not None and loader.generator is not None:
        loader.generator.manual_seed(epoch_seed)


def environment_info(device: torch.device) -> dict[str, Any]:
    """Collect library versions and hardware details for the run record."""
    import PIL
    import sklearn
    import torchvision

    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "pillow": PIL.__version__,
        "device": str(device),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }
    if device.type == "cuda":
        info["cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
        info["gpu"] = torch.cuda.get_device_name(device)
    if device.type == "mps":
        info["mps_note"] = "MPS kernels are not guaranteed deterministic."
    return info


def peak_memory_gb(device: torch.device) -> float:
    """Return accelerator memory in use (GB), for batch size tuning.

    CUDA reports the peak allocated since the last reset. MPS exposes only
    the current driver allocation, which is a reasonable proxy when read at
    the end of a training epoch. CPU returns NaN.
    """
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 1024**3
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 1024**3
    return float("nan")
