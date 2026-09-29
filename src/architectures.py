"""ImageNet pretrained backbones with a shared freeze / fine-tune interface.

Both architectures are described by five backbone stages in forward order
plus a head, so ``unfreeze_from`` means the same depth for each:

    index   ResNet50        DenseNet121
    0       conv1, bn1      conv0, norm0
    1       layer1          denseblock1, transition1
    2       layer2          denseblock2, transition2
    3       layer3          denseblock3, transition3
    4       layer4          denseblock4, norm5
    5       (head only)     (head only)

Stages with index below ``unfreeze_from`` are frozen, and their BatchNorm
layers are kept in eval mode so their running statistics stay at the
ImageNet values.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torchvision import models


@dataclass(frozen=True)
class ArchSpec:
    """Stage layout of a backbone."""

    name: str
    stages: tuple[tuple[str, ...], ...]
    head: str
    feature_dim: int
    gradcam_layer: str


ARCHITECTURES: dict[str, ArchSpec] = {
    "resnet50": ArchSpec(
        name="resnet50",
        stages=(("conv1", "bn1"), ("layer1",), ("layer2",), ("layer3",), ("layer4",)),
        head="fc",
        feature_dim=2048,
        # Last bottleneck block: 7x7 map for a 224 px input.
        gradcam_layer="layer4.2",
    ),
    "densenet121": ArchSpec(
        name="densenet121",
        stages=(
            ("features.conv0", "features.norm0"),
            ("features.denseblock1", "features.transition1"),
            ("features.denseblock2", "features.transition2"),
            ("features.denseblock3", "features.transition3"),
            ("features.denseblock4", "features.norm5"),
        ),
        head="classifier",
        feature_dim=1024,
        # Rectified output of the last dense block, 7x7 at 224 px: the same
        # kind of tensor as ResNet50's layer4 output (see DenseNetClassifier).
        gradcam_layer="relu",
    ),
}


class DenseNetClassifier(nn.Module):
    """torchvision DenseNet121 with its final ReLU exposed as a module.

    torchvision's ``DenseNet.forward`` applies ``F.relu(features, inplace=True)``
    after ``features.norm5``. That ReLU is a function call, so it cannot be
    hooked, and being in place it overwrites the tensor a hook on ``norm5``
    captured. Grad-CAM on ``norm5`` would therefore use pre-ReLU maps, unlike
    ResNet50 whose layer4 output is already rectified. Here the ReLU is a
    separate, non-in-place module, giving both architectures the same kind
    of target tensor. The computation is unchanged and parameter names
    (``features.*``, ``classifier.*``) match torchvision's, so checkpoints
    load either way.
    """

    def __init__(self, backbone: models.DenseNet, head: nn.Module) -> None:
        super().__init__()
        self.features = backbone.features
        self.relu = nn.ReLU(inplace=False)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.flatten(self.pool(self.relu(self.features(x))), 1))


HEAD_ONLY = 5


def build_model(
    arch: str,
    pretrained: bool = True,
    resnet_weights: str = "IMAGENET1K_V1",
    dropout: float = 0.2,
    num_classes: int = 2,
) -> nn.Module:
    """Load a pretrained backbone and replace its classifier with a linear head.

    A single dropout plus linear layer is used for both architectures so the
    comparison differs only in the backbone. ``IMAGENET1K_V1`` is the default
    for ResNet50 because it was trained with the same classic torchvision
    recipe as DenseNet121's only weights; ``IMAGENET1K_V2`` uses a newer,
    stronger recipe and would confound an architecture comparison.

    Args:
        arch: ``resnet50`` or ``densenet121``.
        pretrained: Load ImageNet weights.
        resnet_weights: ``IMAGENET1K_V1`` or ``IMAGENET1K_V2`` (ResNet50 only).
        dropout: Dropout probability before the final linear layer.
        num_classes: Two logits, matching the softmax based Grad-CAM code.
    """
    spec = ARCHITECTURES[arch]
    if arch == "resnet50":
        weights = models.ResNet50_Weights[resnet_weights] if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(spec.feature_dim, num_classes))
    elif arch == "densenet121":
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        head = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(spec.feature_dim, num_classes))
        model = DenseNetClassifier(models.densenet121(weights=weights), head)
    else:
        raise ValueError(f"Unknown architecture '{arch}'")
    _check_stage_coverage(model, spec)
    return model


def _check_stage_coverage(model: nn.Module, spec: ArchSpec) -> None:
    """Assert every parameter belongs to exactly one stage or the head."""
    prefixes = [name for stage in spec.stages for name in stage] + [spec.head]
    for name, _ in model.named_parameters():
        owners = [p for p in prefixes if name == p or name.startswith(p + ".")]
        if len(owners) != 1:
            raise RuntimeError(f"Parameter {name} maps to stages {owners}")


def configure_trainable(model: nn.Module, spec: ArchSpec, unfreeze_from: int) -> list[nn.Module]:
    """Freeze stages below ``unfreeze_from`` and unfreeze the rest.

    Args:
        model: Model from :func:`build_model`.
        spec: Its :class:`ArchSpec`.
        unfreeze_from: 0 (train everything) to 5 (head only).

    Returns:
        The frozen modules, which :func:`set_train_mode` keeps in eval mode.
    """
    if not 0 <= unfreeze_from <= HEAD_ONLY:
        raise ValueError("unfreeze_from must be between 0 and 5")

    frozen: list[nn.Module] = []
    for index, stage in enumerate(spec.stages):
        trainable = index >= unfreeze_from
        for name in stage:
            module = model.get_submodule(name)
            module.requires_grad_(trainable)
            if not trainable:
                frozen.append(module)
    model.get_submodule(spec.head).requires_grad_(True)
    return frozen


def set_train_mode(model: nn.Module, frozen_modules: list[nn.Module]) -> None:
    """Put the model in train mode but keep frozen stages in eval mode."""
    model.train()
    for module in frozen_modules:
        module.eval()


def build_param_groups(
    model: nn.Module,
    spec: ArchSpec,
    head_lr: float,
    backbone_lr: float,
    weight_decay: float,
) -> list[dict]:
    """Split trainable parameters into head / backbone and decay / no decay groups.

    Biases and normalisation parameters (all 1-D tensors) get no weight decay.
    Each group carries a ``name`` so the logged learning rates are traceable.
    """
    groups: dict[str, dict] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        part = "head" if name.startswith(spec.head + ".") else "backbone"
        decay = "decay" if param.ndim > 1 else "no_decay"
        key = f"{part}_{decay}"
        if key not in groups:
            groups[key] = {
                "name": key,
                "params": [],
                "lr": head_lr if part == "head" else backbone_lr,
                "weight_decay": weight_decay if decay == "decay" else 0.0,
            }
        groups[key]["params"].append(param)
    return list(groups.values())


def gradcam_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Return the layer Grad-CAM should hook for this architecture."""
    return model.get_submodule(ARCHITECTURES[arch].gradcam_layer)
