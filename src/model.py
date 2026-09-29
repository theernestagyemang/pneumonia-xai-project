"""ResNet50 transfer learning architecture with a custom classifier head.

The backbone is initialized from ImageNet pretrained weights. The early
convolutional stages are frozen because their generic edge and texture
filters transfer well to radiographs. The final residual block (``layer4``)
is left trainable so it can adapt to medical specific textures such as
ground-glass opacities and consolidation. The original 1000 way classifier
is replaced by a small regularized head sized for the binary task.
"""

from __future__ import annotations

from torch import nn
from torchvision import models
from torchvision.models import ResNet50_Weights

# Names of the ResNet50 stages in forward order. Everything before
# ``layer4`` is treated as the frozen feature extractor.
_BACKBONE_STAGES: tuple[str, ...] = (
    "conv1",
    "bn1",
    "layer1",
    "layer2",
    "layer3",
    "layer4",
)


def build_model(
    num_classes: int = 2,
    pretrained: bool = True,
    trainable_from: str = "layer4",
    dropout: float = 0.5,
) -> nn.Module:
    """Construct a ResNet50 tailored for pneumonia classification.

    Transfer learning strategy:
      * Load ImageNet pretrained weights.
      * Freeze every early stage so its general purpose filters are kept.
      * Unfreeze ``layer4`` (the deepest residual block) so it can fine
        tune to radiographic textures specific to pneumonia.
      * Replace ``model.fc`` with a custom binary classification head that
        always trains.

    Args:
        num_classes: Number of output classes (2 for NORMAL vs PNEUMONIA).
        pretrained: If True, load ImageNet pretrained backbone weights.
        trainable_from: Name of the first backbone stage to keep trainable.
            Defaults to ``layer4``. All stages before it are frozen.
        dropout: Dropout probability in the classifier head.

    Returns:
        The assembled ``nn.Module``.
    """
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.resnet50(weights=weights)

    # Step 1: freeze the entire backbone, then selectively unfreeze the
    # deeper stages. Doing it in this order keeps the logic simple and
    # guarantees a known starting point.
    for param in model.parameters():
        param.requires_grad = False
    _set_trainable_stages(model, trainable_from)

    # Step 2: replace the final fully connected layer with a custom head.
    # The head is created after the freeze loop, so its parameters keep the
    # default ``requires_grad=True`` and will always train.
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Linear(256, num_classes),
    )

    return model


def _set_trainable_stages(model: nn.Module, trainable_from: str) -> None:
    """Unfreeze the given backbone stage and every stage after it.

    Args:
        model: A torchvision ResNet model.
        trainable_from: Name of the first stage (in forward order) to make
            trainable. Must be one of the ResNet50 stage names.
    """
    if trainable_from not in _BACKBONE_STAGES:
        raise ValueError(
            f"trainable_from must be one of {_BACKBONE_STAGES}, "
            f"got '{trainable_from}'"
        )

    start = _BACKBONE_STAGES.index(trainable_from)
    trainable_names = set(_BACKBONE_STAGES[start:])
    for name, param in model.named_parameters():
        stage = name.split(".")[0]
        if stage in trainable_names:
            param.requires_grad = True


def get_gradcam_target_layer(model: nn.Module) -> nn.Module:
    """Return the convolutional layer Grad-CAM should attach hooks to.

    The last bottleneck block of ``layer4`` produces the final spatial
    feature map (7x7 for a 224 input). Its activations carry the richest
    high level semantics while still retaining spatial structure, which is
    exactly what Grad-CAM needs to localize pneumonia opacities. This block
    is trainable, so the explanations reflect the fine tuned medical
    features rather than frozen ImageNet ones.

    Args:
        model: A model produced by :func:`build_model`.

    Returns:
        The target ``nn.Module`` for Grad-CAM.
    """
    return model.layer4[-1]


def describe_trainable_parameters(model: nn.Module) -> dict[str, int]:
    """Summarize which top level stages are trainable.

    Useful for logging and for verifying the freeze policy. Counts the
    trainable parameters grouped by the top level module name.

    Args:
        model: A model produced by :func:`build_model`.

    Returns:
        A mapping from top level module name to its trainable parameter
        count. Only modules with at least one trainable parameter appear.
    """
    summary: dict[str, int] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        stage = name.split(".")[0]
        summary[stage] = summary.get(stage, 0) + param.numel()
    return summary
