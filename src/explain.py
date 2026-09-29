"""Grad-CAM visual explanations using the pytorch-grad-cam library.

Grad-CAM (Gradient-weighted Class Activation Mapping) produces a coarse
localization map highlighting the image regions most responsible for a
prediction. Here it is used to confirm the network focuses on lung
opacities rather than spurious artifacts such as text or borders.

This module wraps the third party ``pytorch_grad_cam`` package (installed
from the ``grad-cam`` distribution). The library internally applies the ReLU
on the weighted activation maps and normalizes the result to the range
[0, 1], which is exactly the Grad-CAM formulation from Selvaraju et al.
(2017). We target the final convolutional block of the ResNet50
(``model.layer4[-1]``).
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from .utils import IMAGENET_MEAN, IMAGENET_STD


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Reverse ImageNet normalization to recover the displayable X-ray.

    The Grad-CAM overlay must be drawn on the original, unnormalized image.
    This undoes the ``Normalize`` transform and returns a float image in the
    range [0, 1], which is the format expected by ``show_cam_on_image``.

    Args:
        tensor: A normalized image tensor of shape ``(3, H, W)``.

    Returns:
        An RGB float32 array of shape ``(H, W, 3)`` in the range [0, 1].
    """
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    image = tensor.detach().cpu() * std + mean
    image = image.clamp(0, 1).permute(1, 2, 0).numpy()
    return image.astype(np.float32)


@torch.no_grad()
def _predict(model: nn.Module, input_tensor: torch.Tensor) -> tuple[int, float]:
    """Return the predicted class index and its softmax confidence."""
    logits = model(input_tensor)
    probabilities = F.softmax(logits, dim=1)
    predicted = int(torch.argmax(logits, dim=1).item())
    return predicted, float(probabilities[0, predicted].item())


def compute_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_layer: nn.Module,
    target_class: int | None = None,
) -> np.ndarray:
    """Compute the Grad-CAM heatmap for a single image.

    The library performs the full Grad-CAM computation: it captures the
    activations and gradients of ``target_layer``, weights the activation
    maps by the globally pooled gradients, applies a ReLU, and normalizes
    the map to [0, 1] at the input resolution.

    Args:
        model: The trained model.
        input_tensor: A preprocessed image tensor of shape ``(1, 3, H, W)``
            on the same device as the model.
        target_layer: The convolutional layer to explain, typically
            ``model.layer4[-1]``.
        target_class: Class index to explain. If None, the model's own
            predicted class is used.

    Returns:
        A float32 heatmap of shape ``(H, W)`` in the range [0, 1].
    """
    if input_tensor.dim() != 4 or input_tensor.size(0) != 1:
        raise ValueError("input_tensor must have shape (1, 3, H, W)")

    targets = (
        [ClassifierOutputTarget(target_class)] if target_class is not None else None
    )

    # The context manager guarantees the forward and backward hooks are
    # removed afterward so they do not leak across the model's lifetime.
    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)

    # cam(...) returns a batch of maps; take the first (and only) one.
    return grayscale_cam[0]


def overlay_gradcam(
    rgb_image: np.ndarray,
    grayscale_cam: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Overlay a thermal Grad-CAM heatmap on the original X-ray image.

    Args:
        rgb_image: The unnormalized base image of shape ``(H, W, 3)`` with
            float values in [0, 1].
        grayscale_cam: The Grad-CAM heatmap of shape ``(H, W)`` in [0, 1].
        alpha: Blend weight of the heatmap over the base image.

    Returns:
        An RGB uint8 overlay of shape ``(H, W, 3)``. A JET colormap is used
        so hot regions (red) mark the most influential pixels.
    """
    # use_rgb=True keeps the output in RGB channel order for matplotlib.
    return show_cam_on_image(
        rgb_image, grayscale_cam, use_rgb=True, image_weight=1.0 - alpha
    )


def save_gradcam_figure(
    input_tensor: torch.Tensor,
    grayscale_cam: np.ndarray,
    output_path: str,
    title: str | None = None,
    show: bool = False,
) -> None:
    """Save (and optionally display) the X-ray next to its Grad-CAM overlay.

    Args:
        input_tensor: The normalized input tensor of shape ``(3, H, W)``.
        grayscale_cam: The Grad-CAM heatmap in [0, 1].
        output_path: Destination image path (for example a PNG).
        title: Optional title rendered above the figure.
        show: If True, display the figure interactively in addition to
            saving it.
    """
    import matplotlib

    # Use a non interactive backend unless the caller asks to display, so
    # headless runs do not require a GUI.
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    base_image = denormalize_image(input_tensor)
    overlay = overlay_gradcam(base_image, grayscale_cam)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(base_image)
    axes[0].set_title("Chest X-ray")
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].set_title("Grad-CAM overlay")
    axes[1].axis("off")

    if title:
        fig.suptitle(title, fontsize=13)

    fig.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def explain_image(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_layer: nn.Module,
    device: torch.device,
    output_path: str,
    class_names: tuple[str, ...] = ("NORMAL", "PNEUMONIA"),
    true_label: int | None = None,
    target_class: int | None = None,
    show: bool = False,
) -> dict[str, Any]:
    """Run the full Grad-CAM explanation for one image and save the figure.

    Args:
        model: The trained model.
        input_tensor: A single image tensor of shape ``(1, 3, H, W)`` or
            ``(3, H, W)``.
        target_layer: The Grad-CAM target layer (``model.layer4[-1]``).
        device: The compute device.
        output_path: Where to write the visualization PNG.
        class_names: Ordered class names for titling.
        true_label: Optional ground truth label, included in the title.
        target_class: Class to explain. Defaults to the predicted class.
        show: Whether to also display the figure interactively.

    Returns:
        A dictionary with the predicted class, explained class, confidence
        and output path.
    """
    if input_tensor.dim() == 3:
        input_tensor = input_tensor.unsqueeze(0)

    model.to(device)
    model.eval()
    input_tensor = input_tensor.to(device)

    predicted, confidence = _predict(model, input_tensor)
    explained_class = target_class if target_class is not None else predicted

    grayscale_cam = compute_gradcam(
        model, input_tensor, target_layer, target_class=explained_class
    )

    # Build an informative title for the saved figure.
    title_parts = [
        f"Pred: {class_names[predicted]} ({confidence:.2f})",
        f"Explaining: {class_names[explained_class]}",
    ]
    if true_label is not None:
        verdict = "correct" if predicted == true_label else "wrong"
        title_parts.insert(0, f"True: {class_names[true_label]}")
        title_parts.append(f"[{verdict}]")
    title = " | ".join(title_parts)

    # The figure helper expects an unbatched (3, H, W) tensor.
    save_gradcam_figure(
        input_tensor[0], grayscale_cam, output_path, title=title, show=show
    )

    return {
        "predicted_class": predicted,
        "predicted_name": class_names[predicted],
        "explained_class": explained_class,
        "confidence": confidence,
        "true_label": true_label,
        "output_path": output_path,
    }
