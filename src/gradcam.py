"""Grad-CAM implemented directly with PyTorch hooks.

Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks
via Gradient-based Localization", ICCV 2017 / IJCV 128:336-359 (2020).

Notation used in every comment below
------------------------------------
    x        preprocessed input image, shape (B, 3, 224, 224)
    z        the network's two pre-softmax outputs (logits): z_normal, z_pneumonia
    A        activations of the target layer, shape (B, K, u, v)
             ResNet50 layer4[-1]: K = 2048 feature maps on a u = v = 7 grid
    A^k_ij   value of feature map k at grid cell (i, j)
    y^c      the scalar score being explained for class c
    Z        u * v, the number of grid cells (49)

Grad-CAM in three equations
---------------------------
    (1) alpha^c_k = (1/Z) * sum_ij  dy^c / dA^k_ij     how much map k matters for c
    (2) S^c       = sum_k  alpha^c_k * A^k             weighted sum of maps, (u, v)
    (3) L^c       = ReLU(S^c)                          keep positive evidence only

L^c is a 7x7 map. It is upsampled to image size only for display and scoring;
upsampling adds smoothness, not spatial information (one cell covers about
32x32 pixels of the 224 px input).

Which score y^c
---------------
``score="logit"``  y^c = z_c, exactly as in the paper.
``score="margin"`` y^c = z_c - z_other. With a two-class softmax,
p_c = sigmoid(z_c - z_other), so the margin is the log-odds: the only
quantity the prediction depends on. Features that raise both logits equally
change nothing about the decision and receive no credit under the margin,
but do under the raw logit. With the margin, the pneumonia and normal maps
are exact opposites before the ReLU (S^normal = -S^pneumonia).

What Grad-CAM reduces to for this ResNet50
------------------------------------------
After layer4 the network applies global average pooling and one linear
layer (dropout is inactive in eval mode):

    z_c = sum_k  W_ck * (1/Z) * sum_ij A^k_ij  +  b_c

so dz_c / dA^k_ij = W_ck / Z at every cell, and equation (1) gives
alpha^c_k = W_ck / Z. Grad-CAM on this layer is therefore exactly Class
Activation Mapping (Zhou et al., CVPR 2016) divided by Z, the equivalence
shown in the Grad-CAM paper. The same holds for the DenseNet121 baseline at
its final ReLU. With the margin score, W_ck becomes W_ck - W_other,k.
``verify_gradcam.py`` checks all of this numerically.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

SCORES: tuple[str, ...] = ("margin", "logit")


@dataclass
class CamOutput:
    """Grad-CAM results for a batch (all tensors on the CPU)."""

    cam: torch.Tensor  # (B, u, v)  L^c = ReLU(S^c), unnormalised
    signed_map: torch.Tensor  # (B, u, v)  S^c before the ReLU
    weights: torch.Tensor  # (B, K)     alpha^c_k
    logits: torch.Tensor  # (B, 2)     z
    probs: torch.Tensor  # (B, 2)     softmax(z)
    target_classes: torch.Tensor  # (B,)   class c explained for each image
    scores: torch.Tensor  # (B,)       y^c


class GradCAM:
    """Grad-CAM for one target layer, usable as a context manager.

    Example::

        with GradCAM(model, model.layer4[-1]) as gradcam:
            out = gradcam(images, target_classes=torch.tensor([1]))
        heatmap = normalize_cam(upsample_cam(out.cam, (224, 224)))
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        # Only a forward hook is registered on the module; the backward hook
        # is attached to the output tensor inside it (see below).
        self._handle = target_layer.register_forward_hook(self._forward_hook)

    # ------------------------------------------------------------------
    # Hook stage 1: forward pass
    # ------------------------------------------------------------------
    def _forward_hook(self, module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        """Runs immediately after the target layer computes its output A.

        * Stores A. ``detach()`` takes it out of the autograd graph (it is
          data, not something to differentiate). ``clone()`` copies it,
          because a later in-place operation would otherwise overwrite what
          we stored (torchvision's DenseNet, for example, applies
          ``ReLU(inplace=True)`` to its last feature maps).
        * Registers a hook on the output *tensor*. Autograd will call it
          during the backward pass with dy^c/dA, the gradient arriving at
          exactly this tensor: the input to equation (1).

        A tensor hook is used rather than ``nn.Module.register_full_backward_hook``
        because the module version wraps the output in an extra autograd node
        that raises an error when a later operation modifies the output in
        place, while the tensor hook gives the gradient w.r.t. A directly.

        Returning ``None`` matters: a forward hook that returns a value
        replaces the layer's output.
        """
        self.activations = output.detach().clone()
        output.register_hook(self._gradient_hook)

    # ------------------------------------------------------------------
    # Hook stage 2: backward pass
    # ------------------------------------------------------------------
    def _gradient_hook(self, grad: torch.Tensor) -> None:
        """Receives dy^c / dA^k_ij for every image, map and cell.

        ``grad`` has the same shape as A, (B, K, u, v). Each entry says how
        much the score y^c would change per unit increase of that activation.
        Returning ``None`` leaves the gradient flowing on unchanged.
        """
        self.gradients = grad.detach().clone()

    def remove(self) -> None:
        """Detach the forward hook from the model."""
        self._handle.remove()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *exc) -> None:
        self.remove()

    # ------------------------------------------------------------------
    # Stage 3: combine activations and gradients
    # ------------------------------------------------------------------
    def __call__(
        self,
        images: torch.Tensor,
        target_classes: torch.Tensor | None = None,
        score: str = "margin",
    ) -> CamOutput:
        """Compute Grad-CAM for a batch.

        Args:
            images: Preprocessed batch (B, 3, H, W) on the model's device.
            target_classes: Class c to explain per image. Pass the class
                predicted at the operating threshold; ``None`` falls back to
                argmax(z), which equals a 0.5 threshold.
            score: ``"margin"`` (log-odds, default) or ``"logit"`` (paper).
        """
        if score not in SCORES:
            raise ValueError(f"score must be one of {SCORES}")

        # Eval mode: BatchNorm uses its stored running statistics and dropout
        # is off, so we explain the model as it makes predictions. It also
        # makes every image in the batch independent of the others.
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        # Track gradients from the input onward. A loaded model's parameters
        # already require gradients, but this guarantees a graph through the
        # target layer even if a stage was left frozen (requires_grad=False).
        x = images.detach().clone().requires_grad_(True)

        with torch.enable_grad():
            # Forward pass. The forward hook fires inside this call and
            # stores A (B, K, u, v).
            logits = self.model(x)  # z, shape (B, 2)

            batch = torch.arange(logits.size(0), device=logits.device)
            if target_classes is None:
                target_classes = logits.argmax(dim=1)
            target_classes = target_classes.to(logits.device).long()

            z_c = logits[batch, target_classes]
            if score == "margin":
                if logits.size(1) != 2:
                    raise ValueError("score='margin' is defined for two classes")
                y = z_c - logits[batch, 1 - target_classes]  # log-odds of c
            else:
                y = z_c  # raw logit of c

            # Backward pass. The gradient hook fires inside this call and
            # stores dy/dA. In eval mode image b's score depends only on
            # image b, so the gradient of the SUM delivers each image's own
            # dy_b/dA_b into its own slice of the batch: one backward pass
            # for the whole batch instead of one per image.
            y.sum().backward()

        A = self.activations  # (B, K, u, v)
        G = self.gradients  # (B, K, u, v): dy^c / dA^k_ij
        if A is None or G is None:
            raise RuntimeError("Hooks did not fire; is target_layer part of the model's forward pass?")

        # Equation (1): alpha^c_k = (1/Z) sum_ij dy^c/dA^k_ij.
        # Averaging over the two spatial axes (2, 3) is global average
        # pooling of the gradient: one importance weight per feature map.
        alpha = G.mean(dim=(2, 3))  # (B, K)

        # Equation (2): S^c = sum_k alpha^c_k * A^k.
        # Reshape alpha to (B, K, 1, 1) so each weight scales its whole 7x7
        # map, then sum over the feature map axis (1).
        signed_map = (alpha[:, :, None, None] * A).sum(dim=1)  # (B, u, v)

        # Equation (3): L^c = ReLU(S^c). Positive cells are where the features
        # push the score towards class c. Negative cells argue against c and
        # would otherwise dominate the colour scale, so they are clipped.
        cam = torch.relu(signed_map)  # (B, u, v)

        probs = torch.softmax(logits.detach(), dim=1)
        self.model.zero_grad(set_to_none=True)
        return CamOutput(
            cam=cam.cpu(),
            signed_map=signed_map.cpu(),
            weights=alpha.cpu(),
            logits=logits.detach().cpu(),
            probs=probs.cpu(),
            target_classes=target_classes.cpu(),
            scores=y.detach().cpu(),
        )


def upsample_cam(cam: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Bilinearly resize (u, v) or (B, u, v) maps to ``size`` = (height, width).

    ``align_corners=False`` treats each of the 7x7 values as the centre of a
    cell covering its share of the image, which is how the receptive grid of
    the convolutional feature map lines up with the input.
    """
    squeeze = cam.dim() == 2
    maps = cam[None] if squeeze else cam
    up = F.interpolate(maps[:, None].float(), size=size, mode="bilinear", align_corners=False)[:, 0]
    return up[0] if squeeze else up


def normalize_cam(cam: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Min-max scale each map to [0, 1] for display.

    Normalisation is per image, so colour shows *relative* importance within
    that image; a weak map and a strong map both reach 1. Keep the raw map
    (``CamOutput.cam``) when magnitudes need comparing across images. A map
    with no positive evidence (all zeros after the ReLU) stays all zeros.
    """
    squeeze = cam.dim() == 2
    maps = (cam[None] if squeeze else cam).float()
    flat = maps.flatten(1)
    low = flat.min(dim=1).values[:, None, None]
    span = (flat.max(dim=1).values[:, None, None] - low)
    out = torch.where(span > eps, (maps - low) / span.clamp_min(eps), torch.zeros_like(maps))
    return out[0] if squeeze else out
