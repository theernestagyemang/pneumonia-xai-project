"""Figures for Grad-CAM audit: original | heatmap | overlay, and contact sheets.

Colour scale: ``inferno``, a perceptually uniform map whose lightness rises
monotonically with value, so brighter always means more relevant and it
stays readable in grayscale print. Rainbow maps such as ``jet`` are avoided
because their lightness is not monotonic, which creates false boundaries.
In the overlay the heatmap's opacity also rises with its value, so
low-relevance regions leave the radiograph visible.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import colormaps  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

CMAP = colormaps["inferno"]
INK = "#2b2b29"
MUTED_INK = "#6b6a65"
MAX_OVERLAY_ALPHA = 0.65
COLORBAR_LABEL = "Grad-CAM relevance\n(min-max normalised per image)"
_OUTLINE = [pe.withStroke(linewidth=3, foreground="black")]


def overlay_rgba(cam: np.ndarray) -> np.ndarray:
    """RGBA heatmap whose alpha grows with relevance (0 is fully transparent)."""
    rgba = CMAP(cam)
    rgba[..., 3] = MAX_OVERLAY_ALPHA * cam
    return rgba


def _draw_annotations(ax, boxes, peak) -> None:
    for x, y, w, h in boxes or []:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="white",
                               linewidth=1.6, linestyle="--", path_effects=_OUTLINE))
    if peak is not None:
        ax.plot(*peak, marker="+", markersize=14, markeredgewidth=2.2,
                color="white", path_effects=_OUTLINE, clip_on=False)


def save_cam_panel(
    image: np.ndarray,
    cam: np.ndarray,
    out_path: str,
    title: str,
    boxes: list[tuple[float, float, float, float]] | None = None,
    mark_peak: bool = True,
) -> None:
    """Save original | heatmap | overlay for one image.

    Args:
        image: Grayscale radiograph in [0, 1], shape (H, W).
        cam: Normalised Grad-CAM in [0, 1], upsampled to (H, W).
        out_path: PNG path.
        title: Case description shown above the panels.
        boxes: Optional ground truth boxes (x, y, width, height) in image pixels.
        mark_peak: Mark the CAM maximum, the point used by the pointing game.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    height, width = image.shape
    peak_row, peak_col = np.unravel_index(int(np.argmax(cam)), cam.shape)
    peak = (peak_col, peak_row) if mark_peak and cam.max() > 0 else None

    panel_width = 3.6  # inches per image panel
    fig, axes = plt.subplots(1, 3, figsize=(3 * panel_width + 1.2, panel_width * height / width + 1.0),
                             constrained_layout=True)
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original", loc="left", fontsize=10, color=INK)
    axes[1].imshow(cam, cmap=CMAP, vmin=0, vmax=1)
    axes[1].set_title("Grad-CAM heatmap", loc="left", fontsize=10, color=INK)
    axes[2].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[2].imshow(overlay_rgba(cam))
    axes[2].set_title("Overlay", loc="left", fontsize=10, color=INK)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    for ax in axes[1:]:
        _draw_annotations(ax, boxes, peak)

    colorbar = fig.colorbar(ScalarMappable(Normalize(0, 1), CMAP), ax=axes, shrink=0.85, pad=0.01)
    colorbar.set_label(COLORBAR_LABEL, fontsize=8, color=MUTED_INK)
    colorbar.ax.tick_params(labelsize=7, colors=MUTED_INK, length=0)
    colorbar.outline.set_visible(False)

    legend = "+ CAM peak" + ("   dashed box: radiologist annotation" if boxes else "")
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK)
    fig.text(0.01, 0.005, legend, fontsize=7, color=MUTED_INK, ha="left", va="bottom")
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def save_contact_sheet(
    items: list[tuple[np.ndarray, np.ndarray, str]],
    out_path: str,
    title: str,
    ncols: int = 4,
) -> None:
    """Grid of overlays (image, normalised cam, caption) for one category."""
    if not items:
        return
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    ncols = min(ncols, len(items))
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3.2 * nrows + 0.4),
                             squeeze=False, constrained_layout=True)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (image, cam, caption) in zip(axes.flat, items):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.imshow(overlay_rgba(cam))
        ax.set_title(caption, fontsize=7, color=INK)
    colorbar = fig.colorbar(ScalarMappable(Normalize(0, 1), CMAP), ax=axes, shrink=0.6, pad=0.01)
    colorbar.set_label(COLORBAR_LABEL, fontsize=8, color=MUTED_INK)
    colorbar.ax.tick_params(labelsize=7, colors=MUTED_INK, length=0)
    colorbar.outline.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)
