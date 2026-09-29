"""Localisation metrics comparing Grad-CAM with ground truth bounding boxes.

All functions take a Grad-CAM map already upsampled to the annotated image's
pixel grid, shape (H, W), and boxes as (x, y, width, height) in the same
pixels (the RSNA format).

Metrics
-------
* Pointing game (Zhang et al., IJCV 2018): a hit if the map's maximum lies
  inside a box, or within ``tolerance_px`` of one. Zhang et al. used 15 px at
  their evaluation resolution; scale it to yours (15/224 of the image width
  here). Chance level for a uniformly random point is the fraction of pixels
  that would count as a hit, computed exactly per image.
* Energy inside boxes: the share of the (ReLU'd) map's total mass inside the
  boxes. A uniform map scores the box area fraction.
* IoU: the map is binarised at a fraction of its maximum and compared with
  the union of boxes. Boxes are loose rectangles and the map starts at 7x7,
  so absolute IoU values are expected to be low; compare across methods,
  layers or baselines rather than against a fixed target.
"""

from __future__ import annotations

import numpy as np

Box = tuple[float, float, float, float]


def boxes_to_mask(boxes: list[Box], height: int, width: int) -> np.ndarray:
    """Boolean mask of the union of boxes (pixel centres inside a box)."""
    mask = np.zeros((height, width), dtype=bool)
    for x, y, w, h in boxes:
        x0, y0 = max(int(np.floor(x)), 0), max(int(np.floor(y)), 0)
        x1, y1 = min(int(np.ceil(x + w)), width), min(int(np.ceil(y + h)), height)
        mask[y0:y1, x0:x1] = True
    return mask


def tolerance_mask(boxes: list[Box], height: int, width: int, tolerance_px: float) -> np.ndarray:
    """Pixels within Euclidean distance ``tolerance_px`` of any box."""
    rows = np.arange(height)[:, None] + 0.5
    cols = np.arange(width)[None, :] + 0.5
    mask = np.zeros((height, width), dtype=bool)
    for x, y, w, h in boxes:
        dx = np.maximum(np.maximum(x - cols, 0), cols - (x + w))
        dy = np.maximum(np.maximum(y - rows, 0), rows - (y + h))
        mask |= dx**2 + dy**2 <= tolerance_px**2
    return mask


def cam_peak(cam: np.ndarray) -> tuple[int, int]:
    """(row, col) of the map maximum; the first in raster order on ties."""
    row, col = np.unravel_index(int(np.argmax(cam)), cam.shape)
    return int(row), int(col)


def localization_scores(
    cam: np.ndarray,
    boxes: list[Box],
    tolerance_px: float,
    iou_thresholds: tuple[float, ...] = (0.3, 0.5, 0.7),
) -> dict:
    """All per-image metrics plus their chance baselines."""
    height, width = cam.shape
    box_mask = boxes_to_mask(boxes, height, width)
    hit_region = tolerance_mask(boxes, height, width, tolerance_px)
    total = float(cam.sum())
    row, col = cam_peak(cam)

    scores = {
        "pointing_hit": int(total > 0 and hit_region[row, col]),
        "pointing_chance": float(hit_region.mean()),
        "energy_inside": float(cam[box_mask].sum() / total) if total > 0 else 0.0,
        "energy_chance": float(box_mask.mean()),
        "empty_map": int(total == 0),
    }
    peak_value = float(cam.max())
    for t in iou_thresholds:
        region = cam >= t * peak_value if peak_value > 0 else np.zeros_like(box_mask)
        union = np.logical_or(region, box_mask).sum()
        scores[f"iou@{t}"] = float(np.logical_and(region, box_mask).sum() / union) if union else 0.0
    return scores


def bootstrap_mean_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Mean with a percentile bootstrap confidence interval over images."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_boot, values.size), replace=True).mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci_low": float(np.quantile(means, alpha / 2)),
        "ci_high": float(np.quantile(means, 1 - alpha / 2)),
        "n": int(values.size),
    }


def summarize_localization(rows: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """Aggregate per-image rows (one image per patient) with bootstrap CIs.

    The key comparison is observed minus chance, per image: the interval for
    ``pointing_minus_chance`` excluding 0 means Grad-CAM points into the
    annotated opacities more often than a random point would.
    """
    if not rows:
        return {"n": 0}
    column = lambda key: np.array([r[key] for r in rows], dtype=float)  # noqa: E731
    summary = {
        "pointing_accuracy": bootstrap_mean_ci(column("pointing_hit"), n_boot, seed),
        "pointing_chance": bootstrap_mean_ci(column("pointing_chance"), n_boot, seed),
        "pointing_minus_chance": bootstrap_mean_ci(
            column("pointing_hit") - column("pointing_chance"), n_boot, seed
        ),
        "energy_inside": bootstrap_mean_ci(column("energy_inside"), n_boot, seed),
        "energy_minus_chance": bootstrap_mean_ci(
            column("energy_inside") - column("energy_chance"), n_boot, seed
        ),
        "empty_maps": int(column("empty_map").sum()),
    }
    for key in rows[0]:
        if key.startswith("iou@"):
            ious = column(key)
            summary[key] = bootstrap_mean_ci(ious, n_boot, seed)
            summary[f"hit_rate_{key}>=0.1"] = float((ious >= 0.1).mean())
            summary[f"hit_rate_{key}>=0.25"] = float((ious >= 0.25).mean())
    return summary
