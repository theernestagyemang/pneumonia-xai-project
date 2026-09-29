"""Quantify how often Grad-CAM's peak activation falls in the image border.

Motivated by a qualitative observation during the RRR audit: several true and
false positive cases showed their Grad-CAM peak in the outer image margin
(over the shoulder/soft tissue, outside the ribcage) rather than in the lung
fields. This script checks that observation across every case the model
called positive on the test set, not just the small sample the audit saved
figures for, and reports it against a chance baseline.

Usage::

    python border_attention_check.py --checkpoint outputs/runs/resnet50_seed0/best.pt
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from src.architectures import ARCHITECTURES
from src.data import prepare_cache
from src.gradcam import GradCAM
from src.inference import load_model_inputs, load_trained_model, predict_records
from src.operating_point import threshold_for_sensitivity
from src.repro import seed_everything
from src.splits import read_manifest
from src.utils import get_device, get_logger

logger = get_logger()


def peak_in_border(cam_7x7: np.ndarray, margin_cells: int = 1) -> bool:
    """True if the map's peak cell lies in the outer ring of the 7x7 grid.

    margin_cells=1 means the outermost ring of cells (rows/cols 0 and 6 of a
    7x7 grid), which covers the outer ~2/7 (about 29%) of each axis, a
    reasonably strict definition of "border" rather than "not dead centre."
    """
    row, col = np.unravel_index(int(np.argmax(cam_7x7)), cam_7x7.shape)
    size = cam_7x7.shape[0]
    return row < margin_cells or row >= size - margin_cells or col < margin_cells or col >= size - margin_cells


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", default="data/splits/manifest.csv")
    parser.add_argument("--cache-dir", default="data/cache_256")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device(None)
    model, meta = load_trained_model(args.checkpoint, device)
    image_size = meta.get("image_size", 224)
    layer = model.get_submodule(ARCHITECTURES[meta["arch"]].gradcam_layer)

    records = read_manifest(args.manifest)
    val_records = [r for r in records if r["split"] == "val"]
    test_records = [r for r in records if r["split"] == "test"]
    prepare_cache(val_records + test_records, args.cache_dir, 256)

    val_probs = predict_records(model, val_records, args.cache_dir, device, image_size)
    val_labels = np.array([r["label"] for r in val_records])
    threshold = threshold_for_sensitivity(val_labels, val_probs, 0.90)["threshold"]

    test_probs = predict_records(model, test_records, args.cache_dir, device, image_size)
    positive_records = [r for r, p in zip(test_records, test_probs) if p >= threshold]
    positive_labels = np.array([r["label"] for r in positive_records])
    logger.info("Threshold %.4f -> %d positive predictions out of %d test images (%d true positive, %d false positive)",
                threshold, len(positive_records), len(test_records),
                int((positive_labels == 1).sum()), int((positive_labels == 0).sum()))

    border_flags = {"TP": [], "FP": []}
    with GradCAM(model, layer) as gradcam:
        for start in range(0, len(positive_records), args.batch_size):
            chunk = positive_records[start:start + args.batch_size]
            inputs = load_model_inputs(chunk, args.cache_dir, image_size).to(device)
            targets = torch.ones(len(chunk), dtype=torch.long)  # explaining "pneumonia", the predicted class
            out = gradcam(inputs, targets, score="margin")
            for j, record in enumerate(chunk):
                category = "TP" if record["label"] == 1 else "FP"
                border_flags[category].append(peak_in_border(out.cam[j].numpy()))

    # Chance baseline: fraction of the 7x7 grid's cells that count as "border"
    # under the same margin_cells=1 definition (the outer ring of a 7x7 grid).
    grid = 7
    border_cells = grid * grid - (grid - 2) * (grid - 2)
    chance = border_cells / (grid * grid)

    result = {"threshold": threshold, "chance_border_fraction": chance}
    for category, flags in border_flags.items():
        if flags:
            frac = float(np.mean(flags))
            result[category] = {"n": len(flags), "border_fraction": frac, "vs_chance": frac - chance}
            logger.info("%s: %d/%d (%.1f%%) peak in border ring, chance %.1f%%",
                        category, sum(flags), len(flags), 100 * frac, 100 * chance)

    with open("outputs/border_attention_check.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)


if __name__ == "__main__":
    main()
