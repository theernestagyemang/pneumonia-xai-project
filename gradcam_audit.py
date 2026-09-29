"""Grad-CAM visual audit of true positives, false positives and false negatives.

1. Picks the operating threshold on the validation split (highest specificity
   with sensitivity >= 0.90, from the success criteria), unless --threshold
   is given.
2. Applies it unchanged to the audit split (test by default) and labels every
   case TP / FP / FN / TN; all predictions go to ``predictions.csv``.
3. Samples cases per category (seeded) and saves, for each, an
   original | heatmap | overlay figure, plus a contact sheet per category and
   the raw 7x7 maps in ``cams.npz`` for later quantitative analysis.

Each map explains the class the model *predicted at the operating threshold*
(so a false negative shows what drove the "normal" call). Use
``--explain pneumonia`` to instead show pneumonia evidence for every case,
which is often more informative for false negatives.

Example::

    python gradcam_audit.py --checkpoint outputs/runs/resnet50_seed0/best.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np
import torch

from src.architectures import ARCHITECTURES
from src.cam_figures import save_cam_panel, save_contact_sheet
from src.data import prepare_cache
from src.gradcam import SCORES, GradCAM, normalize_cam, upsample_cam
from src.inference import load_display_image, load_model_inputs, load_trained_model, predict_records
from src.operating_point import CATEGORIES, categorize, sample_cases, threshold_for_sensitivity
from src.repro import seed_everything
from src.splits import file_sha256, read_manifest
from src.utils import get_device, get_logger

logger = get_logger()
CLASS_NAMES = ("NORMAL", "PNEUMONIA")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", default="data/splits/manifest.csv")
    p.add_argument("--cache-dir", default="data/cache_256")
    p.add_argument("--cache-size", type=int, default=256)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--threshold", type=float, default=None, help="Skip validation-based selection.")
    p.add_argument("--min-sensitivity", type=float, default=0.90)
    p.add_argument("--categories", nargs="+", choices=CATEGORIES, default=["TP", "FP", "FN"])
    p.add_argument("--per-category", type=int, default=12)
    p.add_argument("--sampling", choices=["random", "confident"], default="random")
    p.add_argument("--explain", choices=["predicted", "pneumonia", "normal"], default="predicted")
    p.add_argument("--score", choices=SCORES, default="margin")
    p.add_argument("--layer", default=None, help="Module path, default: the architecture's Grad-CAM layer.")
    p.add_argument("--display-max-side", type=int, default=768)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--out-dir", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = get_device(args.device)
    model, meta = load_trained_model(args.checkpoint, device)
    layer_name = args.layer or ARCHITECTURES[meta["arch"]].gradcam_layer
    image_size = meta.get("image_size", 224)
    out_dir = args.out_dir or os.path.join(
        "outputs", "gradcam_audit", f"{meta['run_name']}_{args.split}_{args.explain}_{args.score}"
    )
    os.makedirs(out_dir, exist_ok=True)

    if meta.get("manifest_sha256") != file_sha256(args.manifest):
        logger.warning("Manifest differs from the one this model was trained with.")

    records = read_manifest(args.manifest)
    val_records = [r for r in records if r["split"] == "val"]
    audit_records = [r for r in records if r["split"] == args.split]
    prepare_cache(val_records + audit_records, args.cache_dir, args.cache_size)

    # Operating point: chosen on validation, applied unchanged to the audit split.
    if args.threshold is None:
        val_probs = predict_records(model, val_records, args.cache_dir, device, image_size)
        operating = threshold_for_sensitivity(
            np.array([r["label"] for r in val_records]), val_probs, args.min_sensitivity
        )
    else:
        operating = {"threshold": args.threshold, "rule": "given on command line"}
    threshold = operating["threshold"]
    logger.info("Operating point: %s", operating)

    labels = np.array([r["label"] for r in audit_records])
    probs = predict_records(model, audit_records, args.cache_dir, device, image_size)
    categories = categorize(labels, probs, threshold)
    counts = {c: int((categories == c).sum()) for c in CATEGORIES}
    logger.info("%s split at threshold %.4f: %s", args.split, threshold, counts)

    with open(os.path.join(out_dir, "predictions.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "patient_key", "label", "prob_pneumonia", "category"])
        for record, prob, category in zip(audit_records, probs, categories):
            writer.writerow([record["path"], record["patient_key"], record["label"], f"{prob:.6f}", category])

    samples = sample_cases(categories, probs, args.per_category, tuple(args.categories), args.sampling, args.seed)
    stored: dict[str, np.ndarray] = {}
    target_layer = model.get_submodule(layer_name)

    with GradCAM(model, target_layer) as gradcam:
        for category, indices in samples.items():
            sheet = []
            for start in range(0, len(indices), args.batch_size):
                chunk = indices[start:start + args.batch_size]
                chunk_records = [audit_records[i] for i in chunk]
                if args.explain == "predicted":
                    targets = torch.tensor([int(probs[i] >= threshold) for i in chunk])
                else:
                    targets = torch.full((len(chunk),), CLASS_NAMES.index(args.explain.upper()))
                inputs = load_model_inputs(chunk_records, args.cache_dir, image_size).to(device)
                out = gradcam(inputs, targets, score=args.score)

                for j, (index, record) in enumerate(zip(chunk, chunk_records)):
                    image = load_display_image(record, args.display_max_side)
                    cam = normalize_cam(upsample_cam(out.cam[j], image.shape)).numpy()
                    explained = CLASS_NAMES[int(out.target_classes[j])]
                    rank = start + j
                    name = f"{rank:02d}_{os.path.splitext(os.path.basename(record['path']))[0]}"
                    title = (
                        f"{category} | true {CLASS_NAMES[record['label']]} | "
                        f"P(pneumonia)={probs[index]:.3f} (threshold {threshold:.3f}) | "
                        f"explaining {explained} ({args.score}) | raw CAM max {float(out.cam[j].max()):.3g}"
                    )
                    save_cam_panel(image, cam, os.path.join(out_dir, category, f"{name}.png"), title)
                    sheet.append((image, cam, f"{name}\np={probs[index]:.3f}"))
                    stored[f"{category}/{name}"] = out.cam[j].numpy()

            save_contact_sheet(
                sheet, os.path.join(out_dir, f"contact_sheet_{category}.png"),
                f"{category}: {len(sheet)} of {counts[category]} cases ({args.sampling} sample), "
                f"explaining {args.explain}, {meta['arch']} {layer_name}",
            )

    np.savez_compressed(os.path.join(out_dir, "cams.npz"), **stored)
    summary = {
        "checkpoint": args.checkpoint,
        "arch": meta["arch"],
        "layer": layer_name,
        "score": args.score,
        "explain": args.explain,
        "split": args.split,
        "operating_point": operating,
        "counts": counts,
        "sampling": args.sampling,
        "seed": args.seed,
        "sampled": {c: [audit_records[i]["path"] for i in idx] for c, idx in samples.items()},
    }
    with open(os.path.join(out_dir, "audit_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    logger.info("Audit written to %s", out_dir)


if __name__ == "__main__":
    main()
