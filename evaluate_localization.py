"""Quantitative Grad-CAM localisation against RSNA radiologist boxes.

Every positive (Lung Opacity) case in the chosen split is explained for the
positive class, whatever the model predicted, and scored with the pointing
game, energy inside boxes and IoU (see ``src/localization.py``). Results are
reported overall and separately for cases the model detected (TP) and missed
(FN) at the validation-selected operating threshold.

Use a model trained on the RSNA manifest. Scoring the paediatric Kermany
model on adult RSNA images mixes localisation failure with domain shift.

Example::

    python evaluate_localization.py --checkpoint outputs/runs/resnet50_rsna_seed0/best.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np
import torch

from src.architectures import ARCHITECTURES
from src.cam_figures import save_cam_panel
from src.data import prepare_cache
from src.gradcam import SCORES, GradCAM, normalize_cam, upsample_cam
from src.inference import load_display_image, load_model_inputs, load_trained_model, predict_records
from src.localization import localization_scores, summarize_localization
from src.operating_point import threshold_for_sensitivity
from src.repro import seed_everything
from src.splits import file_sha256, read_manifest
from src.utils import get_device, get_logger

logger = get_logger()
POSITIVE = 1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", default="data/splits/rsna_manifest.csv")
    p.add_argument("--boxes", default="data/splits/rsna_boxes.json")
    p.add_argument("--cache-dir", default="data/cache_256")
    p.add_argument("--cache-size", type=int, default=256)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--min-sensitivity", type=float, default=0.90)
    p.add_argument("--score", choices=SCORES, default="margin")
    p.add_argument("--layer", default=None)
    p.add_argument("--tolerance", type=float, default=15 / 224,
                   help="Pointing tolerance as a fraction of image width (15 px at 224 px).")
    p.add_argument("--iou-thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--figures", type=int, default=12, help="Example figures to save (random, seeded).")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-cases", type=int, default=None, help="Limit cases (debugging only).")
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
        "outputs", "localization", f"{meta['run_name']}_{args.split}_{layer_name}_{args.score}"
    )
    os.makedirs(out_dir, exist_ok=True)
    if meta.get("manifest_sha256") != file_sha256(args.manifest):
        logger.warning("This model was NOT trained on %s; results mix localisation with domain shift.",
                       args.manifest)

    with open(args.boxes, encoding="utf-8") as handle:
        box_file = json.load(handle)
    grid = int(box_file["image_size"])
    boxes = box_file["boxes"]

    records = read_manifest(args.manifest)
    val_records = [r for r in records if r["split"] == "val"]
    cases = [r for r in records if r["split"] == args.split and r["label"] == POSITIVE]
    cases = [r for r in cases if boxes.get(r["patient_key"])]
    if args.max_cases:
        cases = cases[:args.max_cases]
    prepare_cache(val_records + cases, args.cache_dir, args.cache_size)

    operating = threshold_for_sensitivity(
        np.array([r["label"] for r in val_records]),
        predict_records(model, val_records, args.cache_dir, device, image_size),
        args.min_sensitivity,
    )
    logger.info("Operating point (validation): %s; %d positive cases to score", operating, len(cases))

    tolerance_px = args.tolerance * grid
    rng = np.random.default_rng(args.seed)
    figure_ids = set(rng.choice(len(cases), size=min(args.figures, len(cases)), replace=False).tolist())
    rows: list[dict] = []

    with GradCAM(model, model.get_submodule(layer_name)) as gradcam:
        for start in range(0, len(cases), args.batch_size):
            chunk = cases[start:start + args.batch_size]
            inputs = load_model_inputs(chunk, args.cache_dir, image_size).to(device)
            targets = torch.full((len(chunk),), POSITIVE)
            out = gradcam(inputs, targets, score=args.score)
            # Map the 7x7 grid onto the annotated pixel grid (pure scaling,
            # because images were resized without cropping).
            cams = upsample_cam(out.cam, (grid, grid)).numpy()

            for j, record in enumerate(chunk):
                case_boxes = [tuple(b) for b in boxes[record["patient_key"]]]
                prob = float(out.probs[j, POSITIVE])
                row = {
                    "patient_id": record["patient_key"],
                    "view": record.get("view", "unknown"),
                    "prob_positive": prob,
                    "detected": int(prob >= operating["threshold"]),
                    "n_boxes": len(case_boxes),
                    **localization_scores(cams[j], case_boxes, tolerance_px, tuple(args.iou_thresholds)),
                }
                rows.append(row)

                if start + j in figure_ids:
                    image = load_display_image(record, max_side=grid)
                    scale = image.shape[1] / grid
                    shown = [tuple(v * scale for v in b) for b in case_boxes]
                    cam_display = normalize_cam(upsample_cam(out.cam[j], image.shape)).numpy()
                    title = (
                        f"{record['patient_key'][:8]} | {'TP' if row['detected'] else 'FN'} | "
                        f"P(opacity)={prob:.3f} | pointing {'hit' if row['pointing_hit'] else 'miss'} | "
                        f"energy in boxes {row['energy_inside']:.2f} (chance {row['energy_chance']:.2f})"
                    )
                    save_cam_panel(image, cam_display,
                                   os.path.join(out_dir, "figures", f"{record['patient_key']}.png"),
                                   title, boxes=shown)
            logger.info("Scored %d / %d", min(start + args.batch_size, len(cases)), len(cases))

    with open(os.path.join(out_dir, "per_image.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "checkpoint": args.checkpoint,
        "arch": meta["arch"],
        "layer": layer_name,
        "score": args.score,
        "split": args.split,
        "tolerance_px": tolerance_px,
        "grid": grid,
        "operating_point": operating,
        "all_positives": summarize_localization(rows, args.n_boot, args.seed),
        "detected_TP": summarize_localization([r for r in rows if r["detected"]], args.n_boot, args.seed),
        "missed_FN": summarize_localization([r for r in rows if not r["detected"]], args.n_boot, args.seed),
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    overall = summary["all_positives"]
    logger.info(
        "Pointing %.3f [%.3f, %.3f] vs chance %.3f | energy in boxes %.3f | mean IoU@0.5 %s | n=%d",
        overall["pointing_accuracy"]["mean"], overall["pointing_accuracy"]["ci_low"],
        overall["pointing_accuracy"]["ci_high"], overall["pointing_chance"]["mean"],
        overall["energy_inside"]["mean"],
        f"{overall['iou@0.5']['mean']:.3f}" if "iou@0.5" in overall else "n/a",
        overall["pointing_accuracy"]["n"],
    )
    logger.info("Results written to %s", out_dir)


if __name__ == "__main__":
    main()
