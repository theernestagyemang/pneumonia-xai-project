"""RSNA Pneumonia Detection Challenge: PNG conversion, manifest and boxes.

Download (requires accepting the competition rules on Kaggle)::

    kaggle competitions download -c rsna-pneumonia-detection-challenge -p data/rsna
    unzip data/rsna/rsna-pneumonia-detection-challenge.zip -d data/rsna

Expected files: ``stage_2_train_labels.csv`` (patientId, x, y, width, height,
Target; one row per box), ``stage_2_detailed_class_info.csv`` (patientId,
class) and ``stage_2_train_images/<patientId>.dcm``.

Task definition (from the dataset design): "Lung Opacity" (positive) versus
"Normal". "No Lung Opacity / Not Normal" is excluded, which makes the task
easier than real triage (spectrum bias; state this as a limitation). The
manifest reuses the Kermany column names so ``train.py`` works unchanged:
label 1 means Lung Opacity even though the code calls the class PNEUMONIA.
The DICOM ``ViewPosition`` (PA or AP) is stored because view is a plausible
shortcut: portable AP films come from sicker patients.

Usage::

    python -m src.rsna --rsna-dir data/rsna --png-size 1024
    python train.py --arch resnet50 --seed 0 --manifest data/splits/rsna_manifest.csv \\
        --run-name resnet50_rsna_seed0
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

from .splits import MANIFEST_FIELDS, check_patient_disjoint, file_md5, file_sha256
from .utils import get_logger

logger = get_logger()

POSITIVE_CLASS = "Lung Opacity"
NEGATIVE_CLASS = "Normal"
RSNA_FIELDS: tuple[str, ...] = MANIFEST_FIELDS + ("view",)


def read_labels(labels_csv: str) -> dict[str, dict]:
    """Return ``{patientId: {"target": 0/1, "boxes": [(x, y, w, h), ...]}}``."""
    patients: dict[str, dict] = {}
    with open(labels_csv, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            entry = patients.setdefault(row["patientId"], {"target": int(row["Target"]), "boxes": []})
            if entry["target"] != int(row["Target"]):
                raise ValueError(f"Inconsistent Target for {row['patientId']}")
            if row["Target"] == "1":
                entry["boxes"].append(tuple(float(row[k]) for k in ("x", "y", "width", "height")))
    return patients


def read_class_info(class_csv: str) -> dict[str, str]:
    """Return ``{patientId: class}``, checking duplicated rows agree."""
    classes: dict[str, str] = {}
    with open(class_csv, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if classes.setdefault(row["patientId"], row["class"]) != row["class"]:
                raise ValueError(f"Conflicting classes for {row['patientId']}")
    return classes


def convert_dicom(dicom_path: str, png_path: str, png_size: int) -> tuple[str, int]:
    """Write a grayscale PNG (square, ``png_size``) and return (view, original size)."""
    import pydicom  # Imported lazily: only needed for conversion.

    dataset = pydicom.dcmread(dicom_path)
    pixels = dataset.pixel_array.astype(np.float32)
    if getattr(dataset, "PhotometricInterpretation", "") == "MONOCHROME1":
        pixels = pixels.max() - pixels  # MONOCHROME1 stores bright as low values
    pixels -= pixels.min()
    pixels /= max(float(pixels.max()), 1e-6)
    image = Image.fromarray((pixels * 255).round().astype(np.uint8), mode="L")
    original_size = image.width
    if image.width != png_size or image.height != png_size:
        image = image.resize((png_size, png_size), Image.Resampling.LANCZOS)
    tmp = png_path + ".tmp"
    image.save(tmp, format="PNG")
    os.replace(tmp, png_path)
    return str(getattr(dataset, "ViewPosition", "unknown")), original_size


def build_rsna_manifest(
    rsna_dir: str,
    manifest_out: str,
    boxes_out: str,
    png_dir: str,
    png_size: int = 1024,
    original_size: int = 1024,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> list[dict]:
    """Convert images, split by patient (stratified) and write manifest + boxes."""
    labels = read_labels(os.path.join(rsna_dir, "stage_2_train_labels.csv"))
    classes = read_class_info(os.path.join(rsna_dir, "stage_2_detailed_class_info.csv"))
    dicom_dir = os.path.join(rsna_dir, "stage_2_train_images")
    os.makedirs(png_dir, exist_ok=True)

    views_path = os.path.join(png_dir, "views.json")
    views: dict[str, str] = {}
    if os.path.exists(views_path):
        with open(views_path, encoding="utf-8") as handle:
            views = json.load(handle)

    records: list[dict] = []
    for patient_id in tqdm(sorted(classes), desc="RSNA images"):
        cls = classes[patient_id]
        if cls not in (POSITIVE_CLASS, NEGATIVE_CLASS):
            continue
        target = labels[patient_id]["target"]
        if target != int(cls == POSITIVE_CLASS):
            raise ValueError(f"{patient_id}: class '{cls}' disagrees with Target={target}")
        png_path = os.path.join(png_dir, f"{patient_id}.png")
        if not os.path.exists(png_path):
            views[patient_id], _ = convert_dicom(
                os.path.join(dicom_dir, f"{patient_id}.dcm"), png_path, png_size
            )
        records.append({
            "path": png_path,
            "label": target,
            "subtype": "opacity" if target else "normal",
            "patient_key": patient_id,
            "md5": file_md5(png_path),
            "source_split": "rsna",
            "split": "",
            "view": views.get(patient_id, "unknown"),
        })
    with open(views_path, "w", encoding="utf-8") as handle:
        json.dump(views, handle)

    # One image per patientId in this release, so grouping by patient is
    # equivalent to a stratified image split; grouping is kept so the code
    # stays correct if that ever changes. Checked explicitly here.
    counts = Counter(r["patient_key"] for r in records)
    if max(counts.values()) > 1:
        logger.warning("Some patients have several images; grouped splitting handles this.")

    strata = [f"{r['label']}-{r['view']}" for r in records]  # balance class and view
    groups = [r["patient_key"] for r in records]
    outer = StratifiedGroupKFold(n_splits=round(1 / test_fraction), shuffle=True, random_state=seed)
    rest_idx, test_idx = next(outer.split(np.zeros(len(records)), strata, groups))
    for i in test_idx:
        records[i]["split"] = "test"
    inner_splits = round((1 - test_fraction) / val_fraction)
    inner = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    train_rel, val_rel = next(inner.split(
        np.zeros(len(rest_idx)), [strata[i] for i in rest_idx], [groups[i] for i in rest_idx]
    ))
    for i in rest_idx[train_rel]:
        records[i]["split"] = "train"
    for i in rest_idx[val_rel]:
        records[i]["split"] = "val"
    check_patient_disjoint(records)

    os.makedirs(os.path.dirname(os.path.abspath(manifest_out)), exist_ok=True)
    with open(manifest_out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RSNA_FIELDS)
        writer.writeheader()
        writer.writerows(records)

    # Boxes are given on the original 1024 px grid; rescale to the PNG grid.
    scale = png_size / original_size
    boxes = {
        "image_size": png_size,
        "boxes": {
            r["patient_key"]: [[v * scale for v in box] for box in labels[r["patient_key"]]["boxes"]]
            for r in records
            if r["label"] == 1
        },
    }
    with open(boxes_out, "w", encoding="utf-8") as handle:
        json.dump(boxes, handle)

    for split in ("train", "val", "test"):
        subset = [r for r in records if r["split"] == split]
        by_label = Counter(r["label"] for r in subset)
        by_view = defaultdict(Counter)
        for r in subset:
            by_view[r["view"]][r["label"]] += 1
        logger.info("%-5s n=%5d normal=%5d opacity=%5d  views %s", split, len(subset),
                    by_label[0], by_label[1], {v: dict(c) for v, c in by_view.items()})
    logger.info("Manifest %s (sha256 %s), boxes %s", manifest_out, file_sha256(manifest_out), boxes_out)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare RSNA pneumonia data for training and localisation.")
    parser.add_argument("--rsna-dir", default="data/rsna")
    parser.add_argument("--png-dir", default="data/rsna_png")
    parser.add_argument(
        "--png-size", type=int, default=1024,
        help="Use 512 to halve disk use (~4x fewer bytes); boxes are rescaled to match.",
    )
    parser.add_argument("--manifest", default="data/splits/rsna_manifest.csv")
    parser.add_argument("--boxes", default="data/splits/rsna_boxes.json")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--split-seed", type=int, default=42)
    args = parser.parse_args()
    build_rsna_manifest(
        args.rsna_dir, args.manifest, args.boxes, args.png_dir, args.png_size,
        val_fraction=args.val_fraction, test_fraction=args.test_fraction, seed=args.split_seed,
    )


if __name__ == "__main__":
    main()
