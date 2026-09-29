"""Patient grouped, deduplicated train / val / test manifest.

Implements the splitting protocol decided in the dataset design:

* The official ``test`` folder (624 images) is kept untouched as the held
  out test set.
* The official ``train`` and ``val`` folders are pooled, exact duplicate
  files (identical MD5) are removed, and the pool is re-split into train and
  validation **by patient** with ``StratifiedGroupKFold``.

Patient keys come from filenames. Pneumonia files are numbered separately for
bacterial and viral cases (``person12_bacteria_*`` and ``person12_virus_*``
are different children), so the key must include the subtype. Normal files
use two series (``IM-*`` and ``NORMAL2-IM-*``) with independent numbering.

Run once from the project root::

    python -m src.splits --data-root chest_xray --out data/splits/manifest.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
from collections import Counter, defaultdict

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .utils import get_logger

logger = get_logger()

CLASS_TO_LABEL: dict[str, int] = {"NORMAL": 0, "PNEUMONIA": 1}
SOURCE_SPLITS: tuple[str, ...] = ("train", "val", "test")
IMAGE_EXTENSIONS: tuple[str, ...] = (".jpeg", ".jpg", ".png")
MANIFEST_FIELDS: tuple[str, ...] = (
    "path",
    "label",
    "subtype",
    "patient_key",
    "md5",
    "source_split",
    "split",
)

_PNEUMONIA_RE = re.compile(r"^person(\d+)_(bacteria|virus)_", re.IGNORECASE)
_NORMAL_RE = re.compile(r"^(NORMAL2-)?IM-(\d+)-", re.IGNORECASE)


def parse_patient_key(filename: str, class_name: str) -> tuple[str, str]:
    """Derive ``(patient_key, subtype)`` from a Kermany dataset filename.

    Args:
        filename: Bare file name, for example ``person12_virus_44.jpeg``.
        class_name: ``NORMAL`` or ``PNEUMONIA``.

    Returns:
        The patient key (for example ``P-virus-12`` or ``N2-587``) and the
        subtype (``normal``, ``bacteria`` or ``virus``).

    Raises:
        ValueError: If the filename does not follow the known conventions,
            so an unexpected file can never silently form its own group.
    """
    if class_name == "PNEUMONIA":
        match = _PNEUMONIA_RE.match(filename)
        if match is None:
            raise ValueError(f"Unrecognised pneumonia filename: {filename}")
        subtype = match.group(2).lower()
        return f"P-{subtype}-{int(match.group(1))}", subtype

    match = _NORMAL_RE.match(filename)
    if match is None:
        raise ValueError(f"Unrecognised normal filename: {filename}")
    series = "N2" if match.group(1) else "N1"
    return f"{series}-{int(match.group(2))}", "normal"


def file_md5(path: str, chunk_size: int = 1 << 20) -> str:
    """Return the MD5 hex digest of a file (used for duplicate detection)."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path: str) -> str:
    """Return the SHA-256 of a file (used to fingerprint the manifest)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scan_dataset(data_root: str) -> list[dict]:
    """List every image under ``<root>/<split>/<class>`` with its metadata."""
    records: list[dict] = []
    for source_split in SOURCE_SPLITS:
        for class_name, label in CLASS_TO_LABEL.items():
            folder = os.path.join(data_root, source_split, class_name)
            for filename in sorted(os.listdir(folder)):
                if filename.startswith(".") or not filename.lower().endswith(
                    IMAGE_EXTENSIONS
                ):
                    continue
                path = os.path.join(folder, filename)
                patient_key, subtype = parse_patient_key(filename, class_name)
                records.append(
                    {
                        "path": path,
                        "label": label,
                        "subtype": subtype,
                        "patient_key": patient_key,
                        "md5": file_md5(path),
                        "source_split": source_split,
                        "split": "",
                    }
                )
    return records


def remove_exact_duplicates(records: list[dict]) -> list[dict]:
    """Keep one file per MD5 in the train/val pool; leave the test set intact.

    Duplicates inside the official test set are kept so the test set stays
    identical to the published 624 images (comparability). They are only
    counted here; the ``md5`` column lets evaluation run a deduplicated
    sensitivity analysis. A duplicate group that spans labels or crosses
    the test boundary would contaminate evaluation, so those cases raise.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[record["md5"]].append(record)

    kept: list[dict] = []
    dropped = test_duplicates = 0
    for group in groups.values():
        labels = {r["label"] for r in group}
        in_test = {r["source_split"] == "test" for r in group}
        if len(labels) > 1:
            raise ValueError(f"Identical files with different labels: {group}")
        if len(in_test) > 1:
            raise ValueError(f"Identical files inside and outside test: {group}")
        if in_test == {True}:
            kept.extend(group)
            test_duplicates += len(group) - 1
            continue
        group.sort(key=lambda r: r["path"])
        kept.append(group[0])
        dropped += len(group) - 1

    logger.info(
        "Removed %d exact duplicate files from train/val; kept %d duplicate files in test",
        dropped,
        test_duplicates,
    )
    return sorted(kept, key=lambda r: r["path"])


def assign_splits(records: list[dict], val_fraction: float, seed: int) -> None:
    """Fill the ``split`` column in place.

    The pool (official train plus val) is split with ``StratifiedGroupKFold``
    using the patient key as the group and the subtype as the stratum, so
    the bacterial and viral mix is also preserved. The first fold becomes
    validation, giving roughly ``1 / round(1 / val_fraction)`` of the pool.
    """
    pool = [r for r in records if r["source_split"] != "test"]
    for record in records:
        if record["source_split"] == "test":
            record["split"] = "test"

    n_splits = max(2, int(round(1.0 / val_fraction)))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    strata = [r["subtype"] for r in pool]
    groups = [r["patient_key"] for r in pool]
    _, val_idx = next(splitter.split(np.zeros(len(pool)), strata, groups))

    val_set = set(val_idx.tolist())
    for index, record in enumerate(pool):
        record["split"] = "val" if index in val_set else "train"


def check_patient_disjoint(records: list[dict]) -> None:
    """Raise if any patient key appears in more than one split."""
    keys: dict[str, set[str]] = defaultdict(set)
    for record in records:
        keys[record["split"]].add(record["patient_key"])
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = keys[a] & keys[b]
        if overlap:
            raise ValueError(
                f"{len(overlap)} patients shared by {a} and {b}: "
                f"{sorted(overlap)[:10]}"
            )


def summarize(records: list[dict]) -> None:
    """Log image, patient and class counts per split."""
    for split in ("train", "val", "test"):
        subset = [r for r in records if r["split"] == split]
        labels = Counter(r["label"] for r in subset)
        subtypes = Counter(r["subtype"] for r in subset)
        patients = len({r["patient_key"] for r in subset})
        positive = labels[1] / max(len(subset), 1)
        logger.info(
            "%-5s images=%4d patients=%4d normal=%4d pneumonia=%4d "
            "(bacteria=%d virus=%d) %%pneumonia=%.1f",
            split,
            len(subset),
            patients,
            labels[0],
            labels[1],
            subtypes["bacteria"],
            subtypes["virus"],
            100 * positive,
        )


def write_manifest(records: list[dict], path: str) -> None:
    """Write the manifest CSV."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(records)


def read_manifest(path: str) -> list[dict]:
    """Read the manifest CSV, restoring integer labels."""
    with open(path, newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    for record in records:
        record["label"] = int(record["label"])
    return records


def build_manifest(
    data_root: str, out_path: str, val_fraction: float = 0.15, seed: int = 42
) -> list[dict]:
    """Scan, deduplicate, split, verify and write the manifest."""
    records = remove_exact_duplicates(scan_dataset(data_root))
    assign_splits(records, val_fraction=val_fraction, seed=seed)
    check_patient_disjoint(records)
    write_manifest(records, out_path)
    summarize(records)
    logger.info("Manifest written to %s (sha256 %s)", out_path, file_sha256(out_path))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", default="chest_xray")
    parser.add_argument("--out", default="data/splits/manifest.csv")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="Fixed across training seeds so seed variance reflects training only.",
    )
    args = parser.parse_args()
    build_manifest(args.data_root, args.out, args.val_fraction, args.split_seed)


if __name__ == "__main__":
    main()
