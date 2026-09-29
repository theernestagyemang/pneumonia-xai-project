"""Final test-set evaluation, seed aggregation and statistical comparison.

For every completed run in ``outputs/runs``, selects an operating threshold
on validation (sensitivity >= 0.90), applies it unchanged to the untouched
624-image test set, and reports the full metric suite. Aggregates mean +/- SD
across seeds per architecture, then runs the head-to-head statistical
comparison (bootstrap CI on the AUROC difference, McNemar's test) between the
best-by-validation-AUROC seed of each architecture.

Usage::

    python final_evaluation.py
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np
from sklearn.metrics import confusion_matrix
from statsmodels.stats.contingency_tables import mcnemar

from src.data import prepare_cache
from src.engine import compute_metrics
from src.inference import load_trained_model, predict_records
from src.operating_point import threshold_for_sensitivity
from src.repro import seed_everything
from src.splits import read_manifest
from src.utils import get_device, get_logger

logger = get_logger()
CACHE_DIR = "data/cache_256"
MANIFEST = "data/splits/manifest.csv"


def evaluate_run(run_dir: str, records: dict, device) -> dict:
    ckpt = os.path.join(run_dir, "best.pt")
    if not os.path.exists(ckpt):
        return None
    model, meta = load_trained_model(ckpt, device)
    image_size = meta.get("image_size", 224)

    val_probs = predict_records(model, records["val"], CACHE_DIR, device, image_size)
    val_labels = np.array([r["label"] for r in records["val"]])
    operating = threshold_for_sensitivity(val_labels, val_probs, min_sensitivity=0.90)

    test_probs = predict_records(model, records["test"], CACHE_DIR, device, image_size)
    test_labels = np.array([r["label"] for r in records["test"]])
    metrics = compute_metrics(test_labels, test_probs, threshold=operating["threshold"])
    preds = (test_probs >= operating["threshold"]).astype(int)
    cm = confusion_matrix(test_labels, preds, labels=[0, 1])
    accuracy = float((preds == test_labels).mean())
    precision = float(cm[1, 1] / max(cm[1, 1] + cm[0, 1], 1))

    return {
        "run": os.path.basename(run_dir),
        "arch": meta["arch"],
        "seed": meta["seed"],
        "threshold": operating["threshold"],
        "val_sensitivity_at_threshold": operating["val_sensitivity"],
        "val_specificity_at_threshold": operating["val_specificity"],
        "accuracy": accuracy,
        "precision": precision,
        "f1": f1_from(metrics["sensitivity"], precision),
        **metrics,
        "confusion_matrix": cm.tolist(),  # [[TN, FP], [FN, TP]]
        "test_probs": test_probs.tolist(),
        "test_labels": test_labels.tolist(),
        "patient_ids": [r["patient_key"] for r in records["test"]],
    }


def aggregate(results: list[dict]) -> dict:
    keys = ["accuracy", "precision", "sensitivity", "specificity", "f1", "balanced_accuracy", "auroc", "auprc"]
    out = {}
    for k in keys:
        values = np.array([r[k] for r in results if k in r and not np.isnan(r[k])])
        out[k] = {"mean": float(values.mean()), "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                  "values": values.tolist()}
    return out


def f1_from(sens: float, prec: float) -> float:
    return 2 * prec * sens / (prec + sens) if (prec + sens) > 0 else 0.0


def bootstrap_auroc_diff(a: dict, b: dict, n_boot: int = 5000, seed: int = 0) -> dict:
    from sklearn.metrics import roc_auc_score

    labels = np.array(a["test_labels"])
    assert a["patient_ids"] == b["patient_ids"], "test sets must align by patient/image order"
    probs_a, probs_b = np.array(a["test_probs"]), np.array(b["test_probs"])
    patients = np.array(a["patient_ids"])
    unique_patients = np.unique(patients)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        chosen = rng.choice(unique_patients, size=len(unique_patients), replace=True)
        idx = np.concatenate([np.flatnonzero(patients == p) for p in chosen])
        if len(np.unique(labels[idx])) < 2:
            continue
        auc_a = roc_auc_score(labels[idx], probs_a[idx])
        auc_b = roc_auc_score(labels[idx], probs_b[idx])
        diffs.append(auc_a - auc_b)
    diffs = np.array(diffs)
    return {
        "point_estimate": float(roc_auc_score(labels, probs_a) - roc_auc_score(labels, probs_b)),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "n_boot_used": int(len(diffs)),
    }


def mcnemar_test(a: dict, b: dict) -> dict:
    labels = np.array(a["test_labels"])
    preds_a = (np.array(a["test_probs"]) >= a["threshold"]).astype(int)
    preds_b = (np.array(b["test_probs"]) >= b["threshold"]).astype(int)
    correct_a, correct_b = preds_a == labels, preds_b == labels
    both_right = int(np.sum(correct_a & correct_b))
    a_only = int(np.sum(correct_a & ~correct_b))
    b_only = int(np.sum(~correct_a & correct_b))
    both_wrong = int(np.sum(~correct_a & ~correct_b))
    table = [[both_right, a_only], [b_only, both_wrong]]
    result = mcnemar(table, exact=(a_only + b_only) < 25, correction=True)
    return {
        "table_both_right": both_right, "table_a_only_right": a_only,
        "table_b_only_right": b_only, "table_both_wrong": both_wrong,
        "discordant_pairs": a_only + b_only,
        "statistic": float(result.statistic), "p_value": float(result.pvalue),
    }


def main() -> None:
    seed_everything(0)
    device = get_device(None)
    manifest = read_manifest(MANIFEST)
    records = {split: [r for r in manifest if r["split"] == split] for split in ("val", "test")}
    prepare_cache(records["val"] + records["test"], CACHE_DIR, 256)

    run_dirs = sorted(glob.glob("outputs/runs/*_seed*"))
    per_run = []
    for run_dir in run_dirs:
        result = evaluate_run(run_dir, records, device)
        if result:
            per_run.append(result)
            logger.info("%s: acc=%.4f sens=%.4f spec=%.4f auroc=%.4f thr=%.4f",
                        result["run"], result["accuracy"], result["sensitivity"],
                        result["specificity"], result["auroc"], result["threshold"])

    by_arch = {}
    for arch in ("resnet50", "densenet121"):
        arch_runs = [r for r in per_run if r["arch"] == arch]
        by_arch[arch] = {"per_seed": arch_runs, "aggregate": aggregate(arch_runs)}

    # Primary (best-by-validation-AUROC) seed per architecture for head-to-head comparison.
    def best_seed(arch):
        summaries = {json.load(open(f"outputs/runs/{arch}_seed{s}/summary.json"))["seed"]:
                     json.load(open(f"outputs/runs/{arch}_seed{s}/summary.json"))["best_val_auroc"]
                     for s in (0, 1, 2)}
        best = max(summaries, key=summaries.get)
        return next(r for r in per_run if r["arch"] == arch and r["seed"] == best)

    primary_resnet, primary_dense = best_seed("resnet50"), best_seed("densenet121")
    comparison = {
        "primary_resnet50_seed": primary_resnet["seed"],
        "primary_densenet121_seed": primary_dense["seed"],
        "bootstrap_auroc_diff": bootstrap_auroc_diff(primary_resnet, primary_dense),
        "mcnemar": mcnemar_test(primary_resnet, primary_dense),
    }
    logger.info("Bootstrap AUROC diff (ResNet50 - DenseNet121): %s", comparison["bootstrap_auroc_diff"])
    logger.info("McNemar: %s", comparison["mcnemar"])

    output = {"by_architecture": by_arch, "comparison": comparison}
    with open("outputs/final_evaluation.json", "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    logger.info("Written to outputs/final_evaluation.json")


if __name__ == "__main__":
    main()
