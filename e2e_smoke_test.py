"""End-to-end smoke test of every entry point in the pipeline.

Runs short versions of each stage on the real Kermany data and on a
synthetic RSNA-format DICOM dataset, then checks the outputs (files, row
counts, shapes, invariants), not only exit codes. It proves the code runs
and is wired together correctly; it does not train a useful model.

    python e2e_smoke_test.py                  # temporary work dir, removed on success
    python e2e_smoke_test.py --keep --work-dir /tmp/e2e

Takes roughly 15-25 minutes on an 8 GB Apple M3. Uses small batches so it
fits in memory; close other heavy applications first.

Stages
------
 1 compile              every module byte-compiles
 2 manifest             split rebuild is reproducible (same SHA-256), counts, no patient overlap
 3 verify_gradcam       hand-written Grad-CAM matches autograd, closed form and pytorch-grad-cam
 4 tensorboard_guard    --tensorboard fails fast with a clear message when not installed
 5 train_resnet50       MPS/CUDA, 2 DataLoader workers, gradient accumulation, hflip
 6 train_densenet121    baseline through the identical loop
 7 rsna_prepare         DICOM -> PNG (MONOCHROME1 inversion, view tags), box rescaling, exclusions
 8 determinism_resume   CPU: two identical runs match exactly; a killed and resumed run matches too
 9 run_comparison       2 architectures x 3 seeds, re-run skips finished runs, summary table
10 plotting_cli         standalone training-curve rendering
11 audit_default        TP/FP/FN audit on the ResNet50 checkpoint
12 audit_variants       TN, confident sampling, explain pneumonia, layer3.5, val split, fixed threshold
13 audit_densenet       audit on the DenseNet121 checkpoint
14 verify_checkpoint    Grad-CAM checks on a trained checkpoint
15 localization         RSNA pointing game / energy / IoU with a model trained on the RSNA manifest
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import py_compile
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
RESULTS: list[tuple[str, str, float, str]] = []
FAILED: set[str] = set()


# --------------------------------------------------------------------------
# Harness
# --------------------------------------------------------------------------


def stage(name: str, depends: tuple[str, ...] = ()):
    """Decorator: run a stage, record PASS / FAIL / SKIP, never abort the suite."""

    def wrap(fn):
        def run(ctx):
            missing = [d for d in depends if d in FAILED or d not in ctx["done"]]
            if missing:
                RESULTS.append((name, "SKIP", 0.0, f"needs {', '.join(missing)}"))
                FAILED.add(name)
                print(f"SKIP  {name} (needs {', '.join(missing)})", flush=True)
                return
            print(f"....  {name}", flush=True)
            start = time.time()
            try:
                detail = fn(ctx) or ""
                ctx["done"].add(name)
                RESULTS.append((name, "PASS", time.time() - start, detail))
                print(f"PASS  {name} ({time.time() - start:.0f}s) {detail}", flush=True)
            except Exception as error:  # noqa: BLE001 - report and continue
                FAILED.add(name)
                message = str(error).strip().splitlines()[-1] if str(error).strip() else type(error).__name__
                RESULTS.append((name, "FAIL", time.time() - start, message))
                print(f"FAIL  {name}: {error}\n{traceback.format_exc(limit=2)}", flush=True)

        run.stage_name = name
        return run

    return wrap


def sh(ctx, args: list[str], log: str, expect_ok: bool = True, env: dict | None = None,
       timeout: int = 3600) -> str:
    """Run a command from the project root, log its output, return it."""
    full_env = {**os.environ, **(env or {})}
    proc = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, env=full_env, timeout=timeout)
    output = proc.stdout + proc.stderr
    with open(os.path.join(ctx["logs"], f"{log}.log"), "w", encoding="utf-8") as handle:
        handle.write(" ".join(args) + "\n\n" + output)
    if expect_ok and proc.returncode != 0:
        tail = "\n".join(output.strip().splitlines()[-15:])
        raise AssertionError(f"exit {proc.returncode} ({log}.log):\n{tail}")
    ctx.setdefault("returncodes", {})[log] = proc.returncode
    return output


def read_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def check_run_dir(run_dir: str, expected_epochs: int) -> list[dict]:
    """Assert a training run produced every artifact and a consistent history."""
    for name in ("best.pt", "last.pt", "history.csv", "summary.json", "config.json",
                 "environment.json", "training_curves.png", "training_curves.pdf"):
        expect(os.path.exists(os.path.join(run_dir, name)), f"missing {name} in {run_dir}")
    history = read_csv(os.path.join(run_dir, "history.csv"))
    epochs = [int(r["epoch"]) for r in history]
    expect(epochs == list(range(1, expected_epochs + 1)), f"history epochs {epochs}, expected 1..{expected_epochs}")
    expect(any(r["is_best"] == "1" for r in history), "no epoch marked best")
    summary = json.load(open(os.path.join(run_dir, "summary.json")))
    expect(summary["epochs_run"] == expected_epochs, f"summary epochs_run {summary['epochs_run']}")
    return history


SMALL_TRAIN = ["--warmup-epochs", "1", "--finetune-epochs", "2", "--batch-size", "8",
               "--no-progress", "--overwrite"]


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------


@stage("compile")
def s_compile(ctx):
    files = [os.path.join("src", f) for f in os.listdir(os.path.join(ROOT, "src")) if f.endswith(".py")]
    files += ["train.py", "summarize_runs.py", "gradcam_audit.py", "evaluate_localization.py",
              "verify_gradcam.py", "e2e_smoke_test.py"]
    for f in files:
        py_compile.compile(os.path.join(ROOT, f), doraise=True)
    return f"{len(files)} files"


@stage("manifest")
def s_manifest(ctx):
    sys.path.insert(0, ROOT)
    from src.splits import check_patient_disjoint, file_sha256, read_manifest

    out = os.path.join(ctx["work"], "manifest.csv")
    sh(ctx, [PY, "-m", "src.splits", "--data-root", "chest_xray", "--out", out], "manifest")
    records = read_manifest(out)
    counts = {s: sum(r["split"] == s for r in records) for s in ("train", "val", "test")}
    expect(counts == {"train": 4462, "val": 744, "test": 624}, f"split counts {counts}")
    check_patient_disjoint(records)
    project_manifest = os.path.join(ROOT, "data", "splits", "manifest.csv")
    if os.path.exists(project_manifest):
        expect(file_sha256(out) == file_sha256(project_manifest), "rebuilt manifest differs from data/splits/manifest.csv")
    return f"{counts}, sha256 reproducible"


@stage("verify_gradcam")
def s_verify(ctx):
    output = sh(ctx, [PY, "verify_gradcam.py"], "verify_gradcam")
    expect("FAIL" not in output, "a verification check failed")
    return f"{output.count('PASS')} checks"


@stage("tensorboard_guard")
def s_tensorboard(ctx):
    try:
        import tensorboard  # noqa: F401
        return "tensorboard installed; guard not exercised"
    except ImportError:
        pass
    output = sh(ctx, [PY, "train.py", "--run-name", "tb", "--runs-dir", ctx["runs"], "--tensorboard"],
                "tensorboard_guard", expect_ok=False)
    expect(ctx["returncodes"]["tensorboard_guard"] != 0, "expected a non-zero exit")
    expect("pip install tensorboard" in output, "missing install hint")
    expect(not os.path.exists(os.path.join(ctx["runs"], "tb", "config.json")), "run started before failing")
    return "clear error, nothing written"


@stage("train_resnet50", depends=("compile",))
def s_train_resnet(ctx):
    run = os.path.join(ctx["runs"], "resnet50_kermany")
    sh(ctx, [PY, "train.py", "--arch", "resnet50", "--run-name", "resnet50_kermany", "--runs-dir", ctx["runs"],
             "--max-batches", "4", "--num-workers", "2", "--accum-steps", "2", "--hflip", *SMALL_TRAIN],
       "train_resnet50")
    history = check_run_dir(run, expected_epochs=3)
    expect([r["phase"] for r in history] == ["warmup", "finetune", "finetune"], "phase sequence")
    expect(float(history[0]["lr_backbone"]) == 0.0 and float(history[1]["lr_backbone"]) > 0, "backbone LR by phase")
    config = json.load(open(os.path.join(run, "config.json")))
    expect(config["args"]["accum_steps"] == 2 and config["args"]["hflip"], "args not recorded")
    ctx["resnet_ckpt"] = os.path.join(run, "best.pt")
    return f"device {json.load(open(os.path.join(run, 'environment.json')))['device']}, val AUROC {history[-1]['val_auroc'][:6]}"


@stage("train_densenet121", depends=("compile",))
def s_train_densenet(ctx):
    run = os.path.join(ctx["runs"], "densenet121_kermany")
    sh(ctx, [PY, "train.py", "--arch", "densenet121", "--run-name", "densenet121_kermany",
             "--runs-dir", ctx["runs"], "--max-batches", "4", "--num-workers", "0", *SMALL_TRAIN],
       "train_densenet121")
    check_run_dir(run, expected_epochs=3)
    ctx["densenet_ckpt"] = os.path.join(run, "best.pt")


def write_dicom(path: str, pixels: np.ndarray, photometric: str, view: str) -> None:
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "CR"
    ds.ViewPosition = view
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.PixelData = pixels.astype(np.uint8).tobytes()
    ds.save_as(path, enforce_file_format=True)


@stage("rsna_prepare", depends=("compile",))
def s_rsna(ctx):
    rsna = os.path.join(ctx["work"], "rsna")
    os.makedirs(os.path.join(rsna, "stage_2_train_images"), exist_ok=True)
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:1024, 0:1024]
    labels = [["patientId", "x", "y", "width", "height", "Target"]]
    classes = [["patientId", "class"]]
    expected = {}
    for i in range(96):
        pid = f"{i:04d}e2e-0000-0000-0000-000000000000"
        image = 70 + 60 * np.exp(-((xx - 512) ** 2 + (yy - 512) ** 2) / (2 * 300.0 ** 2))
        if i < 44:
            cls, boxes = "Lung Opacity", [(float(rng.integers(150, 600)), float(rng.integers(200, 600)), 200.0, 240.0)]
            if i % 4 == 0:
                boxes.append((660.0, 300.0, 180.0, 200.0))
            for x, y, w, h in boxes:
                image[int(y):int(y + h), int(x):int(x + w)] += 100
                labels.append([pid, x, y, w, h, 1])
        elif i < 88:
            cls, boxes = "Normal", []
            labels.append([pid, "", "", "", "", 0])
        else:
            cls, boxes = "No Lung Opacity / Not Normal", []
            labels.append([pid, "", "", "", "", 0])
        classes.append([pid, cls])
        image = np.clip(image, 0, 255)
        photometric = "MONOCHROME1" if i % 5 == 0 else "MONOCHROME2"
        stored = 255 - image if photometric == "MONOCHROME1" else image
        view = "AP" if i % 2 else "PA"
        write_dicom(os.path.join(rsna, "stage_2_train_images", f"{pid}.dcm"), stored, photometric, view)
        expected[pid] = (cls, view, boxes, photometric)
    for name, rows in (("stage_2_train_labels.csv", labels), ("stage_2_detailed_class_info.csv", classes)):
        with open(os.path.join(rsna, name), "w", newline="") as handle:
            csv.writer(handle).writerows(rows)

    manifest = os.path.join(ctx["work"], "rsna_manifest.csv")
    boxes_path = os.path.join(ctx["work"], "rsna_boxes.json")
    sh(ctx, [PY, "-m", "src.rsna", "--rsna-dir", rsna, "--png-dir", os.path.join(ctx["work"], "rsna_png"),
             "--png-size", "512", "--manifest", manifest, "--boxes", boxes_path], "rsna_prepare")

    from PIL import Image

    records = read_csv(manifest)
    expect(len(records) == 88, f"{len(records)} records; 'Not Normal' must be excluded")
    expect({r["split"] for r in records} == {"train", "val", "test"}, "missing a split")
    box_file = json.load(open(boxes_path))
    expect(box_file["image_size"] == 512, "boxes not on the PNG grid")
    inverted_checked = 0
    for record in records:
        cls, view, boxes, photometric = expected[record["patient_key"]]
        expect(record["view"] == view, f"view {record['view']} != {view}")
        expect(int(record["label"]) == int(cls == "Lung Opacity"), "label mismatch")
        if boxes:
            got = box_file["boxes"][record["patient_key"]]
            expect(np.allclose(got, np.array(boxes) / 2), f"boxes not rescaled: {got} vs {boxes}")
            png = np.asarray(Image.open(record["path"]), dtype=float)
            x, y, w, h = (int(v / 2) for v in boxes[0])
            inside, outside = png[y:y + h, x:x + w].mean(), png[:40, :40].mean()
            expect(inside > outside + 40, f"{photometric}: opacity not brighter than background ({inside:.0f} vs {outside:.0f})")
            inverted_checked += photometric == "MONOCHROME1"
    expect(inverted_checked > 0, "no MONOCHROME1 positive case checked")
    ctx["rsna_manifest"], ctx["rsna_boxes"] = manifest, boxes_path
    return f"88 records, {inverted_checked} MONOCHROME1 opacities correctly oriented"


def _cpu_run(ctx, name: str, extra: list[str] | None = None) -> list[str]:
    return [PY, "train.py", "--arch", "resnet50", "--run-name", name, "--runs-dir", ctx["runs"],
            "--manifest", ctx["rsna_manifest"], "--cache-dir", ctx["cache"], "--device", "cpu",
            "--num-workers", "0", "--batch-size", "8", "--warmup-epochs", "1", "--finetune-epochs", "3",
            "--no-progress", *(extra or [])]


@stage("determinism_resume", depends=("rsna_prepare",))
def s_determinism(ctx):
    compare = ("train_loss", "train_auroc", "val_loss", "val_auroc", "val_auprc", "lr_head", "lr_backbone", "is_best")

    def history(name):
        return [{k: r[k] for k in ("epoch", *compare)} for r in read_csv(os.path.join(ctx["runs"], name, "history.csv"))]

    sh(ctx, _cpu_run(ctx, "cpu_a", ["--overwrite"]), "determinism_a")
    sh(ctx, _cpu_run(ctx, "cpu_b", ["--overwrite"]), "determinism_b")
    expect(history("cpu_a") == history("cpu_b"), "two identical CPU runs differ")

    # Interrupt a third run after it has logged two epochs, then resume it.
    log = open(os.path.join(ctx["logs"], "determinism_killed.log"), "w")
    proc = subprocess.Popen(_cpu_run(ctx, "cpu_resume", ["--overwrite"]), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    history_path = os.path.join(ctx["runs"], "cpu_resume", "history.csv")
    deadline = time.time() + 1800
    while time.time() < deadline and proc.poll() is None:
        if os.path.exists(history_path) and len(read_csv(history_path)) >= 2:
            proc.send_signal(signal.SIGKILL)
            break
        time.sleep(0.05)
    proc.wait()
    log.close()
    expect(proc.returncode == -signal.SIGKILL, "run finished before it could be interrupted")
    rows_at_kill = len(read_csv(history_path))
    sh(ctx, _cpu_run(ctx, "cpu_resume", ["--resume"]), "determinism_resumed")
    check_run_dir(os.path.join(ctx["runs"], "cpu_resume"), expected_epochs=4)
    expect(history("cpu_resume") == history("cpu_a"), "resumed run differs from the uninterrupted run")
    ctx["rsna_ckpt"] = os.path.join(ctx["runs"], "cpu_a", "best.pt")
    return f"bit-identical repeat; killed after {rows_at_kill} logged epochs, resumed run bit-identical"


@stage("run_comparison", depends=("rsna_prepare",))
def s_comparison(ctx):
    runs = os.path.join(ctx["work"], "comparison_runs")
    args = ["bash", "run_comparison.sh", "--manifest", ctx["rsna_manifest"], "--cache-dir", ctx["cache"],
            "--device", "cpu", "--num-workers", "0", "--batch-size", "8", "--warmup-epochs", "1",
            "--finetune-epochs", "1", "--no-progress"]
    env = {"PY": PY, "RUNS_DIR": runs}
    output = sh(ctx, args, "run_comparison_first", env=env)
    for arch in ("resnet50", "densenet121"):
        for seed in (0, 1, 2):
            check_run_dir(os.path.join(runs, f"{arch}_seed{seed}"), expected_epochs=2)
        expect(any(line.startswith(arch) and line.split()[1] == "3" for line in output.splitlines()),
               f"summary table lacks {arch} with n=3")
    output = sh(ctx, args, "run_comparison_second", env=env)
    expect(output.count("Skipping finished run") == 6, "second invocation did not skip finished runs")
    ctx["comparison_runs"] = runs
    return "6 runs, summary n=3 per arch, re-run skipped all"


@stage("plotting_cli", depends=("train_resnet50",))
def s_plotting(ctx):
    out = os.path.join(ctx["work"], "curves_cli.png")
    sh(ctx, [PY, "-m", "src.plotting", os.path.join(ctx["runs"], "resnet50_kermany", "history.csv"),
             "--out", out, "--title", "e2e"], "plotting_cli")
    expect(os.path.getsize(out) > 10_000 and os.path.exists(out.replace(".png", ".pdf")), "figure not written")


def check_audit(out_dir: str, per_category: int, categories: tuple[str, ...], n_cases: int, grid: int) -> dict:
    predictions = read_csv(os.path.join(out_dir, "predictions.csv"))
    expect(len(predictions) == n_cases, f"{len(predictions)} predictions, expected {n_cases}")
    summary = json.load(open(os.path.join(out_dir, "audit_summary.json")))
    expect(sum(summary["counts"].values()) == n_cases, "category counts do not sum to cases")
    cams = np.load(os.path.join(out_dir, "cams.npz"))
    for category in categories:
        expected = min(per_category, summary["counts"][category])
        figures = [f for f in os.listdir(os.path.join(out_dir, category))] if expected else []
        expect(len(figures) == expected, f"{category}: {len(figures)} figures, expected {expected}")
        keys = [k for k in cams.files if k.startswith(category + "/")]
        expect(len(keys) == expected, f"{category}: {len(keys)} stored maps")
        expect(all(cams[k].shape == (grid, grid) for k in keys), f"{category}: map shape not {grid}x{grid}")
        if expected:
            expect(os.path.exists(os.path.join(out_dir, f"contact_sheet_{category}.png")), "contact sheet missing")
    return summary


@stage("audit_default", depends=("train_resnet50",))
def s_audit(ctx):
    out = os.path.join(ctx["work"], "audit_default")
    sh(ctx, [PY, "gradcam_audit.py", "--checkpoint", ctx["resnet_ckpt"], "--per-category", "2",
             "--out-dir", out], "audit_default")
    summary = check_audit(out, 2, ("TP", "FP", "FN"), 624, 7)
    op = summary["operating_point"]
    expect(op["val_sensitivity"] >= 0.90, "threshold rule violated on validation")
    return f"threshold {op['threshold']:.3f}, counts {summary['counts']}"


@stage("audit_variants", depends=("train_resnet50",))
def s_audit_variants(ctx):
    out = os.path.join(ctx["work"], "audit_variants")
    sh(ctx, [PY, "gradcam_audit.py", "--checkpoint", ctx["resnet_ckpt"], "--per-category", "2",
             "--categories", "TP", "FP", "FN", "TN", "--sampling", "confident", "--explain", "pneumonia",
             "--score", "logit", "--layer", "layer3.5", "--split", "val", "--threshold", "0.5",
             "--out-dir", out], "audit_variants")
    summary = check_audit(out, 2, ("TP", "FP", "FN", "TN"), 744, 14)
    expect(summary["layer"] == "layer3.5" and summary["operating_point"]["threshold"] == 0.5, "options not applied")
    predictions = read_csv(os.path.join(out, "predictions.csv"))
    for category in ("TP", "FP", "FN", "TN"):
        cases = [r for r in predictions if r["category"] == category]
        # Confident sampling: positive calls with the highest probability,
        # negative calls with the lowest.
        cases.sort(key=lambda r: float(r["prob_pneumonia"]), reverse=category in ("TP", "FP"))
        expected = {r["path"] for r in cases[:2]}
        expect(set(summary["sampled"][category]) == expected, f"confident sampling picked wrong {category} cases")
    return "14x14 maps from layer3.5, 4 categories"


@stage("audit_densenet", depends=("train_densenet121",))
def s_audit_densenet(ctx):
    out = os.path.join(ctx["work"], "audit_densenet")
    sh(ctx, [PY, "gradcam_audit.py", "--checkpoint", ctx["densenet_ckpt"], "--per-category", "2",
             "--out-dir", out], "audit_densenet")
    summary = check_audit(out, 2, ("TP", "FP", "FN"), 624, 7)
    expect(summary["layer"] == "relu", "DenseNet should use the exposed final ReLU")


@stage("verify_checkpoint", depends=("train_resnet50",))
def s_verify_ckpt(ctx):
    output = sh(ctx, [PY, "verify_gradcam.py", "--checkpoint", ctx["resnet_ckpt"]], "verify_checkpoint")
    expect("FAIL" not in output, "a verification check failed on the trained checkpoint")
    return f"{output.count('PASS')} checks"


@stage("localization", depends=("determinism_resume",))
def s_localization(ctx):
    out = os.path.join(ctx["work"], "localization")
    output = sh(ctx, [PY, "evaluate_localization.py", "--checkpoint", ctx["rsna_ckpt"],
                      "--manifest", ctx["rsna_manifest"], "--boxes", ctx["rsna_boxes"],
                      "--cache-dir", ctx["cache"], "--figures", "3", "--n-boot", "200",
                      "--out-dir", out], "localization")
    expect("NOT trained" not in output, "domain warning fired for a model trained on this manifest")
    positives = [r for r in read_csv(ctx["rsna_manifest"]) if r["split"] == "test" and r["label"] == "1"]
    rows = read_csv(os.path.join(out, "per_image.csv"))
    expect(len(rows) == len(positives), f"{len(rows)} scored, {len(positives)} test positives")
    summary = json.load(open(os.path.join(out, "summary.json")))
    overall = summary["all_positives"]
    expect(overall["pointing_accuracy"]["n"] == len(positives), "summary n mismatch")
    for key in ("pointing_chance", "energy_inside", "iou@0.5"):
        value = overall[key]["mean"]
        expect(0.0 <= value <= 1.0, f"{key} out of range: {value}")
    expect(len(os.listdir(os.path.join(out, "figures"))) == min(3, len(positives)), "figure count")
    return (f"{len(positives)} positives, pointing {overall['pointing_accuracy']['mean']:.2f} "
            f"(chance {overall['pointing_chance']['mean']:.2f})")


# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--keep", action="store_true", help="Keep the work directory even on success.")
    args = parser.parse_args()

    work = args.work_dir or tempfile.mkdtemp(prefix="pneumonia_e2e_")
    ctx = {"work": work, "runs": os.path.join(work, "runs"), "logs": os.path.join(work, "logs"),
           "cache": os.path.join(work, "cache"), "done": set()}
    for key in ("runs", "logs", "cache"):
        os.makedirs(ctx[key], exist_ok=True)
    print(f"Work directory: {work}\nPython: {PY}", flush=True)

    stages = [s_compile, s_manifest, s_verify, s_tensorboard, s_train_resnet, s_train_densenet, s_rsna,
              s_determinism, s_comparison, s_plotting, s_audit, s_audit_variants, s_audit_densenet,
              s_verify_ckpt, s_localization]
    start = time.time()
    for run in stages:
        run(ctx)

    print("\n" + "=" * 100)
    width = max(len(name) for name, *_ in RESULTS)
    for name, status, seconds, detail in RESULTS:
        print(f"{status:<5} {name:<{width}} {seconds:6.0f}s  {detail}")
    passed = sum(status == "PASS" for _, status, *_ in RESULTS)
    print(f"{passed}/{len(RESULTS)} stages passed in {(time.time() - start) / 60:.1f} min. Logs: {ctx['logs']}")

    if passed == len(RESULTS) and not args.keep and not args.work_dir:
        shutil.rmtree(work, ignore_errors=True)
    sys.exit(0 if passed == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
