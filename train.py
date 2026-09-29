"""Train one architecture with one seed on the patient grouped split.

Only the train and validation splits are loaded here; the test set is never
touched during training or model selection.

Examples::

    # Main model
    python train.py --arch resnet50 --seed 0

    # Baseline, identical loop and hyperparameters
    python train.py --arch densenet121 --seed 0

    # 8 GB Apple Silicon: same effective batch of 32, lower memory
    python train.py --arch densenet121 --seed 0 --batch-size 16 --accum-steps 2

    # Quick check that everything runs (a few batches per epoch)
    python train.py --arch resnet50 --run-name smoke --max-batches 3 \\
        --warmup-epochs 1 --finetune-epochs 2 --overwrite

    # Continue an interrupted run
    python train.py --arch resnet50 --seed 0 --resume
"""

from __future__ import annotations

import argparse
import json
import os

from src.architectures import ARCHITECTURES, HEAD_ONLY, build_model
from src.data import build_train_val_loaders, prepare_cache
from src.engine import FitConfig, PhaseConfig, fit
from src.plotting import plot_training_curves
from src.repro import environment_info, seed_everything
from src.splits import build_manifest, file_sha256, read_manifest
from src.utils import get_device, get_logger

logger = get_logger()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train a pneumonia classifier (patient-grouped split).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Run identity.
    p.add_argument("--arch", choices=sorted(ARCHITECTURES), default="resnet50")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--runs-dir", default="outputs/runs")
    p.add_argument("--run-name", default=None, help="Defaults to <arch>_seed<seed>.")
    p.add_argument("--overwrite", action="store_true", help="Replace an existing run directory's history.")
    p.add_argument("--resume", action="store_true", help="Continue from <run>/last.pt.")
    p.add_argument("--device", default=None, help="cuda, mps or cpu (auto if omitted).")
    p.add_argument("--no-deterministic", action="store_true")

    # Data.
    p.add_argument("--data-root", default="chest_xray")
    p.add_argument("--manifest", default="data/splits/manifest.csv")
    p.add_argument("--rebuild-manifest", action="store_true")
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--cache-dir", default="data/cache_256")
    p.add_argument("--cache-size", type=int, default=256)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--hflip", action="store_true", help="Enable horizontal flips (ablation).")
    p.add_argument("--no-augmentation", action="store_true",
                   help="Disable train-split augmentation (crop/affine/jitter), keeping only the deterministic resize (ablation).")
    # COMPUTE: lower --batch-size and raise --accum-steps together to keep the
    # effective batch (batch_size * accum_steps) identical across machines.
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--accum-steps", type=int, default=1)
    # COMPUTE: roughly the number of performance cores; 0 is easiest to debug.
    p.add_argument("--num-workers", type=int, default=4)

    # Model.
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--resnet-weights", choices=["IMAGENET1K_V1", "IMAGENET1K_V2"], default="IMAGENET1K_V1")
    p.add_argument("--dropout", type=float, default=0.2)

    # Optimisation.
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--warmup-lr", type=float, default=1e-3)
    p.add_argument("--finetune-epochs", type=int, default=30)
    p.add_argument(
        "--unfreeze-from", type=int, default=2, choices=range(0, HEAD_ONLY + 1),
        help="0=all stages ... 2=layer2 onward ... 4=layer4 only, 5=head only.",
    )
    p.add_argument("--head-lr", type=float, default=3e-4)
    p.add_argument("--backbone-lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--no-class-weights", action="store_true")
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--min-delta", type=float, default=1e-4)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--amp", action="store_true", help="float16 mixed precision (CUDA only).")

    # Logging and debugging.
    p.add_argument("--tensorboard", action="store_true")
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--max-batches", type=int, default=None, help="Limit training batches per epoch (smoke tests).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.tensorboard:
        try:
            import torch.utils.tensorboard  # noqa: F401
        except ImportError:
            raise SystemExit("--tensorboard needs the tensorboard package: pip install tensorboard")
    run_name = args.run_name or f"{args.arch}_seed{args.seed}"
    run_dir = os.path.join(args.runs_dir, run_name)

    if os.path.exists(os.path.join(run_dir, "history.csv")) and not (args.resume or args.overwrite):
        raise SystemExit(f"{run_dir} already has a history; pass --resume or --overwrite.")
    if args.resume and not os.path.exists(os.path.join(run_dir, "last.pt")):
        raise SystemExit(f"--resume given but {run_dir}/last.pt does not exist.")
    os.makedirs(run_dir, exist_ok=True)

    seed_everything(args.seed, deterministic=not args.no_deterministic)
    device = get_device(args.device)
    logger.info("Run %s on %s", run_name, device)

    # Data: the manifest is built once and shared by every run and seed.
    if args.rebuild_manifest or not os.path.exists(args.manifest):
        build_manifest(args.data_root, args.manifest, args.val_fraction, args.split_seed)
    records = read_manifest(args.manifest)
    train_val = [r for r in records if r["split"] in ("train", "val")]
    prepare_cache(train_val, args.cache_dir, args.cache_size)

    data = build_train_val_loaders(
        records, args.cache_dir, args.batch_size, args.num_workers, args.seed, device,
        image_size=args.image_size, hflip=args.hflip, augment=not args.no_augmentation,
    )
    class_weights = data.class_weights
    if args.no_class_weights:
        class_weights = class_weights.new_ones(class_weights.shape)
    logger.info("Train %s | Val %s | class weights %s", data.train_class_counts,
                data.val_class_counts, [round(float(w), 4) for w in class_weights])

    model = build_model(
        args.arch, pretrained=not args.no_pretrained,
        resnet_weights=args.resnet_weights, dropout=args.dropout,
    )

    phases = []
    if args.warmup_epochs > 0:
        phases.append(PhaseConfig("warmup", args.warmup_epochs, HEAD_ONLY,
                                  args.warmup_lr, 0.0, cosine=False, early_stopping=False))
    phases.append(PhaseConfig("finetune", args.finetune_epochs, args.unfreeze_from,
                              args.head_lr, args.backbone_lr, cosine=True, early_stopping=True))
    config = FitConfig(
        seed=args.seed, phases=phases, weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing, patience=args.patience,
        min_delta=args.min_delta, accum_steps=args.accum_steps,
        grad_clip_norm=args.grad_clip_norm, amp=args.amp, max_batches=args.max_batches,
        tensorboard=args.tensorboard, show_progress=not args.no_progress,
    )

    metadata = {
        "run_name": run_name,
        "arch": args.arch,
        "seed": args.seed,
        "class_names": ["NORMAL", "PNEUMONIA"],
        "image_size": args.image_size,
        "manifest_sha256": file_sha256(args.manifest),
        "args": vars(args),
    }
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    with open(os.path.join(run_dir, "environment.json"), "w", encoding="utf-8") as handle:
        json.dump(environment_info(device), handle, indent=2)

    summary = fit(
        model, ARCHITECTURES[args.arch], data.train_loader, data.val_loader,
        class_weights, device, config, run_dir, metadata, resume=args.resume,
    )
    figure = plot_training_curves(
        os.path.join(run_dir, "history.csv"),
        title=f"{args.arch} (seed {args.seed})",
    )
    logger.info(
        "Done. Best epoch %s, val AUROC %.4f. Checkpoint %s, curves %s",
        summary["best_epoch"], summary["best_val_auroc"], os.path.join(run_dir, "best.pt"), figure,
    )


if __name__ == "__main__":
    # The guard is required: macOS DataLoader workers use 'spawn' and
    # re-import this module.
    main()
