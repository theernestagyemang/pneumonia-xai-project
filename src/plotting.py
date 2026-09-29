"""Training curve figure from a run's ``history.csv``.

Three panels share the epoch axis and each has one y axis: loss, AUROC and
learning rate. Train and validation are told apart by colour *and* line
style (solid / dashed), so the figure survives grayscale printing. The
head-only warm-up is shaded and the selected epoch is marked.

Standalone use::

    python -m src.plotting outputs/runs/resnet50_seed0/history.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

TRAIN_COLOR = "#2a78d6"
VAL_COLOR = "#eb6834"
INK = "#2b2b29"
MUTED_INK = "#6b6a65"
GRID = "#e4e3de"
SHADE = "#f1f0ec"


def read_history(csv_path: str) -> dict[str, list]:
    """Load ``history.csv`` into columns, converting numeric fields."""
    with open(csv_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    columns: dict[str, list] = {key: [] for key in rows[0]} if rows else {}
    for row in rows:
        for key, value in row.items():
            if key == "phase":
                columns[key].append(value)
            else:
                columns[key].append(float(value) if value not in ("", "nan") else math.nan)
    return columns


def _style_axis(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    ax.set_xlabel("Epoch", color=MUTED_INK, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED_INK, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED_INK, labelsize=8, length=0)


def _last_finite(x: list[float], y: list[float]) -> tuple[float, float] | None:
    for xi, yi in zip(reversed(x), reversed(y)):
        if not math.isnan(yi):
            return xi, yi
    return None


def _end_labels(ax, x: list[float], series: list[tuple[list[float], str]]) -> None:
    """Direct labels at line ends, pushed apart vertically when they would overlap."""
    points = [(p, text) for y, text in series if (p := _last_finite(x, y)) is not None]
    if not points:
        return
    low, high = ax.get_ylim()
    points.sort(key=lambda item: item[0][1])
    min_gap = 0.07 * (high - low)
    previous: float | None = None
    for (xi, yi), text in points:
        label_y = yi if previous is None else max(yi, previous + min_gap)
        previous = label_y
        ax.text(xi + 0.15, label_y, text, va="center", fontsize=8, color=INK)


def plot_training_curves(csv_path: str, out_path: str | None = None, title: str | None = None) -> str:
    """Render the training curves to PNG (300 dpi) and a vector PDF.

    Returns:
        The PNG path.
    """
    h = read_history(csv_path)
    epochs = h["epoch"]
    out_path = out_path or os.path.join(os.path.dirname(csv_path), "training_curves.png")
    best = [e for e, flag in zip(epochs, h["is_best"]) if flag == 1]
    best_epoch = best[-1] if best else None
    warmup = [e for e, p in zip(epochs, h["phase"]) if p == "warmup"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    panels = (
        ("Loss (class-weighted CE)", "Loss", "train_loss", "val_loss"),
        ("AUROC", "AUROC", "train_auroc", "val_auroc"),
    )
    for ax, (panel_title, ylabel, train_key, val_key) in zip(axes, panels):
        ax.plot(epochs, h[train_key], color=TRAIN_COLOR, linewidth=1.8, label="Train")
        ax.plot(epochs, h[val_key], color=VAL_COLOR, linewidth=1.8, linestyle="--", label="Validation")
        _style_axis(ax, panel_title, ylabel)
        _end_labels(ax, epochs, [(h[train_key], "Train"), (h[val_key], "Val")])

    lr_ax = axes[2]
    lr_ax.plot(epochs, h["lr_head"], color=INK, linewidth=1.6, label="Head")
    # The backbone LR is 0 while frozen; leave a gap rather than a drop to -inf.
    backbone_lr = [v if v > 0 else math.nan for v in h["lr_backbone"]]
    if any(not math.isnan(v) for v in backbone_lr):
        lr_ax.plot(epochs, backbone_lr, color=MUTED_INK, linewidth=1.6, linestyle="--", label="Backbone")
    lr_ax.set_yscale("log")
    _style_axis(lr_ax, "Learning rate", "LR (log scale)")
    lr_ax.legend(frameon=False, fontsize=8, labelcolor=INK)

    for ax in axes:
        if warmup:
            ax.axvspan(min(warmup) - 0.5, max(warmup) + 0.5, color=SHADE, zorder=0, linewidth=0)
        if best_epoch is not None:
            ax.axvline(best_epoch, color=MUTED_INK, linewidth=1, linestyle=":")
        ax.set_xlim(min(epochs) - 0.5, max(epochs) + 1.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper right")
    if warmup:
        axes[0].annotate("head-only\nwarm-up", (sum(warmup) / len(warmup), 0.02),
                         xycoords=("data", "axes fraction"), ha="center", va="bottom",
                         fontsize=7, color=MUTED_INK)
    if best_epoch is not None:
        axes[1].annotate(f"selected (epoch {int(best_epoch)})", (best_epoch, 0.02),
                         xycoords=("data", "axes fraction"), xytext=(4, 0),
                         textcoords="offset points", fontsize=7, color=MUTED_INK)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)

    fig.savefig(out_path, dpi=300, facecolor="white")
    fig.savefig(os.path.splitext(out_path)[0] + ".pdf", facecolor="white")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot training curves from history.csv")
    parser.add_argument("history_csv")
    parser.add_argument("--out", default=None)
    parser.add_argument("--title", default=None)
    args = parser.parse_args()
    print(plot_training_curves(args.history_csv, args.out, args.title))


if __name__ == "__main__":
    main()
