"""ROC and precision-recall curves for Figures 4.3-4.6, from real test-set
predictions already saved by ``final_evaluation.py`` (seed-0 runs, the same
models every other number in Chapter 4 is drawn from).

Usage::

    python plot_curves.py
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

BLUE = "#2a78d6"   # same pair already used in training_curves.png, for visual
ORANGE = "#eb6834"  # consistency across every Chapter 4 figure
INK = "#2b2b29"
MUTED = "#6b6a65"
GRID = "#e4e3de"


def style_axis(ax, xlabel, ylabel, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)


def roc_figure(labels, probs, color, arch_name, out_path):
    fpr, tpr, _ = roc_curve(labels, probs)
    auc = roc_auc_score(labels, probs)
    fig, ax = plt.subplots(figsize=(5.2, 4.6), constrained_layout=True)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=":", label="Chance")
    ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{arch_name} (AUC = {auc:.3f})")
    ax.fill_between(fpr, tpr, alpha=0.08, color=color)
    style_axis(ax, "False positive rate (1 − specificity)", "True positive rate (sensitivity)",
              f"{arch_name} ROC curve, test set (n = 624)")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")
    fig.savefig(out_path, dpi=300, facecolor="white")
    fig.savefig(out_path.replace(".png", ".pdf"), facecolor="white")
    plt.close(fig)
    print(f"{arch_name} ROC AUC = {auc:.4f} -> {out_path}")


def pr_figure(labels, probs, color, arch_name, out_path):
    precision, recall, _ = precision_recall_curve(labels, probs)
    ap = average_precision_score(labels, probs)
    prevalence = float(np.mean(labels))
    fig, ax = plt.subplots(figsize=(5.2, 4.6), constrained_layout=True)
    ax.axhline(prevalence, color=MUTED, linewidth=1, linestyle=":",
              label=f"Chance (prevalence = {prevalence:.3f})")
    ax.plot(recall, precision, color=color, linewidth=2, label=f"{arch_name} (AP = {ap:.3f})")
    ax.fill_between(recall, precision, prevalence, alpha=0.08, color=color)
    style_axis(ax, "Recall (sensitivity)", "Precision",
              f"{arch_name} precision-recall curve, test set (n = 624)")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower left")
    fig.savefig(out_path, dpi=300, facecolor="white")
    fig.savefig(out_path.replace(".png", ".pdf"), facecolor="white")
    plt.close(fig)
    print(f"{arch_name} AUPRC = {ap:.4f} -> {out_path}")


def main() -> None:
    data = json.load(open("outputs/final_evaluation.json"))
    for arch, display_name, color, fig_roc, fig_pr in (
        ("resnet50", "ResNet50", BLUE, "outputs/figures/fig4_3_resnet50_roc.png", "outputs/figures/fig4_4_resnet50_pr.png"),
        ("densenet121", "DenseNet121", ORANGE, "outputs/figures/fig4_5_densenet121_roc.png", "outputs/figures/fig4_6_densenet121_pr.png"),
    ):
        run = next(r for r in data["by_architecture"][arch]["per_seed"] if r["seed"] == 0)
        labels = np.array(run["test_labels"])
        probs = np.array(run["test_probs"])
        roc_figure(labels, probs, color, display_name, fig_roc)
        pr_figure(labels, probs, color, display_name, fig_pr)


if __name__ == "__main__":
    import os
    os.makedirs("outputs/figures", exist_ok=True)
    main()
