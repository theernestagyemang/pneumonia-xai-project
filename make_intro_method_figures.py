"""Figures 1.1 (example chest X-rays), 3.1 (pipeline flow) and 3.2 (ResNet50 architecture)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from PIL import Image

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#2b2b29", "#6b6a65", "#e4e3de"
LBLUE, LORANGE, LGRAY = "#dbe8f8", "#fbe3d9", "#efeeea"
OUT = "outputs/figures"
os.makedirs(OUT, exist_ok=True)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.1)
    fig.savefig(f"{OUT}/{name}.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print("wrote", name, Image.open(f"{OUT}/{name}.png").size)


def box(ax, x, y, w, h, text, fc=LGRAY, ec=MUTED, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.3)


def arrow(ax, p, q, color=MUTED, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=13, lw=1.5, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))


# ---------------------------------------------------------------- Figure 1.1
def fig_1_1():
    pairs = [("chest_xray/test/NORMAL/IM-0001-0001.jpeg", "Normal"),
             ("chest_xray/test/PNEUMONIA/person100_bacteria_475.jpeg", "Bacterial pneumonia")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9), constrained_layout=True)
    for ax, (path, title) in zip(axes, pairs):
        ax.imshow(Image.open(path).convert("L"), cmap="gray")
        ax.set_title(title, fontsize=11, color=INK, pad=6)
        ax.axis("off")
    save(fig, "fig1_1_example_cxr")


# ---------------------------------------------------------------- Figure 3.1
def fig_3_1():
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    W, H = 4.2, 1.35
    L, R = 0.4, 5.4
    rows = [8.3, 6.15, 4.0, 1.85]
    steps = [
        ("1  Dataset", "Kermany et al. (2018)\npaediatric chest X-rays\n(Normal vs Pneumonia)", LGRAY, MUTED),
        ("2  Leakage control", "Parse patient ID from filename,\nremove exact duplicates\nfrom train/validation pool", LORANGE, ORANGE),
        ("3  Patient-grouped split", "StratifiedGroupKFold: no patient\nin both train and validation;\nofficial test set kept untouched", LORANGE, ORANGE),
        ("4  Preprocessing", "Resize 224 x 224, greyscale to 3\nchannels, ImageNet normalisation;\naugmentation on train only", LGRAY, MUTED),
        ("5  Two-phase training", "Warm-up: head only, backbone frozen\nFine-tune: unfreeze from stage 2,\nclass-weighted loss, cosine LR", LBLUE, BLUE),
        ("6  Model selection", "Keep epoch with best validation\nAUROC; pick decision threshold\non validation data only", LBLUE, BLUE),
        ("7  Test evaluation", "AUROC, sensitivity, specificity;\nbootstrap CI and McNemar's test\nagainst DenseNet121 baseline", LBLUE, BLUE),
        ("8  Grad-CAM audit", "Heatmaps for TP, FP and FN;\nborder-attention check against\nthe Right for the Right Reasons test", LORANGE, ORANGE),
    ]
    pos = []
    for i, (t, body, fc, ec) in enumerate(steps):
        r = i // 2
        col = i % 2 if r % 2 == 0 else 1 - i % 2
        x = L if col == 0 else R
        y = rows[r]
        pos.append((x, y))
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=1.4))
        ax.text(x + 0.18, y + H - 0.22, t, fontsize=9.5, fontweight="bold", color=INK, va="center")
        ax.text(x + 0.18, y + 0.5, body, fontsize=8, color=INK, va="center", linespacing=1.35)
    for i in range(7):
        (x1, y1), (x2, y2) = pos[i], pos[i + 1]
        if y1 == y2:
            if x1 < x2: arrow(ax, (x1 + W + 0.02, y1 + H / 2), (x2 - 0.02, y2 + H / 2))
            else: arrow(ax, (x1 - 0.02, y1 + H / 2), (x2 + W + 0.02, y2 + H / 2))
        else:
            arrow(ax, (x1 + W / 2, y1 - 0.02), (x2 + W / 2, y2 + H + 0.02))
    ax.text(0.4, 0.75, "Orange: leakage control and explainability.  Blue: model training and evaluation.  "
            "Grey: data preparation.", fontsize=7.5, color=MUTED)
    ax.text(0.4, 0.3, "The whole pipeline is repeated for ResNet50 and DenseNet121 (3 seeds each).",
            fontsize=7.5, color=MUTED)
    save(fig, "fig3_1_pipeline_flow")


# ---------------------------------------------------------------- Figure 3.2
def fig_3_2():
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.set_xlim(0, 24); ax.set_ylim(0, 12); ax.axis("off")
    y, h = 5.6, 2.6
    blocks = [
        (0.2, 1.9, "Input", "224 x 224\nx 3", "white", MUTED),
        (2.7, 1.9, "Stem", "conv 7x7,\nmaxpool\n56 x 56", LGRAY, MUTED),
        (5.2, 1.9, "Stage 1\nlayer1", "3 blocks\n56 x 56\n256 ch", LGRAY, MUTED),
        (7.7, 1.9, "Stage 2\nlayer2", "4 blocks\n28 x 28\n512 ch", LBLUE, BLUE),
        (10.2, 1.9, "Stage 3\nlayer3", "6 blocks\n14 x 14\n1024 ch", LBLUE, BLUE),
        (12.7, 1.9, "Stage 4\nlayer4", "3 blocks\n7 x 7\n2048 ch", LBLUE, BLUE),
    ]
    for x, w, t, sub, fc, ec in blocks:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec=ec, lw=1.4))
        ax.text(x + w / 2, y + h - 0.55, t, ha="center", va="center", fontsize=8, fontweight="bold", color=INK, linespacing=1.15)
        ax.text(x + w / 2, y + 0.75, sub, ha="center", va="center", fontsize=6.8, color=MUTED, linespacing=1.25)
    for i in range(5):
        arrow(ax, (blocks[i][0] + blocks[i][1] + 0.03, y + h / 2), (blocks[i + 1][0] - 0.03, y + h / 2))
    head = [(15.7, 2.3, "Global avg\npool\n(2048)"), (18.5, 2.0, "Dropout\np = 0.2"), (21.0, 2.3, "Linear\n2048 to 2")]
    for x, w, t in head:
        ax.add_patch(FancyBboxPatch((x, y + 0.3), w, h - 0.6, boxstyle="round,pad=0.02,rounding_size=0.15", fc=LORANGE, ec=ORANGE, lw=1.4))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.3, color=INK, linespacing=1.25)
    arrow(ax, (14.63, y + h / 2), (15.67, y + h / 2))
    arrow(ax, (18.03, y + h / 2), (18.47, y + h / 2))
    arrow(ax, (20.53, y + h / 2), (20.97, y + h / 2))
    ax.text(19.0, y - 0.4, "New classification head", ha="center", fontsize=7.5, color=ORANGE, fontweight="bold")
    ax.text(22.15, y + h + 0.9, "Normal score\nPneumonia score", ha="center", fontsize=7.3, color=INK, linespacing=1.3)
    arrow(ax, (22.15, y + h - 0.05), (22.15, y + h + 0.5), color=INK)
    arrow(ax, (13.65, y - 0.03), (13.65, 3.75), color=ORANGE)
    ax.add_patch(FancyBboxPatch((8.7, 1.7), 9.9, 2.0, boxstyle="round,pad=0.02,rounding_size=0.15", fc="white", ec=ORANGE, lw=1.4, ls="--"))
    ax.text(13.65, 3.05, "Grad-CAM hook on layer4.2 (last block)", ha="center", fontsize=7.8, fontweight="bold", color=INK)
    ax.text(13.65, 2.25, "7 x 7 activations weighted by pooled gradients,\nupsampled to 224 x 224 as a heatmap", ha="center", fontsize=7, color=MUTED, linespacing=1.3)
    ly = 0.3
    for x0, (fc, ec, lab) in zip([0.3, 6.6, 15.6], [(LGRAY, MUTED, "Frozen throughout"), (LBLUE, BLUE, "Frozen in warm-up, trained in fine-tuning"), (LORANGE, ORANGE, "Trained in both phases")]):
        ax.add_patch(Rectangle((x0, ly), 0.6, 0.45, fc=fc, ec=ec, lw=1.2))
        ax.text(x0 + 0.85, ly + 0.22, lab, fontsize=7, color=INK, va="center")
    ax.text(0.3, 10.6, "ResNet50 as used in this thesis (ImageNet-pretrained backbone, replaced head)", fontsize=9, fontweight="bold", color=INK)
    save(fig, "fig3_2_resnet50_architecture")


fig_1_1(); fig_3_1(); fig_3_2()
