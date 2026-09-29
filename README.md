# Explainable Pneumonia Detection Using ResNet50 and Grad-CAM

MSc thesis project: a ResNet50 classifier for pneumonia on paediatric chest
X-rays, with a Grad-CAM implementation verified from first principles and
audited against the "Right for the Right Reasons" standard (Ross et al.,
2017). DenseNet121 is trained identically as a baseline.

## What's in this repo

- `src/` — data pipeline, model architectures, training loop, Grad-CAM,
  evaluation and statistical comparison code.
- `train.py`, `main.py`, `run_comparison.sh` — training entry points.
- `verify_gradcam.py` — 14 numerical checks of the Grad-CAM implementation
  against autograd, a closed-form solution, and the `pytorch-grad-cam`
  library.
- `gradcam_audit.py`, `border_attention_check.py` — the qualitative and
  systematic explainability audit.
- `final_evaluation.py`, `evaluate_localization.py`, `summarize_runs.py` —
  test-set evaluation, statistical comparison, and reporting.
- `demo.py` — classify one chest X-ray and show its Grad-CAM heatmap.
- `outputs/` — figures, Grad-CAM audit panels, result JSON/CSV files, and
  the trained checkpoints (`outputs/runs/*/*.pt`), stored via Git LFS.
- `thesis.docx`, `Final Defense.pptx`, `Defense_Script_10min.docx` — the
  written thesis and defense materials.

## Trained checkpoints (Git LFS)

`best.pt` and `last.pt` for every ResNet50 and DenseNet121 seed, plus the
three ablation runs, are committed through
[Git LFS](https://git-lfs.com/) rather than as ordinary Git blobs, since
several exceed GitHub's 100MB per-file limit (2.4GB total).

To get the real weights instead of small LFS pointer files:

```bash
brew install git-lfs   # or your platform's equivalent
git lfs install
git clone https://github.com/theernestagyemang/pneumonia-xai-project.git
```

If you already cloned the repo before installing `git-lfs`, run
`git lfs pull` inside it afterwards to fetch the actual checkpoint files.

## Not included

- `chest_xray/` — the Kermany et al. (2018) paediatric chest X-ray dataset.
  Download it from
  [Kaggle: Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
  and place it at `chest_xray/` in the project root.
- `data/cache_256/` — a resized-image cache regenerated automatically on
  first run.

## Reproducing

The dataset is still needed for evaluation, verification and the audit, even
when using the checkpoints already in this repo, since those scripts run the
model over real test images.

```bash
pip install -r requirements-train.txt
python -m src.splits --data-root chest_xray --out data/splits/manifest.csv

# Using the checkpoints already in outputs/runs/ (after `git lfs pull`):
python verify_gradcam.py --checkpoint outputs/runs/resnet50_seed0/best.pt
python gradcam_audit.py --checkpoint outputs/runs/resnet50_seed0/best.pt
python final_evaluation.py

# Or train from scratch:
python train.py --arch resnet50 --seed 0
```

Exact library versions used for the reported results are pinned in
`requirements-train.txt`. Training is reproducible bit-for-bit on CPU and
CUDA; Apple's MPS backend is not bit-exact between runs.
