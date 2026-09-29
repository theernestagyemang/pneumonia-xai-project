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
- `outputs/` — figures, Grad-CAM audit panels, and result JSON/CSV files
  (training checkpoints are excluded, see below).
- `thesis.docx`, `Final Defense.pptx`, `Defense_Script_10min.docx` — the
  written thesis and defense materials.

## Not included

- `chest_xray/` — the Kermany et al. (2018) paediatric chest X-ray dataset.
  Download it from
  [Kaggle: Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
  and place it at `chest_xray/` in the project root.
- `data/cache_256/` — a resized-image cache regenerated automatically on
  first run.
- `outputs/runs/*/*.pt` — trained model checkpoints (several hundred MB
  each). Regenerate with `train.py` or `run_comparison.sh`.

## Reproducing

```bash
pip install -r requirements-train.txt
python -m src.splits --data-root chest_xray --out data/splits/manifest.csv
python train.py --arch resnet50 --seed 0
python verify_gradcam.py --checkpoint outputs/runs/resnet50_seed0/best.pt
python gradcam_audit.py --checkpoint outputs/runs/resnet50_seed0/best.pt
python final_evaluation.py
```

Exact library versions used for the reported results are pinned in
`requirements-train.txt`. Training is reproducible bit-for-bit on CPU and
CUDA; Apple's MPS backend is not bit-exact between runs.
