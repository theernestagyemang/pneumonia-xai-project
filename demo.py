"""Live demo: classify one chest X-ray and show its Grad-CAM heatmap.

Uses the trained ResNet50 (seed 0) and the decision threshold that was chosen
on the validation set (0.4719). Preprocessing matches the evaluation pipeline
(256 px cache resize, then 224 x 224, ImageNet normalisation).

    python demo.py --image chest_xray/test/PNEUMONIA/person117_bacteria_557.jpeg
    python demo.py --image chest_xray/test/NORMAL/IM-0001-0001.jpeg --show
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

import numpy as np
import torch
from PIL import Image

from src.architectures import ARCHITECTURES
from src.cam_figures import save_cam_panel
from src.data import build_transforms
from src.dataset import CLASS_NAMES
from src.gradcam import GradCAM, normalize_cam, upsample_cam
from src.inference import load_trained_model
from src.utils import get_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", required=True, help="path to a chest X-ray (jpeg or png)")
    parser.add_argument("--checkpoint", default="outputs/runs/resnet50_seed0/best.pt")
    parser.add_argument("--threshold", type=float, default=0.4719,
                        help="validation-selected threshold for resnet50 seed 0")
    parser.add_argument("--out-dir", default="outputs/demo")
    parser.add_argument("--device", default=None)
    parser.add_argument("--show", action="store_true", help="open the figure when finished (macOS)")
    args = parser.parse_args()

    device = get_device(args.device)
    model, meta = load_trained_model(args.checkpoint, device)
    layer_name = ARCHITECTURES[meta["arch"]].gradcam_layer
    size = meta.get("image_size", 224)

    with Image.open(args.image) as raw:
        raw.draft("L", (256, 256))
        gray = raw.convert("L")
        display = gray.copy()
        model_input = gray.resize((256, 256), Image.Resampling.LANCZOS)
    tensor = build_transforms(False, size)(model_input).unsqueeze(0).to(device)

    with torch.no_grad():
        prob = float(torch.softmax(model(tensor), dim=1)[0, 1])
    predicted = int(prob >= args.threshold)
    with GradCAM(model, model.get_submodule(layer_name)) as gradcam:
        out = gradcam(tensor, torch.tensor([predicted]), score="margin")

    scale = 768 / max(display.size)
    if scale < 1:
        display = display.resize((round(display.width * scale), round(display.height * scale)), Image.Resampling.LANCZOS)
    image = np.asarray(display, dtype=np.float32) / 255.0
    cam = normalize_cam(upsample_cam(out.cam[0], image.shape)).numpy()

    name = os.path.splitext(os.path.basename(args.image))[0]
    out_path = os.path.join(args.out_dir, f"{name}_gradcam.png")
    title = (f"{name} | model says {CLASS_NAMES[predicted]} | P(pneumonia)={prob:.3f} "
             f"(threshold {args.threshold:.4f}) | explaining {CLASS_NAMES[predicted]}")
    save_cam_panel(image, cam, out_path, title)

    print(f"Image:            {args.image}")
    print(f"P(pneumonia):     {prob:.3f}   (decision threshold {args.threshold:.4f})")
    print(f"Model decision:   {CLASS_NAMES[predicted]}")
    print(f"Heatmap saved to: {out_path}")
    if args.show and sys.platform == "darwin":
        subprocess.run(["open", out_path], check=False)


if __name__ == "__main__":
    main()
