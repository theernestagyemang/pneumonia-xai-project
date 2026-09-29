"""Numerical checks that the hand-written Grad-CAM is correct.

Run before trusting any figure, and cite the outcome in the methods chapter::

    python verify_gradcam.py                       # ImageNet backbone, seeded head
    python verify_gradcam.py --checkpoint outputs/runs/resnet50_seed0/best.pt

Checks (on the CPU, where kernels are deterministic):

1. Hooked gradients equal ``torch.autograd.grad`` of the score with respect
   to the layer output, computed independently.
2. ResNet50 closed form: alpha equals the linear head's weights divided by
   Z = 49, and the map equals ReLU(sum_k alpha_k A^k) (Grad-CAM = CAM / Z).
3. With the margin score, the pneumonia and normal signed maps are exact
   negatives of each other.
4. Agreement with the independent ``pytorch-grad-cam`` library (raw logit
   target) for ResNet50 and DenseNet121.
5. Localisation metrics on synthetic maps and boxes with known answers.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import torch

from src.architectures import ARCHITECTURES, build_model
from src.gradcam import GradCAM, normalize_cam, upsample_cam
from src.localization import localization_scores

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, passed: bool, detail: str) -> None:
    RESULTS.append((name, bool(passed), detail))


def sample_inputs(n: int, manifest: str, cache_dir: str) -> tuple[torch.Tensor, str]:
    """Real validation images if the cache exists, otherwise seeded noise."""
    try:
        from src.inference import load_model_inputs
        from src.splits import read_manifest

        records = [r for r in read_manifest(manifest) if r["split"] == "val"]
        rng = np.random.default_rng(0)
        chosen = [records[i] for i in rng.choice(len(records), size=n, replace=False)]
        return load_model_inputs(chosen, cache_dir), "validation images"
    except Exception:  # noqa: BLE001 - fall back to synthetic input
        return torch.randn(n, 3, 224, 224, generator=torch.Generator().manual_seed(0)), "random tensors"


def library_cam(model, layer, images, target_class: int) -> np.ndarray:
    from pytorch_grad_cam import GradCAM as LibraryGradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    with LibraryGradCAM(model=model, target_layers=[layer]) as cam:
        return cam(input_tensor=images, targets=[ClassifierOutputTarget(target_class)] * len(images))


def library_style_resize(cam_7x7: torch.Tensor, size: int) -> np.ndarray:
    """Normalise then resize with OpenCV, as pytorch-grad-cam does internally."""
    import cv2

    maps = []
    for m in cam_7x7.numpy():
        m = m - m.min()
        m = m / (1e-7 + m.max())
        m = cv2.resize(np.float32(m), (size, size))
        # The library rescales again after resizing (aggregate_multi_layers).
        m = m - m.min()
        maps.append(m / (1e-7 + m.max()))
    return np.stack(maps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the Grad-CAM implementation.")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--manifest", default="data/splits/manifest.csv")
    parser.add_argument("--cache-dir", default="data/cache_256")
    parser.add_argument("--n-images", type=int, default=4)
    args = parser.parse_args()
    torch.manual_seed(0)
    device = torch.device("cpu")

    images, source = sample_inputs(args.n_images, args.manifest, args.cache_dir)
    print(f"Inputs: {len(images)} {source}")

    if args.checkpoint:
        from src.inference import load_trained_model

        resnet, meta = load_trained_model(args.checkpoint, device)
        assert meta["arch"] == "resnet50", "checks 1-3 assume ResNet50"
    else:
        # ImageNet backbone with a seeded random head: the math checks do
        # not need a trained classifier.
        resnet = build_model("resnet50", pretrained=True).eval()
    layer = resnet.get_submodule(ARCHITECTURES["resnet50"].gradcam_layer)
    targets = torch.ones(len(images), dtype=torch.long)

    # 1. Hook gradients versus an independent autograd computation.
    with GradCAM(resnet, layer) as gradcam:
        out = gradcam(images, targets, score="margin")
        hooked_grad = gradcam.gradients.clone()
        activations = gradcam.activations.clone()

    captured = {}
    handle = layer.register_forward_hook(lambda m, i, o: captured.__setitem__("A", o))
    with torch.enable_grad():
        logits = resnet(images.clone().requires_grad_(True))
        margin = logits[:, 1] - logits[:, 0]
        (autograd_grad,) = torch.autograd.grad(margin.sum(), captured["A"])
    handle.remove()
    diff = (hooked_grad - autograd_grad).abs().max().item()
    check("1 hook gradient == autograd.grad", diff < 1e-6, f"max |diff| = {diff:.2e}")

    # 2. Closed form for global average pooling + linear head.
    weight = resnet.fc[1].weight.detach()  # (2, 2048)
    z_cells = activations.shape[2] * activations.shape[3]
    expected_alpha = ((weight[1] - weight[0]) / z_cells).expand_as(out.weights)
    diff_alpha = (out.weights - expected_alpha).abs().max().item()
    check("2a alpha == (W_pneu - W_norm) / Z", diff_alpha < 1e-6, f"Z={z_cells}, max |diff| = {diff_alpha:.2e}")
    grad_spread = (hooked_grad - hooked_grad.mean(dim=(2, 3), keepdim=True)).abs().max().item()
    check("2b gradient constant over the 7x7 grid", grad_spread < 1e-6, f"max deviation {grad_spread:.2e}")
    expected_cam = torch.relu((expected_alpha[:, :, None, None] * activations).sum(1))
    diff_cam = (out.cam - expected_cam).abs().max().item() / max(out.cam.abs().max().item(), 1e-12)
    check("2c map == ReLU(sum_k alpha_k A^k)", diff_cam < 1e-5, f"relative max |diff| = {diff_cam:.2e}")

    # 3. Margin maps for the two classes are negatives of each other.
    with GradCAM(resnet, layer) as gradcam:
        out_normal = gradcam(images, torch.zeros_like(targets), score="margin")
    diff_sign = (out.signed_map + out_normal.signed_map).abs().max().item()
    overlap = ((out.cam > 0) & (out_normal.cam > 0)).sum().item()
    check("3 S_normal == -S_pneumonia (margin)", diff_sign < 1e-4 and overlap == 0,
          f"max |S_n + S_p| = {diff_sign:.2e}, cells positive in both = {overlap}")

    # 4. DenseNet121 wrapper, its closed form, and agreement with pytorch-grad-cam.
    from torchvision import models

    densenet = build_model("densenet121", pretrained=True).eval()
    reference = models.densenet121(weights=None).eval()
    reference.features = densenet.features
    reference.classifier = densenet.classifier
    with torch.no_grad():
        wrapper_diff = (densenet(images) - reference(images)).abs().max().item()
    check("4a DenseNet wrapper == torchvision forward", wrapper_diff < 1e-5, f"max |diff| = {wrapper_diff:.2e}")
    with GradCAM(densenet, densenet.get_submodule(ARCHITECTURES["densenet121"].gradcam_layer)) as gradcam:
        dense_out = gradcam(images, targets, score="margin")
    dense_w = densenet.classifier[1].weight.detach()
    dense_alpha = ((dense_w[1] - dense_w[0]) / 49).expand_as(dense_out.weights)
    diff_dense = (dense_out.weights - dense_alpha).abs().max().item()
    check("4b DenseNet alpha == (W_pneu - W_norm) / Z", diff_dense < 1e-6, f"max |diff| = {diff_dense:.2e}")
    try:
        for arch, model in (("resnet50", resnet), ("densenet121", densenet)):
            arch_layer = model.get_submodule(ARCHITECTURES[arch].gradcam_layer)
            with GradCAM(model, arch_layer) as gradcam:
                ours = library_style_resize(gradcam(images, targets, score="logit").cam, 224)
            theirs = library_cam(model, arch_layer, images, target_class=1)
            max_diff = float(np.abs(ours - theirs).max())
            check(f"4c matches pytorch-grad-cam ({arch})", max_diff < 1e-4, f"max |diff| = {max_diff:.2e}")
        maps = normalize_cam(upsample_cam(dense_out.cam, (224, 224)))
        check("4d DenseNet121 maps finite, in [0, 1]",
              bool(torch.isfinite(maps).all() and maps.min() >= 0 and maps.max() <= 1),
              f"range [{maps.min():.2f}, {maps.max():.2f}]")
    except ImportError as error:
        check("4 pytorch-grad-cam comparison", False, f"library not installed: {error}")

    # 5. Localisation metrics with hand-computable answers.
    cam = np.zeros((100, 100), dtype=np.float32)
    cam[20:40, 20:40] = 1.0  # uniform 20x20 blob
    cam[30, 30] = 2.0  # peak inside the blob
    box = [(20.0, 20.0, 20.0, 20.0)]  # exactly the blob
    s = localization_scores(cam, box, tolerance_px=0.0, iou_thresholds=(0.75,))
    check("5a pointing hit, IoU and energy on a perfect map",
          s["pointing_hit"] == 1 and abs(s["iou@0.75"] - 0.0025) < 1e-9 and abs(s["energy_inside"] - 1) < 1e-6,
          f"hit={s['pointing_hit']} iou@0.75={s['iou@0.75']:.4f} (only the 2.0 peak passes 0.75*max: 1/400) "
          f"energy={s['energy_inside']:.3f}")
    s = localization_scores(cam, box, tolerance_px=0.0, iou_thresholds=(0.4,))
    check("5b IoU = 1 when thresholded map equals the box", abs(s["iou@0.4"] - 1) < 1e-9, f"iou@0.4={s['iou@0.4']:.3f}")
    far_box = [(60.0, 60.0, 10.0, 10.0)]
    s = localization_scores(cam, far_box, tolerance_px=5.0, iou_thresholds=(0.5,))
    check("5c miss, zero energy, chance = hit-region area",
          s["pointing_hit"] == 0 and s["energy_inside"] == 0 and abs(s["pointing_chance"] - 0.03785) < 0.002,
          f"hit={s['pointing_hit']} energy={s['energy_inside']} chance={s['pointing_chance']:.4f} "
          "(expected (100 + 4*10*5 + 25*pi) / 10000 = 0.0379)")
    s = localization_scores(np.zeros((50, 50)), box, tolerance_px=0.0)
    check("5d empty map scores zero, not a hit", s["pointing_hit"] == 0 and s["empty_map"] == 1, str(s))

    width = max(len(name) for name, _, _ in RESULTS)
    for name, passed, detail in RESULTS:
        print(f"{'PASS' if passed else 'FAIL'}  {name:<{width}}  {detail}")
    sys.exit(0 if all(passed for _, passed, _ in RESULTS) else 1)


if __name__ == "__main__":
    main()
