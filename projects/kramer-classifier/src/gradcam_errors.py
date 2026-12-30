"""Grad-CAM grid for df->nv and mel->nv errors.

Uses captum LayerGradCam on the last convolutional block. HAM10000 Grad-CAM
often lights up rulers, ink, or hair; that is a finding, not a failed plot.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data import get_transforms  # noqa: E402
from eval_run2 import CLASS_NAMES  # noqa: E402
from model import build_model  # noqa: E402

PAIRS = (("df", "nv"), ("mel", "nv"))
PER_PAIR = 4


def load_model(checkpoint: Path, backbone: str):
    model = build_model(num_classes=len(CLASS_NAMES), backbone=backbone, freeze_backbone=True)
    state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def target_layer(model, backbone: str):
    if backbone == "resnet50":
        return model.layer4[-1]
    if backbone == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(backbone)


def collect_errors(data_dir: Path, preds: np.ndarray, labels: np.ndarray) -> dict:
    samples = []
    for class_name in CLASS_NAMES:
        class_dir = data_dir / "test" / class_name
        for path in sorted(class_dir.glob("*.jpg")):
            samples.append(path)
    if len(samples) != len(preds):
        raise SystemExit(f"Found {len(samples)} test images for {len(preds)} predictions.")
    out = {f"{src}->{dst}": [] for src, dst in PAIRS}
    name_to_idx = {name: i for i, name in enumerate(CLASS_NAMES)}
    for path, pred, label in zip(samples, preds, labels):
        true_name = CLASS_NAMES[int(label)]
        pred_name = CLASS_NAMES[int(pred)]
        key = f"{true_name}->{pred_name}"
        if key in out and len(out[key]) < PER_PAIR:
            out[key].append(path)
    return out


def cam_overlay(model, layer, image: Image.Image, class_idx: int) -> np.ndarray:
    from captum.attr import LayerGradCam

    tensor = get_transforms(train=False)(image).unsqueeze(0)
    tensor.requires_grad_(True)
    attr = LayerGradCam(model, layer).attribute(tensor, target=class_idx)
    cam = attr.squeeze().detach().cpu().numpy()
    cam = np.maximum(cam, 0)
    if cam.max() > 0:
        cam = cam / cam.max()
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(image.size, Image.BILINEAR)
    heat = np.asarray(cam_img).astype(np.float32) / 255.0
    base = np.asarray(image.convert("RGB")).astype(np.float32) / 255.0
    overlay = np.clip(0.55 * base + 0.45 * plt.cm.jet(heat)[..., :3], 0, 1)
    return overlay


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--preds", type=Path, required=True)
    parser.add_argument("--backbone", default="resnet50")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "ablation" / "gradcam_df_mel_to_nv.png")
    parser.add_argument("--meta", type=Path, default=ROOT / "results" / "ablation" / "gradcam_errors.json")
    args = parser.parse_args()

    blob = np.load(args.preds)
    chosen = collect_errors(args.data_dir, blob["preds"], blob["labels"])
    model = load_model(args.checkpoint, args.backbone)
    layer = target_layer(model, args.backbone)

    rows = []
    fig, axes = plt.subplots(len(PAIRS), PER_PAIR, figsize=(12, 6))
    for row_idx, (src, dst) in enumerate(PAIRS):
        key = f"{src}->{dst}"
        paths = chosen[key]
        for col in range(PER_PAIR):
            ax = axes[row_idx, col]
            ax.axis("off")
            if col >= len(paths):
                ax.set_title(f"{key}: none")
                continue
            path = paths[col]
            image = Image.open(path).convert("RGB")
            overlay = cam_overlay(model, layer, image, CLASS_NAMES.index(dst))
            ax.imshow(overlay)
            ax.set_title(f"{key}\n{path.stem}", fontsize=8)
            rows.append({"pair": key, "image_id": path.stem, "path": str(path)})
    fig.suptitle("Grad-CAM on predicted class for df→nv and mel→nv errors")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=140)
    plt.close(fig)
    payload = {
        "checkpoint": str(args.checkpoint),
        "pairs": {key: [p.stem for p in paths] for key, paths in chosen.items()},
        "n_plotted": len(rows),
        "note": (
            "Qualitative grid only. Heat on rulers, ink, or hair is a useful finding. "
            "The frozen Run 2 .pt is unpublished, so this grid uses the ablation checkpoint named above."
        ),
        "figure": str(args.out),
    }
    args.meta.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
