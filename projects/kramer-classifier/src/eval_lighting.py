"""Paired lighting perturbations on the frozen Run 2 test images.

Each test photo is scored clean and after a listed brightness, gamma, or
color-temperature shift. Run 3 stays in the table as the saved negative
tertile result. Does not retrain.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data import get_transforms  # noqa: E402
from eval_run2 import (  # noqa: E402
    CLASS_NAMES,
    FROZEN_PT_SHA256,
    SPACE_ONNX_SHA256,
    ece_score,
    load_test_loader,
    locate_onnx,
    locate_pt,
)

# Saved Run 3 tertile result from notebook 04. Weights are missing.
SAVED_RUN3 = {
    "test_accuracy": 0.6566,
    "brightness_gap": 0.118,
    "note": "saved notebook 04 result; results/v3/best_model.pt missing, not rescored",
}

PERTURBATIONS = [
    {"name": "clean", "kind": "identity"},
    {"name": "brightness_0.7", "kind": "brightness", "factor": 0.7},
    {"name": "brightness_1.3", "kind": "brightness", "factor": 1.3},
    {"name": "gamma_0.7", "kind": "gamma", "gamma": 0.7},
    {"name": "gamma_1.4", "kind": "gamma", "gamma": 1.4},
    {"name": "warm", "kind": "color", "rgb": (1.12, 1.00, 0.88)},
    {"name": "cool", "kind": "color", "rgb": (0.88, 1.00, 1.12)},
]


def apply_gamma(image: Image.Image, gamma: float) -> Image.Image:
    arr = np.asarray(image).astype(np.float32) / 255.0
    arr = np.clip(arr ** gamma, 0.0, 1.0)
    return Image.fromarray((arr * 255.0).astype(np.uint8))


def apply_color(image: Image.Image, rgb: tuple[float, float, float]) -> Image.Image:
    arr = np.asarray(image).astype(np.float32)
    arr[..., 0] *= rgb[0]
    arr[..., 1] *= rgb[1]
    arr[..., 2] *= rgb[2]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def apply_clahe(image: Image.Image) -> Image.Image:
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit("CLAHE needs opencv-python-headless") from exc
    arr = np.asarray(image.convert("RGB"))
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[..., 0] = clahe.apply(lab[..., 0])
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return Image.fromarray(rgb)


def perturb(image: Image.Image, spec: dict) -> Image.Image:
    kind = spec["kind"]
    if kind == "identity":
        return image
    if kind == "brightness":
        return ImageEnhance.Brightness(image).enhance(spec["factor"])
    if kind == "gamma":
        return apply_gamma(image, spec["gamma"])
    if kind == "color":
        return apply_color(image, spec["rgb"])
    raise ValueError(kind)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class Scorer:
    def __init__(self):
        self.pt_path = locate_pt(None)
        self.onnx_path = None if self.pt_path is not None else locate_onnx(None)
        self.eval_tf = get_transforms(train=False)
        if self.pt_path is not None:
            import torch
            from model import build_model

            self.torch = torch
            self.model = build_model(num_classes=7, backbone="resnet50", freeze_backbone=True)
            state = torch.load(self.pt_path, map_location="cpu")
            self.model.load_state_dict(state)
            self.model.eval()
            self.session = None
        else:
            import onnxruntime as ort

            self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name
            self.model = None

    def logits_from_images(self, images: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        tensors = [self.eval_tf(img.convert("RGB")) for img in images]
        outs = []
        for start in range(0, len(tensors), batch_size):
            batch = tensors[start : start + batch_size]
            stacked = np.stack([t.numpy() for t in batch]).astype(np.float32)
            if self.session is not None:
                logits = self.session.run(None, {self.input_name: stacked})[0]
            else:
                with self.torch.no_grad():
                    logits = self.model(self.torch.from_numpy(stacked)).numpy()
            outs.append(np.asarray(logits))
        return np.concatenate(outs)


def metrics(logits: np.ndarray, labels: np.ndarray) -> dict:
    probs = softmax(logits)
    preds = probs.argmax(axis=1)
    return {
        "accuracy": float((preds == labels).mean()),
        "ece": ece_score(probs, labels),
        "n_correct": int((preds == labels).sum()),
        "preds": preds,
        "probs": probs,
    }


def bootstrap_drop(clean_correct: np.ndarray, pert_correct: np.ndarray, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(clean_correct)
    drops = np.empty(n_boot)
    paired = pert_correct.astype(np.float64) - clean_correct.astype(np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        drops[i] = paired[idx].mean()
    lo, hi = np.percentile(drops, [2.5, 97.5])
    return float(paired.mean()), [float(lo), float(hi)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "run2_lighting_paired.json")
    parser.add_argument("--plot", type=Path, default=ROOT / "results" / "lighting_paired_drop.png")
    parser.add_argument("--skip-clahe", action="store_true")
    parser.add_argument("--skip-tta", action="store_true")
    args = parser.parse_args()

    loader = load_test_loader(args.data_dir, batch_size=32)
    samples = loader.dataset.samples
    labels = np.array([label for _, label in samples])
    raw_images = [Image.open(path).convert("RGB") for path, _ in samples]
    scorer = Scorer()

    rows = []
    clean_correct = None
    print("Scoring clean test images", flush=True)
    clean_logits = scorer.logits_from_images(raw_images)
    clean = metrics(clean_logits, labels)
    if abs(clean["accuracy"] - 0.7029438001784122) > 5e-4:
        raise SystemExit(f"Clean accuracy {clean['accuracy']} does not match frozen 0.7029")
    clean_correct = (clean["preds"] == labels).astype(np.int32)

    for spec in PERTURBATIONS:
        print(f"Scoring {spec['name']}", flush=True)
        images = [perturb(img, spec) for img in raw_images]
        scored = metrics(scorer.logits_from_images(images), labels)
        correct = (scored["preds"] == labels).astype(np.int32)
        drop, ci = bootstrap_drop(clean_correct, correct)
        rows.append(
            {
                "name": spec["name"],
                "params": {k: v for k, v in spec.items() if k != "name"},
                "accuracy": scored["accuracy"],
                "ece": scored["ece"],
                "paired_accuracy_drop": drop,
                "paired_drop_ci95": ci,
                "clahe": False,
            }
        )

    if not args.skip_clahe:
        for spec in PERTURBATIONS:
            print(f"Scoring CLAHE + {spec['name']}", flush=True)
            images = [apply_clahe(perturb(img, spec)) for img in raw_images]
            scored = metrics(scorer.logits_from_images(images), labels)
            correct = (scored["preds"] == labels).astype(np.int32)
            drop, ci = bootstrap_drop(clean_correct, correct)
            rows.append(
                {
                    "name": f"clahe_{spec['name']}",
                    "params": {k: v for k, v in spec.items() if k != "name"},
                    "accuracy": scored["accuracy"],
                    "ece": scored["ece"],
                    "paired_accuracy_drop": drop,
                    "paired_drop_ci95": ci,
                    "clahe": True,
                }
            )

    tta_row = None
    if not args.skip_tta:
        print("Scoring TTA over brightness 0.7 / 1.0 / 1.3", flush=True)
        probs = []
        for factor in (0.7, 1.0, 1.3):
            spec = {"name": f"brightness_{factor}", "kind": "brightness", "factor": factor}
            if factor == 1.0:
                spec = {"name": "clean", "kind": "identity"}
            images = [perturb(img, spec) for img in raw_images]
            probs.append(softmax(scorer.logits_from_images(images)))
        mean_probs = np.mean(probs, axis=0)
        preds = mean_probs.argmax(axis=1)
        tta_acc = float((preds == labels).mean())
        tta_ece = ece_score(mean_probs, labels)
        drop, ci = bootstrap_drop(clean_correct, (preds == labels).astype(np.int32))
        tta_row = {
            "name": "tta_brightness",
            "accuracy": tta_acc,
            "ece": tta_ece,
            "paired_accuracy_drop": drop,
            "paired_drop_ci95": ci,
            "variants": ["brightness_0.7", "clean", "brightness_1.3"],
            "relative_cost": 3,
        }

    payload = {
        "checkpoint_sha256": FROZEN_PT_SHA256,
        "onnx_sha256": SPACE_ONNX_SHA256,
        "n_test": int(len(labels)),
        "clean_accuracy": clean["accuracy"],
        "clean_ece": clean["ece"],
        "perturbations": PERTURBATIONS,
        "rows": rows,
        "tta": tta_row,
        "run3_saved": SAVED_RUN3,
        "notes": (
            "Paired drop is perturbed accuracy minus clean accuracy on the same test images. "
            "Run 3 remains the saved tertile negative result. CLAHE and TTA are inference measurements."
        ),
    }
    # drop bulky arrays already omitted
    args.out.write_text(json.dumps(payload, indent=2) + "\n")

    names = [row["name"] for row in rows if not row["clahe"] and row["name"] != "clean"]
    drops = [row["paired_accuracy_drop"] for row in rows if not row["clahe"] and row["name"] != "clean"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(names, drops, color="steelblue")
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_ylabel("paired accuracy drop (perturbed − clean)")
    ax.set_title("Run 2 paired lighting drop on the same test photos")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(args.plot, dpi=140)
    plt.close(fig)

    print(f"clean accuracy {clean['accuracy']:.4f} ECE {clean['ece']:.4f}")
    for row in rows:
        print(
            f"{row['name']}: acc {row['accuracy']:.4f} ECE {row['ece']:.4f} "
            f"drop {row['paired_accuracy_drop']:+.4f}"
        )
    if tta_row:
        print(f"TTA: acc {tta_row['accuracy']:.4f} ECE {tta_row['ece']:.4f}")
    print(f"Wrote {args.out}")
    print(f"Wrote {args.plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
