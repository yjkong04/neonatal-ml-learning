"""Recompute frozen Run 2 metrics from a named .pt and/or ONNX file.

Writes projects/kramer-classifier/results/run2_metrics.json. Does not train.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader
from torchvision import datasets

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from data import get_transforms  # noqa: E402
from model import build_model  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mean_luminance(path: Path) -> float:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return float(
        0.299 * arr[..., 0].mean()
        + 0.587 * arr[..., 1].mean()
        + 0.114 * arr[..., 2].mean()
    )


def reliability_ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    weighted = []
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (
            (confidences >= lo) & (confidences < hi)
            if i < n_bins - 1
            else (confidences >= lo) & (confidences <= hi)
        )
        count = int(in_bin.sum())
        if count == 0:
            continue
        weighted.append(
            (count, float(confidences[in_bin].mean()), float(correct[in_bin].mean()))
        )
    total = sum(count for count, _, _ in weighted)
    return float(sum((count / total) * abs(conf - acc) for count, conf, acc in weighted))


def nll(temperature: float, logits: np.ndarray, labels: np.ndarray) -> float:
    scaled = torch.tensor(logits / temperature, dtype=torch.float32)
    log_probs = F.log_softmax(scaled, dim=1)
    return float(-log_probs[np.arange(len(labels)), labels].mean().item())


def collect_pt(model, loader, device):
    logits_all, labels_all = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits_all.append(model(images.to(device)).cpu().numpy())
            labels_all.append(labels.numpy())
    return np.concatenate(logits_all), np.concatenate(labels_all)


def collect_onnx(session, loader):
    input_name = session.get_inputs()[0].name
    logits_all, labels_all = [], []
    for images, labels in loader:
        logits_all.append(session.run(None, {input_name: images.numpy()})[0])
        labels_all.append(labels.numpy())
    return np.concatenate(logits_all), np.concatenate(labels_all)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--onnx", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        default=SRC_DIR.parent / "results" / "run2_metrics.json",
    )
    args = parser.parse_args()

    transform = get_transforms(train=False)
    datasets_by_split = {
        split: datasets.ImageFolder(Path(args.data_dir) / split, transform=transform)
        for split in ("train", "val", "test")
    }
    loaders = {
        split: DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
        for split, ds in datasets_by_split.items()
    }
    class_names = datasets_by_split["test"].classes

    pt_logits_test = pt_logits_val = None
    onnx_logits_test = onnx_logits_val = None
    labels_test = labels_val = None
    pt_sha256 = onnx_sha256 = None
    missing = []

    if args.checkpoint and args.checkpoint.exists():
        pt_sha256 = sha256_file(args.checkpoint)
        device = torch.device("cpu")
        model = build_model(
            num_classes=len(class_names), backbone="resnet50", freeze_backbone=True
        )
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        model = model.to(device).eval()
        pt_logits_test, labels_test = collect_pt(model, loaders["test"], device)
        pt_logits_val, labels_val = collect_pt(model, loaders["val"], device)
    else:
        missing.append("results/v2/best_model.pt")

    if args.onnx and args.onnx.exists():
        import onnxruntime as ort

        onnx_sha256 = sha256_file(args.onnx)
        session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
        onnx_logits_test, labels_test_onnx = collect_onnx(session, loaders["test"])
        onnx_logits_val, labels_val_onnx = collect_onnx(session, loaders["val"])
        labels_test = labels_test if labels_test is not None else labels_test_onnx
        labels_val = labels_val if labels_val is not None else labels_val_onnx
    else:
        missing.append("model.onnx")

    if pt_logits_test is not None:
        logits_test, logits_val = pt_logits_test, pt_logits_val
        scored_with = "pytorch"
        artifact_sha = pt_sha256
    elif onnx_logits_test is not None:
        logits_test, logits_val = onnx_logits_test, onnx_logits_val
        scored_with = "onnx"
        artifact_sha = onnx_sha256
    else:
        raise SystemExit("Neither checkpoint nor ONNX was available; cannot compute metrics.")

    preds = logits_test.argmax(axis=1)
    correct = (preds == labels_test).astype(int)
    report = classification_report(
        labels_test, preds, target_names=class_names, output_dict=True
    )
    probs = torch.softmax(torch.tensor(logits_test, dtype=torch.float32), dim=1).numpy()
    conf = probs.max(axis=1)
    temperature = float(
        minimize_scalar(
            nll, bounds=(0.1, 5.0), method="bounded", args=(logits_val, labels_val)
        ).x
    )
    probs_t = torch.softmax(
        torch.tensor(logits_test / temperature, dtype=torch.float32), dim=1
    ).numpy()

    samples = datasets_by_split["test"].samples
    brightness = np.array([mean_luminance(Path(path)) for path, _ in samples])
    edges = np.quantile(brightness, [1 / 3, 2 / 3])
    tone_bin = np.where(
        brightness <= edges[0],
        "dark",
        np.where(brightness <= edges[1], "medium", "light"),
    )
    brightness_bins = {}
    for name in ("dark", "medium", "light"):
        mask = tone_bin == name
        brightness_bins[name] = {
            "accuracy": float(correct[mask].mean()),
            "n": int(mask.sum()),
            "mean_confidence": float(conf[mask].mean()),
        }
    bin_accs = [brightness_bins[name]["accuracy"] for name in ("dark", "medium", "light")]

    pt_onnx_agree = None
    if pt_logits_test is not None and onnx_logits_test is not None:
        pt_onnx_agree = bool(
            (pt_logits_test.argmax(axis=1) == onnx_logits_test.argmax(axis=1)).all()
        )

    payload = {
        "checkpoint_sha256": artifact_sha,
        "onnx_sha256": onnx_sha256,
        "pt_sha256": pt_sha256,
        "split_seed": 42,
        "n_train": len(datasets_by_split["train"]),
        "n_val": len(datasets_by_split["val"]),
        "n_test": len(datasets_by_split["test"]),
        "val_accuracy": float((logits_val.argmax(axis=1) == labels_val).mean()),
        "test_accuracy": float(correct.mean()),
        "macro_f1": float(f1_score(labels_test, preds, average="macro")),
        "per_class": {
            name: {
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "support": int(report[name]["support"]),
            }
            for name in class_names
        },
        "ece_raw": reliability_ece(conf, correct),
        "temperature": temperature,
        "ece_after_t": reliability_ece(probs_t.max(axis=1), correct),
        "mean_confidence_raw": float(conf.mean()),
        "mean_confidence_after_t": float(probs_t.max(axis=1).mean()),
        "brightness_bins": brightness_bins,
        "brightness_gap": float(max(bin_accs) - min(bin_accs)),
        "pt_onnx_argmax_agree": pt_onnx_agree,
        "missing_artifacts": missing,
        "scored_with": scored_with,
        "eval_transforms": (
            "src/data.py get_transforms(train=False): Resize(256), CenterCrop(224), "
            "ImageNet normalize"
        ),
        "ece_bins": 10,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
