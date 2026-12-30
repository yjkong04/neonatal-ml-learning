"""Rebuild the frozen Run 2 test metrics and check results/run2_metrics.json.

A clone can fetch the public Space ONNX. The hashed .pt is used when it is
present and matches the frozen SHA-256. HAM10000 must already be split under
data/ as described in NOTES.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

FROZEN_PT_SHA256 = "c8995f7ac3884ccdfafc23a8e030546f2b368a3cf10004d5f802dc4193ab91f9"
SPACE_ONNX_SHA256 = "73a742d9661492730211a131436c00165256ebf277e4136a00df7326dce53feb"
SPACE_ONNX_URL = (
    "https://huggingface.co/spaces/yjkong04/"
    "neonatal-jaundice-severity-classifier/resolve/main/model.onnx"
)
CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
ECE_BINS = 10


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ece_score(probs: np.ndarray, labels: np.ndarray, n_bins: int = ECE_BINS) -> float:
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(labels)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i < n_bins - 1:
            mask = (confidences >= lo) & (confidences < hi)
        else:
            mask = (confidences >= lo) & (confidences <= hi)
        count = int(mask.sum())
        if count == 0:
            continue
        ece += (count / total) * abs(correct[mask].mean() - confidences[mask].mean())
    return float(ece)


def download_onnx(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Space model.onnx to {dest}", flush=True)
    urllib.request.urlretrieve(SPACE_ONNX_URL, dest)
    digest = file_sha256(dest)
    if digest != SPACE_ONNX_SHA256:
        dest.unlink(missing_ok=True)
        raise SystemExit(
            f"Downloaded ONNX SHA-256 {digest} does not match frozen {SPACE_ONNX_SHA256}"
        )
    return dest


def locate_onnx(explicit: Path | None) -> Path:
    candidates = []
    if explicit is not None:
        candidates.append(explicit)
    candidates.extend(
        [
            ROOT / "results" / "model.onnx",
            ROOT / "results" / "v2" / "model.onnx",
        ]
    )
    for path in candidates:
        if path.exists() and file_sha256(path) == SPACE_ONNX_SHA256:
            return path
    dest = ROOT / "results" / "model.onnx"
    return download_onnx(dest)


def locate_pt(explicit: Path | None) -> Path | None:
    candidates = []
    if explicit is not None:
        candidates.append(explicit)
    candidates.append(ROOT / "results" / "v2" / "best_model.pt")
    for path in candidates:
        if path.exists():
            digest = file_sha256(path)
            if digest == FROZEN_PT_SHA256:
                return path
            print(f"{path} SHA-256 {digest} does not match the frozen checkpoint; ignoring it.", flush=True)
    return None


def load_test_loader(data_dir: Path, batch_size: int):
    from data import get_dataloaders

    _, _, test_loader = get_dataloaders(str(data_dir), batch_size=batch_size)
    if test_loader.dataset.classes != CLASS_NAMES:
        raise SystemExit(
            f"Unexpected class order {test_loader.dataset.classes}; expected {CLASS_NAMES}"
        )
    if len(test_loader.dataset) != 1121:
        raise SystemExit(
            f"Test split has {len(test_loader.dataset)} images; expected 1121. Re-run prepare_data.py."
        )
    return test_loader


def score_pytorch(checkpoint: Path, loader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch
    from model import build_model

    device = torch.device("cpu")
    model = build_model(num_classes=len(CLASS_NAMES), backbone="resnet50", freeze_backbone=True)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()

    logits_all, labels_all = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device)).cpu().numpy()
            logits_all.append(logits)
            labels_all.append(labels.numpy())
    logits = np.concatenate(logits_all)
    labels = np.concatenate(labels_all)
    probs = _softmax(logits)
    return logits, probs, labels


def score_onnx(onnx_path: Path, loader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    logits_all, labels_all = [], []
    for images, labels in loader:
        logits = session.run(None, {input_name: images.numpy()})[0]
        logits_all.append(np.asarray(logits))
        labels_all.append(labels.numpy())
    logits = np.concatenate(logits_all)
    labels = np.concatenate(labels_all)
    probs = _softmax(logits)
    return logits, probs, labels


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def summarize(probs: np.ndarray, labels: np.ndarray) -> dict:
    preds = probs.argmax(axis=1)
    accuracy = float((preds == labels).mean())
    macro_f1 = float(f1_score(labels, preds, average="macro"))
    per_class = {}
    for idx, name in enumerate(CLASS_NAMES):
        support = int((labels == idx).sum())
        tp = int(((preds == idx) & (labels == idx)).sum())
        predicted = int((preds == idx).sum())
        recall = float(tp / support) if support else 0.0
        precision = float(tp / predicted) if predicted else 0.0
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "support": support,
        }
    return {
        "n_test": int(len(labels)),
        "n_test_correct": int((preds == labels).sum()),
        "test_accuracy": accuracy,
        "macro_f1": macro_f1,
        "ece_raw": ece_score(probs, labels),
        "mean_confidence_raw": float(probs.max(axis=1).mean()),
        "per_class": per_class,
        "preds": preds,
    }


def almost_equal(actual: float, expected: float, tol: float) -> bool:
    return abs(actual - expected) <= tol


def check_against_frozen(summary: dict, frozen: dict, source: str) -> list[str]:
    errors = []
    checks = [
        ("n_test", summary["n_test"], frozen["n_test"], 0),
        ("n_test_correct", summary["n_test_correct"], frozen["n_test_correct"], 0),
        ("test_accuracy", summary["test_accuracy"], frozen["test_accuracy"], 5e-4),
        ("macro_f1", summary["macro_f1"], frozen["macro_f1"], 5e-4),
        ("ece_raw", summary["ece_raw"], frozen["ece_raw"], 5e-4),
        ("mean_confidence_raw", summary["mean_confidence_raw"], frozen["mean_confidence_raw"], 5e-4),
    ]
    for name, actual, expected, tol in checks:
        if tol == 0:
            ok = actual == expected
        else:
            ok = almost_equal(float(actual), float(expected), tol)
        status = "ok" if ok else "MISMATCH"
        print(f"  {name}: {actual} vs frozen {expected} [{status}]")
        if not ok:
            errors.append(f"{source} {name}: {actual} != {expected}")
    for name in CLASS_NAMES:
        got = summary["per_class"][name]
        exp = frozen["per_class"][name]
        if got["support"] != exp["support"]:
            errors.append(f"{source} {name} support {got['support']} != {exp['support']}")
        if not almost_equal(got["recall"], exp["recall"], 5e-3):
            errors.append(
                f"{source} {name} recall {got['recall']:.4f} != {exp['recall']:.4f}"
            )
        print(
            f"  {name}: recall {got['recall']:.3f} precision {got['precision']:.3f} "
            f"support {got['support']}"
        )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--metrics", type=Path, default=ROOT / "results" / "run2_metrics.json")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--onnx", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--write-agree",
        action="store_true",
        help="If both hashed files are scored, write pt_onnx_argmax_agree into the metrics JSON.",
    )
    args = parser.parse_args()

    frozen = json.loads(args.metrics.read_text())
    if frozen.get("checkpoint_sha256") != FROZEN_PT_SHA256:
        raise SystemExit("run2_metrics.json checkpoint hash does not match the frozen snapshot.")
    if frozen.get("onnx_sha256") != SPACE_ONNX_SHA256:
        raise SystemExit("run2_metrics.json ONNX hash does not match the frozen snapshot.")

    loader = load_test_loader(args.data_dir, args.batch_size)
    pt_path = locate_pt(args.checkpoint)
    onnx_path = locate_onnx(args.onnx)

    errors: list[str] = []
    pt_summary = None
    onnx_summary = None

    if pt_path is not None:
        print(f"Scoring hashed checkpoint {pt_path}", flush=True)
        _, pt_probs, pt_labels = score_pytorch(pt_path, loader)
        pt_summary = summarize(pt_probs, pt_labels)
        print("PyTorch vs frozen JSON")
        errors.extend(check_against_frozen(pt_summary, frozen, "pt"))
    else:
        print(
            "Hashed results/v2/best_model.pt is missing. "
            "Scoring the public Space ONNX instead. The .pt is not published from this repo.",
            flush=True,
        )

    print(f"Scoring Space ONNX {onnx_path}", flush=True)
    _, onnx_probs, onnx_labels = score_onnx(onnx_path, loader)
    onnx_summary = summarize(onnx_probs, onnx_labels)
    print("ONNX vs frozen JSON")
    errors.extend(check_against_frozen(onnx_summary, frozen, "onnx"))

    agree = None
    if pt_summary is not None:
        agree = bool(np.array_equal(pt_summary["preds"], onnx_summary["preds"]))
        n_disagree = int((pt_summary["preds"] != onnx_summary["preds"]).sum())
        print(f"PyTorch vs ONNX argmax agree: {agree} ({n_disagree} disagreements)")
        if args.write_agree:
            frozen["pt_onnx_argmax_agree"] = agree
            args.metrics.write_text(json.dumps(frozen, indent=2) + "\n")
            print(f"Wrote pt_onnx_argmax_agree={agree} to {args.metrics}")
    else:
        print("pt_onnx_argmax_agree remains unchecked because the hashed .pt is absent.")

    if errors:
        print("Frozen snapshot check failed:")
        for item in errors:
            print(" -", item)
        return 1

    print("Frozen snapshot check passed.")
    print(
        f"Headline: accuracy {onnx_summary['test_accuracy']:.4f} "
        f"({onnx_summary['n_test_correct']}/{onnx_summary['n_test']}), "
        f"macro-F1 {onnx_summary['macro_f1']:.4f}, ECE {onnx_summary['ece_raw']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
