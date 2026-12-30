"""Calibration audit beyond top-1 ECE for the frozen Run 2 snapshot.

Fits T on a calibration half of the validation set that was not the sole
checkpoint-selection split. Keeps the published T = 0.8320 result as the
first calibration lesson. Does not change serving constants.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from eval_run2 import CLASS_NAMES, FROZEN_PT_SHA256, SPACE_ONNX_SHA256, ece_score  # noqa: E402

SPLIT_SEED = 42
FROZEN_T = 0.8320481732135729


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / temperature
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def nll(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    probs = softmax(logits, temperature)
    return float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)).mean())


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar

    result = minimize_scalar(
        lambda t: nll(logits, labels, t),
        bounds=(0.1, 5.0),
        method="bounded",
    )
    return float(result.x)


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    one_hot = np.eye(probs.shape[1])[labels]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def classwise_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> dict:
    """One-vs-rest ECE: bin the class probability against observed class frequency."""
    out = {}
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(labels)
    for idx, name in enumerate(CLASS_NAMES):
        conf = probs[:, idx]
        observed = (labels == idx).astype(np.float64)
        ece = 0.0
        for i in range(n_bins):
            lo, hi = edges[i], edges[i + 1]
            mask = (conf >= lo) & (conf < hi) if i < n_bins - 1 else (conf >= lo) & (conf <= hi)
            count = int(mask.sum())
            if count == 0:
                continue
            ece += (count / n) * abs(observed[mask].mean() - conf[mask].mean())
        out[name] = {
            "ece": float(ece),
            "support": int((labels == idx).sum()),
            "mean_prob": float(conf.mean()),
            "prevalence": float(observed.mean()),
        }
    return out


def reliability_points(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    xs, ys, ns = [], [], []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf < hi) if i < n_bins - 1 else (conf >= lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        xs.append(float(conf[mask].mean()))
        ys.append(float(correct[mask].mean()))
        ns.append(int(mask.sum()))
    return xs, ys, ns


def plot_class_reliability(probs_before, probs_after, labels, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    axes = axes.ravel()
    for idx, name in enumerate(CLASS_NAMES):
        ax = axes[idx]
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
        for probs, label, color in (
            (probs_before, "before T", "tab:blue"),
            (probs_after, "after T", "tab:orange"),
        ):
            xs, ys, ns = reliability_points(probs[:, idx], (labels == idx).astype(float))
            ax.plot(xs, ys, marker="o", label=label, color=color)
        ax.set_title(f"{name} (n={int((labels == idx).sum())})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("predicted probability")
        ax.set_ylabel("observed frequency")
    axes[-1].axis("off")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def summarize(logits, labels, temperature: float) -> dict:
    raw = softmax(logits, 1.0)
    cal = softmax(logits, temperature)
    preds = raw.argmax(axis=1)
    return {
        "n": int(len(labels)),
        "accuracy": float((preds == labels).mean()),
        "ece_raw": ece_score(raw, labels),
        "ece_after_t": ece_score(cal, labels),
        "brier_raw": brier_score(raw, labels),
        "brier_after_t": brier_score(cal, labels),
        "classwise_ece_raw": classwise_ece(raw, labels),
        "classwise_ece_after_t": classwise_ece(cal, labels),
        "mean_confidence_raw": float(raw.max(axis=1).mean()),
        "mean_confidence_after_t": float(cal.max(axis=1).mean()),
        "argmax_unchanged": bool(np.array_equal(raw.argmax(1), cal.argmax(1))),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "results" / "run2_logits.npz")
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "run2_calibration_audit.json")
    parser.add_argument(
        "--plot",
        type=Path,
        default=ROOT / "results" / "calibration_classwise_reliability.png",
    )
    args = parser.parse_args()

    cache = np.load(args.cache, allow_pickle=False)
    val_logits = cache["val_logits"]
    val_labels = cache["val_labels"]
    test_logits = cache["test_logits"]
    test_labels = cache["test_labels"]
    test_ids = cache["test_ids"].astype(str)

    idx = np.arange(len(val_labels))
    sel_idx, cal_idx = train_test_split(
        idx,
        test_size=0.5,
        stratify=val_labels,
        random_state=SPLIT_SEED,
    )
    t_cal = fit_temperature(val_logits[cal_idx], val_labels[cal_idx])
    t_full_val = fit_temperature(val_logits, val_labels)

    test_new = summarize(test_logits, test_labels, t_cal)
    test_frozen_t = summarize(test_logits, test_labels, FROZEN_T)
    plot_class_reliability(
        softmax(test_logits, 1.0),
        softmax(test_logits, t_cal),
        test_labels,
        args.plot,
    )

    meta = pd.read_csv(args.metadata)
    meta["image_id"] = meta["image_id"].astype(str)
    joined = pd.DataFrame({"image_id": test_ids, "label": test_labels}).merge(
        meta[["image_id", "dx_type"]], on="image_id", how="left"
    )
    histo_mask = joined["dx_type"].eq("histo").to_numpy()
    histo = summarize(test_logits[histo_mask], test_labels[histo_mask], t_cal)

    payload = {
        "checkpoint_sha256": FROZEN_PT_SHA256,
        "onnx_sha256": SPACE_ONNX_SHA256,
        "published_t": FROZEN_T,
        "published_t_fit": "full validation set, also used for checkpoint selection",
        "audit_t": t_cal,
        "audit_t_fit": "calibration half of validation, stratified, seed 42",
        "n_val": int(len(val_labels)),
        "n_selection_half": int(len(sel_idx)),
        "n_calibration_half": int(len(cal_idx)),
        "refit_t_on_full_val": t_full_val,
        "test_with_audit_t": test_new,
        "test_with_published_t": test_frozen_t,
        "histo_with_audit_t": histo,
        "notes": (
            "Published T 0.8320 remains the frozen calibration lesson. "
            "This audit fits a second T on a val half that was not the only selection set. "
            "Temperature scaling does not change argmax. Classwise ECE can stay poor after top-1 ECE falls."
        ),
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"calibration-half T: {t_cal:.4f} (n={len(cal_idx)})")
    print(f"full-val refit T: {t_full_val:.4f}")
    print(f"published T: {FROZEN_T:.4f}")
    print(
        f"test ECE {test_new['ece_raw']:.4f} -> {test_new['ece_after_t']:.4f} with audit T; "
        f"Brier {test_new['brier_raw']:.4f} -> {test_new['brier_after_t']:.4f}"
    )
    print(
        f"test ECE with published T: {test_frozen_t['ece_after_t']:.4f}; "
        f"argmax unchanged: {test_new['argmax_unchanged']}"
    )
    print("classwise ECE before -> after audit T")
    for name in CLASS_NAMES:
        before = test_new["classwise_ece_raw"][name]
        after = test_new["classwise_ece_after_t"][name]
        print(
            f"  {name}: {before['ece']:.3f} -> {after['ece']:.3f} "
            f"(support {before['support']})"
        )
    print(
        f"histo n={histo['n']} ECE {histo['ece_raw']:.4f} -> {histo['ece_after_t']:.4f} "
        f"Brier {histo['brier_raw']:.4f} -> {histo['brier_after_t']:.4f}"
    )
    print(f"Wrote {args.out}")
    print(f"Wrote {args.plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
