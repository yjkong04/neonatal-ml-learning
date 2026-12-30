"""Bootstrap 95% intervals and dx_type slices for the frozen Run 2 test scores.

Does not retrain or replace results/run2_metrics.json. Requires the seed-42
HAM10000 split and HAM10000_metadata.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from eval_run2 import (  # noqa: E402
    CLASS_NAMES,
    FROZEN_PT_SHA256,
    SPACE_ONNX_SHA256,
    load_test_loader,
    locate_onnx,
    locate_pt,
    score_onnx,
    score_pytorch,
)

N_BOOT = 2000
BOOT_SEED = 42
MIN_SLICE_N = 5


def percentile_ci(values: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def point_metrics(preds: np.ndarray, labels: np.ndarray) -> dict:
    acc = float((preds == labels).mean())
    macro = float(f1_score(labels, preds, average="macro", zero_division=0))
    recalls = {}
    supports = {}
    for idx, name in enumerate(CLASS_NAMES):
        support = int((labels == idx).sum())
        supports[name] = support
        recalls[name] = float(((preds == idx) & (labels == idx)).sum() / support) if support else None
    return {"accuracy": acc, "macro_f1": macro, "recall": recalls, "support": supports, "n": int(len(labels))}


def bootstrap_metrics(preds: np.ndarray, labels: np.ndarray, n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(labels)
    accs = np.empty(n_boot)
    macros = np.empty(n_boot)
    recalls = {name: [] for name in CLASS_NAMES}
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sample_preds = preds[idx]
        sample_labels = labels[idx]
        accs[i] = (sample_preds == sample_labels).mean()
        macros[i] = f1_score(sample_labels, sample_preds, average="macro", zero_division=0)
        for class_idx, name in enumerate(CLASS_NAMES):
            support = (sample_labels == class_idx).sum()
            if support == 0:
                continue
            recalls[name].append(((sample_preds == class_idx) & (sample_labels == class_idx)).sum() / support)
    out = {
        "accuracy": {"ci95": percentile_ci(accs)},
        "macro_f1": {"ci95": percentile_ci(macros)},
        "recall": {},
    }
    point = point_metrics(preds, labels)
    out["accuracy"]["point"] = point["accuracy"]
    out["macro_f1"]["point"] = point["macro_f1"]
    out["n"] = point["n"]
    for name in CLASS_NAMES:
        support = point["support"][name]
        row = {"point": point["recall"][name], "support": support}
        if support >= MIN_SLICE_N and recalls[name]:
            row["ci95"] = percentile_ci(np.asarray(recalls[name], dtype=np.float64))
        else:
            row["ci95"] = None
            row["note"] = f"support {support} < {MIN_SLICE_N}; CI skipped"
        out["recall"][name] = row
    return out


def slice_metrics(preds: np.ndarray, labels: np.ndarray, mask: np.ndarray, n_boot: int, seed: int) -> dict:
    if mask.sum() == 0:
        return {"n": 0}
    return bootstrap_metrics(preds[mask], labels[mask], n_boot=n_boot, seed=seed)


def image_ids_from_loader(loader) -> list[str]:
    ids = []
    for path, _ in loader.dataset.samples:
        ids.append(Path(path).stem)
    return ids


def fmt_ci(row: dict) -> str:
    point = row["point"]
    support = row.get("support", row.get("n"))
    ci = row.get("ci95")
    if point is None:
        return f"n={support}"
    if ci is None:
        return f"{point:.3f} (n={support}; CI skipped)"
    return f"{point:.3f} (n={support}; 95% CI {ci[0]:.3f}–{ci[1]:.3f})"


def print_block(title: str, block: dict) -> None:
    print(title)
    print(f"  n={block['n']}")
    print(
        f"  accuracy {block['accuracy']['point']:.4f} "
        f"(95% CI {block['accuracy']['ci95'][0]:.4f}–{block['accuracy']['ci95'][1]:.4f})"
    )
    print(
        f"  macro-F1 {block['macro_f1']['point']:.4f} "
        f"(95% CI {block['macro_f1']['ci95'][0]:.4f}–{block['macro_f1']['ci95'][1]:.4f})"
    )
    for name in CLASS_NAMES:
        print(f"  {name} recall {fmt_ci(block['recall'][name])}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, default=ROOT / "results" / "run2_metrics.json")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "run2_intervals.json")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--seed", type=int, default=BOOT_SEED)
    args = parser.parse_args()

    frozen = json.loads(args.metrics.read_text())
    loader = load_test_loader(args.data_dir, batch_size=32)
    pt_path = locate_pt(None)
    if pt_path is not None:
        print(f"Scoring hashed checkpoint {pt_path}", flush=True)
        _, probs, labels = score_pytorch(pt_path, loader)
        source = "pt"
        source_hash = FROZEN_PT_SHA256
    else:
        onnx_path = locate_onnx(None)
        print(f"Scoring Space ONNX {onnx_path}", flush=True)
        _, probs, labels = score_onnx(onnx_path, loader)
        source = "onnx"
        source_hash = SPACE_ONNX_SHA256
    preds = probs.argmax(axis=1)

    if abs(float((preds == labels).mean()) - frozen["test_accuracy"]) > 5e-4:
        raise SystemExit("Scored accuracy does not match the frozen snapshot.")

    image_ids = image_ids_from_loader(loader)
    meta = pd.read_csv(args.metadata)
    meta["image_id"] = meta["image_id"].astype(str)
    joined = pd.DataFrame({"image_id": image_ids, "label": labels, "pred": preds})
    joined = joined.merge(meta[["image_id", "dx_type", "lesion_id"]], on="image_id", how="left")
    missing_meta = int(joined["dx_type"].isna().sum())
    histo_mask = joined["dx_type"].eq("histo").to_numpy()
    other_mask = ~histo_mask

    overall = bootstrap_metrics(preds, labels, n_boot=args.n_boot, seed=args.seed)
    histo = slice_metrics(preds, labels, histo_mask, n_boot=args.n_boot, seed=args.seed)
    other = slice_metrics(preds, labels, other_mask, n_boot=args.n_boot, seed=args.seed + 1)

    n_raw = int(len(meta))
    n_unique = int(meta["lesion_id"].nunique())
    payload = {
        "checkpoint_sha256": FROZEN_PT_SHA256,
        "onnx_sha256": SPACE_ONNX_SHA256,
        "scored_from": source,
        "scored_sha256": source_hash,
        "n_boot": args.n_boot,
        "boot_seed": args.seed,
        "missing_metadata_rows": missing_meta,
        "dx_type_counts": {str(k): int(v) for k, v in joined["dx_type"].value_counts(dropna=False).items()},
        "dropped_duplicate_views": n_raw - n_unique,
        "raw_metadata_rows": n_raw,
        "unique_lesions": n_unique,
        "overall": overall,
        "histo": histo,
        "non_histo": other,
        "notes": (
            "Percentile bootstrap 95% CIs on the frozen seed-42 test split. "
            "histo is a label-quality slice, not a second clinical test. "
            "drop_duplicates(lesion_id) keeps one view per lesion, so the same lesion "
            "never appears in two folds."
        ),
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")

    print_block("Overall test", overall)
    print_block("dx_type == histo", histo)
    print_block("dx_type != histo", other)
    print(f"Wrote {args.out}")
    print(f"Dropped duplicate lesion views: {n_raw - n_unique} of {n_raw}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
