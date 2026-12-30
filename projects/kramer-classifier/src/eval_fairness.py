"""Metadata fairness tables and a skin-ring luminance check for frozen Run 2.

HAM10000 ships age, sex, and localization. It does not ship Fitzpatrick labels
and it is adult dermoscopy, not neonatal photos. This script scores the frozen
checkpoint, joins those covariates, and compares full-frame luminance tertiles
with a peripheral skin-ring measurement. Missing metadata is counted.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from eval_intervals import MIN_SLICE_N, bootstrap_metrics, image_ids_from_loader  # noqa: E402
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

MIN_GROUP_N = 30
RING_FRACTION = 0.12


def _cache_text(cache, key: str) -> str:
    value = np.asarray(cache[key])
    if value.shape == ():
        return str(value.item())
    return str(value.reshape(-1)[0])


def provenance_from_cache(cache) -> tuple[str, str]:
    """Return the model that produced the cache, not a hardcoded ONNX label."""
    files = set(cache.files)
    if "scored_from" in files and "scored_sha256" in files:
        source = _cache_text(cache, "scored_from")
        digest = _cache_text(cache, "scored_sha256")
        if source not in {"pt", "onnx"}:
            raise SystemExit(f"Cache scored_from must be pt or onnx, got {source!r}.")
        expected = FROZEN_PT_SHA256 if source == "pt" else SPACE_ONNX_SHA256
        if digest != expected:
            raise SystemExit(
                f"Cache scored_sha256 {digest} does not match the frozen {source} hash {expected}."
            )
        return source, digest
    # Older caches omitted provenance. score_cache.py uses the hashed .pt whenever it is present.
    if locate_pt(None) is not None:
        raise SystemExit(
            "Cache is missing scored_from/scored_sha256, and the hashed .pt is present. "
            "Rebuild with score_cache.py so fairness provenance is recorded."
        )
    return "onnx", SPACE_ONNX_SHA256


def mean_luminance_array(arr: np.ndarray) -> float:
    rgb = arr.astype(np.float32) / 255.0
    return float(0.299 * rgb[..., 0].mean() + 0.587 * rgb[..., 1].mean() + 0.114 * rgb[..., 2].mean())


def full_frame_luminance(path: Path) -> float:
    arr = np.asarray(Image.open(path).convert("RGB"))
    return mean_luminance_array(arr)


def skin_ring_luminance(path: Path, fraction: float = RING_FRACTION) -> float:
    """Mean luminance on a peripheral ring. Dermoscopy crops can still exclude most skin."""
    arr = np.asarray(Image.open(path).convert("RGB"))
    height, width = arr.shape[:2]
    band = max(1, int(round(min(height, width) * fraction)))
    mask = np.zeros((height, width), dtype=bool)
    mask[:band, :] = True
    mask[-band:, :] = True
    mask[:, :band] = True
    mask[:, -band:] = True
    return mean_luminance_array(arr[mask])


def age_band(value) -> str:
    if pd.isna(value):
        return "missing"
    age = float(value)
    if age < 40:
        return "<40"
    if age <= 60:
        return "40-60"
    return ">60"


def tertile_labels(values: np.ndarray) -> tuple[np.ndarray, list[float]]:
    edges = np.quantile(values, [1 / 3, 2 / 3]).tolist()
    labels = np.where(values <= edges[0], "dark", np.where(values <= edges[1], "medium", "light"))
    return labels, edges


def group_table(preds, labels, groups, n_boot: int, seed: int) -> dict:
    table = {}
    for name in sorted(pd.unique(groups), key=lambda x: str(x)):
        mask = groups == name
        n = int(mask.sum())
        row = {
            "n": n,
            "accuracy": float((preds[mask] == labels[mask]).mean()) if n else None,
            "macro_f1": float(f1_score(labels[mask], preds[mask], average="macro", zero_division=0)) if n else None,
            "recall": {},
        }
        if n >= MIN_GROUP_N:
            boot = bootstrap_metrics(preds[mask], labels[mask], n_boot=n_boot, seed=seed)
            row["accuracy_ci95"] = boot["accuracy"]["ci95"]
            row["macro_f1_ci95"] = boot["macro_f1"]["ci95"]
        else:
            row["accuracy_ci95"] = None
            row["macro_f1_ci95"] = None
            row["ci_note"] = f"n={n} < {MIN_GROUP_N}; accuracy CI skipped"
        for idx, class_name in enumerate(CLASS_NAMES):
            support = int(((labels == idx) & mask).sum())
            if support == 0:
                row["recall"][class_name] = {"recall": None, "support": 0}
                continue
            recall = float((((preds == idx) & (labels == idx) & mask).sum()) / support)
            cell = {"recall": recall, "support": support}
            if support < MIN_SLICE_N:
                cell["ci95"] = None
                cell["note"] = f"support {support} < {MIN_SLICE_N}; CI skipped"
            row["recall"][class_name] = cell
        table[str(name)] = row
    return table


def tertile_table(preds, labels, bins, n_boot: int, seed: int) -> dict:
    table = {}
    accs = []
    for name in ("dark", "medium", "light"):
        mask = bins == name
        n = int(mask.sum())
        acc = float((preds[mask] == labels[mask]).mean()) if n else None
        row = {"n": n, "accuracy": acc}
        if n >= MIN_GROUP_N:
            boot = bootstrap_metrics(preds[mask], labels[mask], n_boot=n_boot, seed=seed)
            row["accuracy_ci95"] = boot["accuracy"]["ci95"]
        else:
            row["accuracy_ci95"] = None
        table[name] = row
        if acc is not None:
            accs.append(acc)
    table["gap"] = float(max(accs) - min(accs)) if accs else None
    return table


def print_group(title: str, table: dict) -> None:
    print(title)
    for name, row in table.items():
        acc = row["accuracy"]
        ci = row.get("accuracy_ci95")
        ci_txt = f" CI {ci[0]:.3f}-{ci[1]:.3f}" if ci else ""
        print(f"  {name}: n={row['n']} acc={acc:.3f}{ci_txt}" if acc is not None else f"  {name}: n=0")
        recalls = []
        for class_name in CLASS_NAMES:
            cell = row["recall"][class_name]
            if cell["support"]:
                recalls.append(f"{class_name} {cell['recall']:.2f}/{cell['support']}")
        print("   ", ", ".join(recalls))


def maybe_fairlearn(preds, labels, sex) -> dict | None:
    try:
        from fairlearn.metrics import MetricFrame, accuracy_score_group_min
    except ImportError:
        return None
    frame = MetricFrame(
        metrics={"accuracy": lambda y_true, y_pred: float((y_true == y_pred).mean())},
        y_true=labels,
        y_pred=preds,
        sensitive_features=sex,
    )
    return {
        "by_sex_accuracy": {str(k): float(v) for k, v in frame.by_group["accuracy"].items()},
        "overall_accuracy": float(frame.overall["accuracy"]),
        "min_group_accuracy": float(accuracy_score_group_min(labels, preds, sensitive_features=sex)),
        "note": "fairlearn MetricFrame on sex. Accuracy only; no new fairness definition.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, default=ROOT / "results" / "run2_metrics.json")
    parser.add_argument("--cache", type=Path, default=ROOT / "results" / "run2_logits.npz")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "run2_fairness_metadata.json")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    frozen = json.loads(args.metrics.read_text())
    if frozen.get("checkpoint_sha256") != FROZEN_PT_SHA256:
        raise SystemExit("run2_metrics.json is not the frozen snapshot.")

    loader = load_test_loader(args.data_dir, batch_size=32)
    image_ids = image_ids_from_loader(loader)
    paths = [Path(path) for path, _ in loader.dataset.samples]

    if args.cache.exists():
        cache = np.load(args.cache, allow_pickle=True)
        labels = cache["test_labels"]
        preds = cache["test_probs"].argmax(axis=1)
        cached_ids = [str(x) for x in cache["test_ids"]]
        if cached_ids != image_ids:
            raise SystemExit("Cached test ids do not match the current test loader order.")
        source, source_hash = provenance_from_cache(cache)
    else:
        pt_path = locate_pt(None)
        if pt_path is not None:
            _, probs, labels = score_pytorch(pt_path, loader)
            source, source_hash = "pt", FROZEN_PT_SHA256
        else:
            onnx_path = locate_onnx(None)
            _, probs, labels = score_onnx(onnx_path, loader)
            source, source_hash = "onnx", SPACE_ONNX_SHA256
        preds = probs.argmax(axis=1)

    if abs(float((preds == labels).mean()) - frozen["test_accuracy"]) > 5e-4:
        raise SystemExit("Scored accuracy does not match the frozen snapshot.")

    meta = pd.read_csv(args.metadata)
    meta["image_id"] = meta["image_id"].astype(str)
    joined = pd.DataFrame({"image_id": image_ids, "label": labels, "pred": preds, "path": [str(p) for p in paths]})
    joined = joined.merge(meta[["image_id", "age", "sex", "localization"]], on="image_id", how="left")
    missing_join = int(joined["sex"].isna().sum())
    joined["sex"] = joined["sex"].fillna("missing")
    joined["localization"] = joined["localization"].fillna("missing")
    joined["age_band"] = joined["age"].map(age_band)

    print("Computing full-frame and skin-ring luminance", flush=True)
    full = np.array([full_frame_luminance(Path(p)) for p in joined["path"]])
    ring = np.array([skin_ring_luminance(Path(p)) for p in joined["path"]])
    full_bins, full_edges = tertile_labels(full)
    ring_bins, ring_edges = tertile_labels(ring)

    sex_table = group_table(preds, labels, joined["sex"].to_numpy(), args.n_boot, 42)
    age_table = group_table(preds, labels, joined["age_band"].to_numpy(), args.n_boot, 43)
    loc_table = group_table(preds, labels, joined["localization"].to_numpy(), args.n_boot, 44)
    full_table = tertile_table(preds, labels, full_bins, args.n_boot, 45)
    ring_table = tertile_table(preds, labels, ring_bins, args.n_boot, 46)

    payload = {
        "checkpoint_sha256": FROZEN_PT_SHA256,
        "onnx_sha256": SPACE_ONNX_SHA256,
        "scored_from": source,
        "scored_sha256": source_hash,
        "n_test": int(len(labels)),
        "caveat": (
            "Not a Fitzpatrick audit and not a neonatal audit. HAM10000 is adult "
            "dermoscopy. Age, sex, and localization are the covariates the dataset ships. "
            "Full-frame brightness mostly tracks lesion color. The skin-ring measurement "
            "is still a proxy: dermoscopy crops can exclude most surrounding skin."
        ),
        "missing": {
            "unjoined_rows": missing_join,
            "age_missing": int(joined["age"].isna().sum()),
            "sex_unknown_or_missing": int(joined["sex"].isin(["unknown", "missing"]).sum()),
            "localization_unknown_or_missing": int(joined["localization"].isin(["unknown", "missing"]).sum()),
        },
        "sex": sex_table,
        "age_band": age_table,
        "localization": loc_table,
        "full_frame_luminance": {
            "edges": full_edges,
            "bins": full_table,
            "frozen_readme_gap": frozen.get("brightness_gap"),
        },
        "skin_ring_luminance": {
            "ring_fraction": RING_FRACTION,
            "edges": ring_edges,
            "bins": ring_table,
        },
        "fairlearn_sex": maybe_fairlearn(preds, labels, joined["sex"].to_numpy()),
        "n_boot": args.n_boot,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")

    print_group("Sex", sex_table)
    print_group("Age band", age_table)
    print_group("Localization", loc_table)
    print("Full-frame tertiles", json.dumps(full_table, indent=2))
    print("Skin-ring tertiles", json.dumps(ring_table, indent=2))
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
