"""Retrain the class-weighted setup and run one small backbone ablation.

Selects each checkpoint by validation macro-F1, then scores the held-out test
set once. The frozen Run 2 snapshot (test accuracy 0.7029) stays the baseline
row and is not overwritten. Use --epochs and --id-suffix when a shorter shared
budget is the honest comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data import get_dataloaders  # noqa: E402
from eval_intervals import bootstrap_metrics  # noqa: E402
from eval_run2 import CLASS_NAMES, FROZEN_PT_SHA256  # noqa: E402
from model import build_model, unfreeze_last_block  # noqa: E402
from train_macro_f1 import class_weights_from_loader, train_select_macro_f1  # noqa: E402

SEED = 42
EPOCHS = 5
LR = 1e-3
BATCH_SIZE = 32

RUNS = [
    {
        "id": "frozen_resnet50_macro_f1",
        "backbone": "resnet50",
        "freeze_backbone": True,
        "unfreeze_last_block": False,
        "label": "frozen ResNet50, class-weighted, select by val macro-F1",
    },
    {
        "id": "last_block_resnet50_macro_f1",
        "backbone": "resnet50",
        "freeze_backbone": True,
        "unfreeze_last_block": True,
        "label": "ResNet50 last-block unfreeze, class-weighted, select by val macro-F1",
    },
    {
        "id": "frozen_efficientnet_b0_macro_f1",
        "backbone": "efficientnet_b0",
        "freeze_backbone": True,
        "unfreeze_last_block": False,
        "label": "frozen EfficientNet-B0, class-weighted, select by val macro-F1",
    },
]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def default_epoch_budget_note(epochs: int) -> str:
    """Describe the epoch budget when --epoch-note is omitted."""
    if epochs == EPOCHS:
        return (
            "Five epochs matches notebook 02. That budget may be short for last-block unfreeze; "
            "the budget was kept fixed rather than trained longer."
        )
    unit = "epoch" if epochs == 1 else "epochs"
    return (
        f"{epochs} {unit} used as the shared budget for this invocation. "
        "The notebook 02 five-epoch budget is the default when --epochs is omitted."
    )


def build_run_model(spec: dict):
    model = build_model(
        num_classes=len(CLASS_NAMES),
        backbone=spec["backbone"],
        freeze_backbone=spec["freeze_backbone"],
    )
    if spec["unfreeze_last_block"]:
        unfreeze_last_block(model, spec["backbone"])
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"{spec['id']}: trainable {n_trainable} / {n_total}", flush=True)
    return model


def score_checkpoint(checkpoint: Path, backbone: str, loader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    device = torch.device("cpu")
    model = build_model(num_classes=len(CLASS_NAMES), backbone=backbone, freeze_backbone=True)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    logits_all, labels_all = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits_all.append(model(images.to(device)).cpu().numpy())
            labels_all.append(labels.numpy())
    logits = np.concatenate(logits_all)
    labels = np.concatenate(labels_all)
    return logits, logits.argmax(axis=1), labels


def frozen_baseline_row(metrics_path: Path, intervals_path: Path) -> dict:
    frozen = json.loads(metrics_path.read_text())
    intervals = json.loads(intervals_path.read_text()) if intervals_path.exists() else None
    row = {
        "id": "frozen_run2_baseline",
        "label": "frozen Run 2 snapshot, class-weighted, selected by val accuracy",
        "selection_metric": "val_accuracy",
        "checkpoint_sha256": frozen["checkpoint_sha256"],
        "test_accuracy": frozen["test_accuracy"],
        "macro_f1": frozen["macro_f1"],
        "df_recall": frozen["per_class"]["df"]["recall"],
        "df_support": frozen["per_class"]["df"]["support"],
        "vasc_recall": frozen["per_class"]["vasc"]["recall"],
        "vasc_support": frozen["per_class"]["vasc"]["support"],
        "n_test": frozen["n_test"],
        "n_test_correct": frozen["n_test_correct"],
        "note": "Published baseline. Not replaced by the ablation runs.",
    }
    if intervals is not None:
        row["accuracy_ci95"] = intervals["overall"]["accuracy"]["ci95"]
        row["macro_f1_ci95"] = intervals["overall"]["macro_f1"]["ci95"]
        row["df_recall_ci95"] = intervals["overall"]["recall"]["df"]["ci95"]
        row["vasc_recall_ci95"] = intervals["overall"]["recall"]["vasc"]["ci95"]
    return row


def summarize_run(spec: dict, history: dict, checkpoint: Path, preds, labels, n_boot: int) -> dict:
    intervals = bootstrap_metrics(preds, labels, n_boot=n_boot, seed=SEED)
    per_class = {}
    for idx, name in enumerate(CLASS_NAMES):
        support = int((labels == idx).sum())
        tp = int(((preds == idx) & (labels == idx)).sum())
        per_class[name] = {
            "recall": float(tp / support) if support else 0.0,
            "support": support,
            "ci95": intervals["recall"][name].get("ci95"),
        }
    return {
        "id": spec["id"],
        "label": spec["label"],
        "epochs": spec.get("epochs"),
        "backbone": spec["backbone"],
        "selection_metric": "val_macro_f1",
        "best_epoch_by_macro_f1": history["best_epoch_by_macro_f1"],
        "best_epoch_by_val_acc": history["best_epoch_by_val_acc"],
        "best_val_macro_f1": history["best_val_macro_f1"],
        "best_val_acc_during_run": history["best_val_acc"],
        "val_acc_history": history["val_acc"],
        "val_macro_f1_history": history["val_macro_f1"],
        "checkpoint_sha256": file_sha256(checkpoint),
        "n_test": int(len(labels)),
        "n_test_correct": int((preds == labels).sum()),
        "test_accuracy": float((preds == labels).mean()),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "accuracy_ci95": intervals["accuracy"]["ci95"],
        "macro_f1_ci95": intervals["macro_f1"]["ci95"],
        "df_recall": per_class["df"]["recall"],
        "df_support": per_class["df"]["support"],
        "df_recall_ci95": per_class["df"]["ci95"],
        "vasc_recall": per_class["vasc"]["recall"],
        "vasc_support": per_class["vasc"]["support"],
        "vasc_recall_ci95": per_class["vasc"]["ci95"],
        "per_class": per_class,
        "history": history,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "ablation")
    parser.add_argument("--metrics", type=Path, default=ROOT / "results" / "run2_metrics.json")
    parser.add_argument("--intervals", type=Path, default=ROOT / "results" / "run2_intervals.json")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--only", choices=[run["id"] for run in RUNS], default=None)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument(
        "--epoch-note",
        default=None,
        help="Why this epoch count was used. Stored in ablation_table.json.",
    )
    parser.add_argument(
        "--id-suffix",
        default="",
        help="Appended to the run id and artifact names, so a shorter budget does not overwrite a finished row.",
    )
    args = parser.parse_args()

    frozen = json.loads(args.metrics.read_text())
    if frozen.get("checkpoint_sha256") != FROZEN_PT_SHA256:
        raise SystemExit("Refusing to run: run2_metrics.json is not the frozen snapshot.")
    if abs(frozen["test_accuracy"] - 0.7029438001784122) > 1e-12:
        raise SystemExit("Refusing to run: frozen test accuracy is not 0.7029.")

    set_seed(SEED)
    train_loader, val_loader, test_loader = get_dataloaders(str(args.data_dir), batch_size=BATCH_SIZE)
    if train_loader.dataset.classes != CLASS_NAMES:
        raise SystemExit(f"Unexpected class order {train_loader.dataset.classes}")
    weights = class_weights_from_loader(train_loader, len(CLASS_NAMES))
    print("Class weights:", {name: float(weights[i]) for i, name in enumerate(CLASS_NAMES)}, flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = [frozen_baseline_row(args.metrics, args.intervals)]
    selected = RUNS if args.only is None else [run for run in RUNS if run["id"] == args.only]

    for spec in selected:
        spec = dict(spec)
        spec["id"] = spec["id"] + args.id_suffix
        spec["epochs"] = args.epochs
        if args.id_suffix:
            spec["label"] = spec["label"] + f" ({args.epochs} epoch{'s' if args.epochs != 1 else ''})"
        print(f"\n=== {spec['label']} ===", flush=True)
        set_seed(SEED)
        model = build_run_model(spec)
        ckpt = args.out_dir / f"{spec['id']}.pt"
        history = train_select_macro_f1(
            model,
            train_loader,
            val_loader,
            class_weights=weights,
            epochs=args.epochs,
            lr=LR,
            save_path=ckpt,
            log_path=args.out_dir / f"{spec['id']}_history.json",
        )
        print(f"Scoring {spec['id']} once on the held-out test set", flush=True)
        _, preds, labels = score_checkpoint(ckpt, spec["backbone"], test_loader)
        np.savez(args.out_dir / f"{spec['id']}_test_preds.npz", preds=preds, labels=labels)
        row = summarize_run(spec, history, ckpt, preds, labels, args.n_boot)
        rows.append(row)
        print(
            f"{spec['id']}: test acc {row['test_accuracy']:.4f} macro-F1 {row['macro_f1']:.4f} "
            f"df recall {row['df_recall']:.3f} vasc recall {row['vasc_recall']:.3f}",
            flush=True,
        )

    payload = {
        "baseline_checkpoint_sha256": FROZEN_PT_SHA256,
        "baseline_test_accuracy": frozen["test_accuracy"],
        "epochs": args.epochs,
        "lr": LR,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "epoch_budget_note": args.epoch_note or default_epoch_budget_note(args.epochs),
        "rows": rows,
    }
    out_json = args.out_dir / "ablation_table.json"
    # Keep previously finished rows if this invocation trained only one model.
    if out_json.exists():
        previous = json.loads(out_json.read_text())
        kept = [row for row in previous.get("rows", []) if row["id"] not in {r["id"] for r in rows}]
        payload["rows"] = kept + rows
        payload["rows"] = sorted(
            payload["rows"],
            key=lambda row: 0 if row["id"] == "frozen_run2_baseline" else 1,
        )
        finished = {row["id"] for row in payload["rows"]}
        incomplete = {
            key: value
            for key, value in previous.get("incomplete", {}).items()
            if key not in finished
        }
        if incomplete:
            payload["incomplete"] = incomplete
        if previous.get("epochs") != args.epochs and "epochs" in previous:
            payload["previous_epoch_budget"] = previous.get("epochs")
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
