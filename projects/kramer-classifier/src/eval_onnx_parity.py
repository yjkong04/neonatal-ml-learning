"""Compare PyTorch and ONNX Runtime on the 1121 frozen Run 2 test images.

Fails if argmax disagrees, unless every disagreement is a documented logit tie.
The hashed .pt must be present. The public Space ONNX is the default ONNX file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from eval_run2 import (  # noqa: E402
    FROZEN_PT_SHA256,
    SPACE_ONNX_SHA256,
    ece_score,
    file_sha256,
    load_test_loader,
    locate_onnx,
    locate_pt,
    score_onnx,
    score_pytorch,
    summarize,
)

TIE_ATOL = 1e-4


def top_two(row: np.ndarray) -> tuple[int, int, float]:
    order = np.argsort(row)
    first = int(order[-1])
    second = int(order[-2])
    gap = float(row[first] - row[second])
    return first, second, gap


def disagreement_is_tie(
    pt_row: np.ndarray,
    onnx_row: np.ndarray,
    pt_cls: int,
    onnx_cls: int,
    atol: float = TIE_ATOL,
) -> bool:
    """A disagreement is a tie only when both models split the same top-two pair."""
    pt_top, pt_second, pt_gap = top_two(pt_row)
    onnx_top, onnx_second, onnx_gap = top_two(onnx_row)
    if pt_gap > atol or onnx_gap > atol:
        return False
    disagreed = {int(pt_cls), int(onnx_cls)}
    return disagreed == {pt_top, pt_second} == {onnx_top, onnx_second}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--onnx", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "run2_onnx_parity.json")
    args = parser.parse_args()

    pt_path = locate_pt(args.checkpoint)
    if pt_path is None:
        payload = {
            "checkpoint_sha256": FROZEN_PT_SHA256,
            "onnx_sha256": SPACE_ONNX_SHA256,
            "status": "blocked",
            "reason": (
                "Hashed best_model.pt is unpublished and absent from this checkout, "
                "so PyTorch vs ONNX parity cannot be measured. Space ONNX scoring "
                "still rebuilds the frozen test metrics via eval_run2.py."
            ),
        }
        args.out.write_text(json.dumps(payload, indent=2) + "\n")
        print(payload["reason"])
        print(f"Wrote {args.out}")
        return 0

    onnx_path = locate_onnx(args.onnx)
    loader = load_test_loader(args.data_dir, batch_size=32)
    pt_logits, pt_probs, labels = score_pytorch(pt_path, loader)
    onnx_logits, onnx_probs, onnx_labels = score_onnx(onnx_path, loader)
    if not np.array_equal(labels, onnx_labels):
        raise SystemExit("PyTorch and ONNX label order diverged.")

    max_abs = float(np.max(np.abs(pt_logits - onnx_logits)))
    pt_pred = pt_probs.argmax(axis=1)
    onnx_pred = onnx_probs.argmax(axis=1)
    disagree = np.where(pt_pred != onnx_pred)[0]
    tie_explained = []
    unexplained = []
    for idx in disagree.tolist():
        if disagreement_is_tie(
            pt_logits[idx],
            onnx_logits[idx],
            int(pt_pred[idx]),
            int(onnx_pred[idx]),
        ):
            tie_explained.append(int(idx))
        else:
            unexplained.append(int(idx))

    pt_summary = summarize(pt_probs, labels)
    onnx_summary = summarize(onnx_probs, labels)
    payload = {
        "checkpoint_sha256": file_sha256(pt_path),
        "onnx_sha256": file_sha256(onnx_path),
        "n_test": int(len(labels)),
        "max_abs_logit_delta": max_abs,
        "argmax_agree": bool(len(disagree) == 0),
        "n_argmax_disagree": int(len(disagree)),
        "n_tie_explained": len(tie_explained),
        "n_unexplained_disagree": len(unexplained),
        "pytorch": {
            "accuracy": pt_summary["test_accuracy"],
            "ece_raw": pt_summary["ece_raw"],
        },
        "onnx": {
            "accuracy": onnx_summary["test_accuracy"],
            "ece_raw": onnx_summary["ece_raw"],
        },
        "status": "pass" if not unexplained else "fail",
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    if unexplained:
        raise SystemExit(f"Argmax disagreed on {len(unexplained)} test images without a logit tie.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
