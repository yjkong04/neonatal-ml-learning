"""Score frozen Run 2 once and cache logits for later audits.

Cache files are gitignored (`*.npz`). Rebuild with this script.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data import get_dataloaders  # noqa: E402
from eval_run2 import (  # noqa: E402
    FROZEN_PT_SHA256,
    SPACE_ONNX_SHA256,
    locate_onnx,
    locate_pt,
    score_onnx,
    score_pytorch,
)


def score_split(loader, pt_path, onnx_path):
    if pt_path is not None:
        logits, probs, labels = score_pytorch(pt_path, loader)
    else:
        logits, probs, labels = score_onnx(onnx_path, loader)
    image_ids = [Path(path).stem for path, _ in loader.dataset.samples]
    return logits, probs, labels, np.asarray(image_ids)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "run2_logits.npz")
    args = parser.parse_args()

    train_loader, val_loader, test_loader = get_dataloaders(str(args.data_dir), batch_size=32)
    del train_loader
    pt_path = locate_pt(None)
    onnx_path = None if pt_path is not None else locate_onnx(None)
    if pt_path is not None:
        scored_from, scored_sha256 = "pt", FROZEN_PT_SHA256
        print(f"Scoring hashed checkpoint {pt_path}", flush=True)
    else:
        scored_from, scored_sha256 = "onnx", SPACE_ONNX_SHA256
        print(f"Scoring Space ONNX {onnx_path}", flush=True)
    print("Scoring val", flush=True)
    val_logits, val_probs, val_labels, val_ids = score_split(val_loader, pt_path, onnx_path)
    print("Scoring test", flush=True)
    test_logits, test_probs, test_labels, test_ids = score_split(test_loader, pt_path, onnx_path)
    np.savez(
        args.out,
        val_logits=val_logits,
        val_probs=val_probs,
        val_labels=val_labels,
        val_ids=val_ids,
        test_logits=test_logits,
        test_probs=test_probs,
        test_labels=test_labels,
        test_ids=test_ids,
        scored_from=np.asarray(scored_from),
        scored_sha256=np.asarray(scored_sha256),
    )
    print(f"Wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
