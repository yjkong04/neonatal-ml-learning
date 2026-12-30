"""Export the frozen Run 2 PyTorch checkpoint to FP32 ONNX.

The hashed .pt is gitignored. This script refuses to export a checkpoint whose
SHA-256 does not match the frozen snapshot.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from eval_run2 import CLASS_NAMES, FROZEN_PT_SHA256, locate_pt  # noqa: E402
from model import build_model  # noqa: E402


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "run2_export.onnx")
    parser.add_argument("--meta", type=Path, default=ROOT / "results" / "run2_onnx_export.json")
    args = parser.parse_args()

    checkpoint = locate_pt(args.checkpoint)
    if checkpoint is None:
        raise SystemExit(
            "Hashed results/v2/best_model.pt is missing. Export needs the frozen "
            f"checkpoint SHA-256 {FROZEN_PT_SHA256}. The public Space ONNX is a "
            "separate published file and is not rewritten by this script."
        )

    model = build_model(num_classes=len(CLASS_NAMES), backbone="resnet50", freeze_backbone=True)
    state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    dummy = torch.randn(1, 3, 224, 224)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(args.out),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    payload = {
        "checkpoint_sha256": FROZEN_PT_SHA256,
        "onnx_path": str(args.out),
        "onnx_sha256": file_sha256(args.out),
        "onnx_bytes": args.out.stat().st_size,
        "opset": 17,
        "note": "FP32 export of the frozen Run 2 .pt. *.onnx stays gitignored.",
    }
    args.meta.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
