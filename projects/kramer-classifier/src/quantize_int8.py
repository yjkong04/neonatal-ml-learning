"""Dynamic INT8 quantization of the frozen Run 2 ONNX model.

Reports size, CPU latency, test accuracy, and ECE against the FP32 Space ONNX.
WASM latency is not measured here.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from eval_run2 import (  # noqa: E402
    SPACE_ONNX_SHA256,
    ece_score,
    file_sha256,
    load_test_loader,
    locate_onnx,
    score_onnx,
    summarize,
)


def cpu_latency_ms(onnx_path: Path, loader, n_warmup: int = 4, n_timed: int = 32) -> dict:
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    batch = next(iter(loader))[0].numpy()
    one = batch[:1]
    for _ in range(n_warmup):
        session.run(None, {input_name: one})
    times = []
    for _ in range(n_timed):
        t0 = time.perf_counter()
        session.run(None, {input_name: one})
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "batch_size": 1,
        "n_timed": n_timed,
        "median_ms": float(np.median(times)),
        "mean_ms": float(np.mean(times)),
        "provider": "CPUExecutionProvider",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--onnx", type=Path, default=None)
    parser.add_argument("--out-model", type=Path, default=ROOT / "results" / "run2_int8.onnx")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "run2_int8.json")
    args = parser.parse_args()

    fp32_path = locate_onnx(args.onnx)
    args.out_model.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(str(fp32_path), str(args.out_model), weight_type=QuantType.QInt8)

    loader = load_test_loader(args.data_dir, batch_size=32)
    _, fp32_probs, labels = score_onnx(fp32_path, loader)
    _, int8_probs, int8_labels = score_onnx(args.out_model, loader)
    if not np.array_equal(labels, int8_labels):
        raise SystemExit("INT8 label order diverged.")

    fp32 = summarize(fp32_probs, labels)
    int8 = summarize(int8_probs, labels)
    payload = {
        "quantization": "dynamic",
        "weight_type": "QInt8",
        "fp32_onnx_sha256": file_sha256(fp32_path),
        "fp32_matches_space": file_sha256(fp32_path) == SPACE_ONNX_SHA256,
        "int8_onnx_sha256": file_sha256(args.out_model),
        "fp32_bytes": fp32_path.stat().st_size,
        "int8_bytes": args.out_model.stat().st_size,
        "fp32": {
            "accuracy": fp32["test_accuracy"],
            "macro_f1": fp32["macro_f1"],
            "ece_raw": fp32["ece_raw"],
            "latency": cpu_latency_ms(fp32_path, loader),
        },
        "int8": {
            "accuracy": int8["test_accuracy"],
            "macro_f1": int8["macro_f1"],
            "ece_raw": int8["ece_raw"],
            "latency": cpu_latency_ms(args.out_model, loader),
        },
        "argmax_agree": bool(np.array_equal(fp32["preds"], int8["preds"])),
        "n_argmax_disagree": int((fp32["preds"] != int8["preds"]).sum()),
        "wasm_latency": None,
        "wasm_note": "WASM latency was not measured; CPU ONNX Runtime is the fallback.",
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
