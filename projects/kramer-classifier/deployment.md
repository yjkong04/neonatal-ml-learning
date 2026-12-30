# ONNX export, parity, and INT8

This is a 7-class HAM10000 dermoscopy learning demo. The frozen Run 2 snapshot stays the published model: test accuracy 0.7029, macro-F1 0.4732, raw ECE 0.0883. Checkpoint SHA-256 `c8995f7ac3884ccdfafc23a8e030546f2b368a3cf10004d5f802dc4193ab91f9`. Space ONNX SHA-256 `73a742d9661492730211a131436c00165256ebf277e4136a00df7326dce53feb`.

## Export and parity

`python3 src/export_onnx.py` writes an FP32 ONNX from the hashed `.pt`. That `.pt` is gitignored and unpublished, so this checkout cannot export or run PyTorch vs ONNX parity. `results/run2_onnx_parity.json` records that block. `python3 src/eval_run2.py` still rebuilds the frozen test metrics from the public Space ONNX.

## Preprocess check

`python3 src/check_preprocess.py` compares torchvision eval transforms with `space/preprocess.js` on 7 test JPEGs. Max-abs tensor delta was **4.8e-7**. See `results/run2_preprocess_parity.json`.

## INT8

Dynamic quantization (`quantize_dynamic`, QInt8) of the Space FP32 ONNX:

| model | size | CPU median latency | test accuracy | macro-F1 | raw ECE |
|---|---|---|---|---|---|
| FP32 Space ONNX | 94.0 MB | 372 ms | 0.7029 | 0.4732 | 0.0883 |
| INT8 dynamic | 23.7 MB | 1871 ms | 0.7092 | 0.3589 | 0.0895 |

INT8 SHA-256 `b349ad4f5aeeb3978ec5ac39c09d89cae2f509b07a257f1b106ec1b660da9194`. Argmax disagreed with FP32 on 387 / 1121 test images. Accuracy ticked up while macro-F1 fell. Latency is CPU ONNX Runtime, batch size 1. WASM latency was not measured. `*.onnx` stays gitignored. Numbers: `results/run2_int8.json`.

## Space front-end

The repo copy lives in `space/`: `app.js`, `preprocess.js`, `index.html`, and the stylesheets. The live Hub page is unchanged. This environment has no Hugging Face write token.
