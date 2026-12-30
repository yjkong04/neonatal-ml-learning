"""Golden-image check: torchvision eval transforms vs the Space preprocess.js path."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data import get_transforms  # noqa: E402

NODE_RUNNER = r"""
const fs = require('fs');
const vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const ctx = { console, globalThis: {} };
ctx.globalThis = ctx;
vm.createContext(ctx);
vm.runInContext(src, ctx);
const meta = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const rgb = new Uint8Array(fs.readFileSync(process.argv[4]));
const out = ctx.JaundicePreprocess.preprocess(rgb, meta.width, meta.height);
fs.writeFileSync(process.argv[5], Buffer.from(out.tensor.buffer));
"""


def torchvision_tensor(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    tensor = get_transforms(train=False)(image)
    return tensor.numpy().astype(np.float32)


def js_tensor(path: Path, preprocess_js: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    rgb = np.asarray(image, dtype=np.uint8)
    height, width = rgb.shape[:2]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        raw_path = tmp_path / "image.rgb"
        meta_path = tmp_path / "meta.json"
        out_path = tmp_path / "tensor.f32"
        runner_path = tmp_path / "run.js"
        raw_path.write_bytes(rgb.tobytes())
        meta_path.write_text(json.dumps({"width": width, "height": height}))
        runner_path.write_text(NODE_RUNNER)
        subprocess.run(
            ["node", str(runner_path), str(preprocess_js), str(meta_path), str(raw_path), str(out_path)],
            check=True,
        )
        tensor = np.fromfile(out_path, dtype=np.float32).reshape(3, 224, 224)
    return tensor


def pick_images(data_dir: Path, n: int) -> list[Path]:
    images = sorted((data_dir / "test").rglob("*.jpg"))
    if len(images) < n:
        raise SystemExit(f"Need {n} test images under {data_dir / 'test'}")
    step = max(1, len(images) // n)
    return images[::step][:n]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--preprocess", type=Path, default=ROOT / "space" / "preprocess.js")
    parser.add_argument("--n", type=int, default=7)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "run2_preprocess_parity.json")
    args = parser.parse_args()

    if not args.preprocess.exists():
        raise SystemExit(f"Missing {args.preprocess}")

    rows = []
    max_abs = 0.0
    for path in pick_images(args.data_dir, args.n):
        tv = torchvision_tensor(path)
        js = js_tensor(path, args.preprocess)
        delta = float(np.max(np.abs(tv - js)))
        max_abs = max(max_abs, delta)
        rows.append({"image": path.name, "max_abs_delta": delta})
        print(f"{path.name}: max-abs {delta:.6g}", flush=True)

    payload = {
        "n_images": len(rows),
        "max_abs_tensor_delta": max_abs,
        "images": rows,
        "note": (
            "torchvision eval transforms vs the committed Space preprocess.js. "
            "Pillow and the hand-written bilinear path can still differ on some sizes."
        ),
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
