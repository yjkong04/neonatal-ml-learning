// Preprocessing that mirrors torchvision's eval transforms used at training time:
//   transforms.Resize(256)  -> Pillow bilinear resize, shorter side to 256
//   transforms.CenterCrop(224)
//   transforms.ToTensor()   -> [0, 1]
//   transforms.Normalize(ImageNet mean, std)
// Pillow's 8-bit bilinear resampling is reimplemented (two-pass, fixed-point
// coefficients) so browser results match the PyTorch pipeline closely.
(function (root) {
  const PRECISION_BITS = 32 - 8 - 2;

  function bilinear(x) {
    if (x < 0.0) x = -x;
    return x < 1.0 ? 1.0 - x : 0.0;
  }

  function clip8(v) {
    // Pillow: clip8_lookups[in >> PRECISION_BITS], clamped to [0, 255]
    const i = v >> PRECISION_BITS;
    return i < 0 ? 0 : i > 255 ? 255 : i;
  }

  function precomputeCoeffs(inSize, outSize) {
    const scale = inSize / outSize;
    const filterscale = scale < 1.0 ? 1.0 : scale;
    const support = 1.0 * filterscale;
    const ksize = Math.ceil(support) * 2 + 1;
    const bounds = new Int32Array(outSize * 2);
    const kk = new Int32Array(outSize * ksize);
    const inv = 1.0 / filterscale;
    for (let xx = 0; xx < outSize; xx++) {
      const center = (xx + 0.5) * scale;
      let ww = 0.0;
      let xmin = Math.trunc(center - support + 0.5);
      if (xmin < 0) xmin = 0;
      let xmax = Math.trunc(center + support + 0.5);
      if (xmax > inSize) xmax = inSize;
      xmax -= xmin;
      const k = new Float64Array(ksize);
      for (let x = 0; x < xmax; x++) {
        const w = bilinear((x + xmin - center + 0.5) * inv);
        k[x] = w;
        ww += w;
      }
      if (ww !== 0.0) for (let x = 0; x < xmax; x++) k[x] /= ww;
      for (let x = 0; x < ksize; x++) {
        const v = k[x];
        kk[xx * ksize + x] = v < 0
          ? Math.trunc(-0.5 + v * (1 << PRECISION_BITS))
          : Math.trunc(0.5 + v * (1 << PRECISION_BITS));
      }
      bounds[xx * 2] = xmin;
      bounds[xx * 2 + 1] = xmax;
    }
    return { ksize, bounds, kk };
  }

  // Horizontal pass: src (sw x sh, RGB) -> dst (dw x sh)
  function resampleHorizontal(src, sw, sh, dw, rowOffset, rows) {
    const { ksize, bounds, kk } = precomputeCoeffs(sw, dw);
    const dst = new Uint8Array(dw * rows * 3);
    const round = 1 << (PRECISION_BITS - 1);
    for (let yy = 0; yy < rows; yy++) {
      const srcRow = (yy + rowOffset) * sw * 3;
      for (let xx = 0; xx < dw; xx++) {
        const xmin = bounds[xx * 2], xmax = bounds[xx * 2 + 1];
        let s0 = round, s1 = round, s2 = round;
        for (let x = 0; x < xmax; x++) {
          const c = kk[xx * ksize + x];
          const p = srcRow + (x + xmin) * 3;
          s0 += src[p] * c;
          s1 += src[p + 1] * c;
          s2 += src[p + 2] * c;
        }
        const o = (yy * dw + xx) * 3;
        dst[o] = clip8(s0); dst[o + 1] = clip8(s1); dst[o + 2] = clip8(s2);
      }
    }
    return dst;
  }

  // Vertical pass: src (w x sh, RGB) -> dst (w x dh)
  function resampleVertical(src, w, sh, dh) {
    const { ksize, bounds, kk } = precomputeCoeffs(sh, dh);
    const dst = new Uint8Array(w * dh * 3);
    const round = 1 << (PRECISION_BITS - 1);
    for (let yy = 0; yy < dh; yy++) {
      const ymin = bounds[yy * 2], ymax = bounds[yy * 2 + 1];
      for (let xx = 0; xx < w; xx++) {
        let s0 = round, s1 = round, s2 = round;
        for (let y = 0; y < ymax; y++) {
          const c = kk[yy * ksize + y];
          const p = ((y + ymin) * w + xx) * 3;
          s0 += src[p] * c;
          s1 += src[p + 1] * c;
          s2 += src[p + 2] * c;
        }
        const o = (yy * w + xx) * 3;
        dst[o] = clip8(s0); dst[o + 1] = clip8(s1); dst[o + 2] = clip8(s2);
      }
    }
    return dst;
  }

  function pillowResize(src, sw, sh, dw, dh) {
    const needH = dw !== sw;
    const needV = dh !== sh;
    const horizontalFirst = !((sh - dh) > 0 && (sh - dh) > (sw - dw) * 2);
    let cur = src, cw = sw, ch = sh;
    if (horizontalFirst) {
      if (needH) {
        let first = 0, last = sh;
        if (needV) {
          const vb = precomputeCoeffs(sh, dh).bounds;
          first = vb[0];
          last = vb[dh * 2 - 2] + vb[dh * 2 - 1];
        }
        cur = resampleHorizontal(cur, cw, ch, dw, first, last - first);
        cw = dw; ch = last - first;
      }
      if (needV) { cur = resampleVertical(cur, cw, ch, dh); ch = dh; }
    } else {
      if (needV) { cur = resampleVertical(cur, cw, ch, dh); ch = dh; }
      if (needH) { cur = resampleHorizontal(cur, cw, ch, dw, 0, ch); cw = dw; }
    }
    return cur;
  }

  // torchvision.transforms.Resize(size) for an int size: shorter side -> size.
  function resizeShortSide(src, w, h, size) {
    const short = Math.min(w, h), long = Math.max(w, h);
    const newLong = Math.trunc((size * long) / short);
    const ow = w <= h ? size : newLong;
    const oh = h <= w ? size : newLong;
    return { data: pillowResize(src, w, h, ow, oh), width: ow, height: oh };
  }

  function centerCrop(src, w, h, size) {
    // torchvision: int(round((dim - size) / 2.0)); Python round() is half-to-even.
    const pyRound = (v) => {
      const f = Math.floor(v), d = v - f;
      if (d > 0.5) return f + 1;
      if (d < 0.5) return f;
      return f % 2 === 0 ? f : f + 1;
    };
    const top = pyRound((h - size) / 2.0);
    const left = pyRound((w - size) / 2.0);
    const out = new Uint8Array(size * size * 3);
    for (let y = 0; y < size; y++) {
      const s = ((y + top) * w + left) * 3;
      out.set(src.subarray(s, s + size * 3), y * size * 3);
    }
    return out;
  }

  const MEAN = [0.485, 0.456, 0.406];
  const STD = [0.229, 0.224, 0.225];

  // rgb: Uint8Array/Uint8ClampedArray of length w*h*3 (RGB interleaved)
  function preprocess(rgb, w, h) {
    const r = resizeShortSide(rgb, w, h, 256);
    const crop = centerCrop(r.data, r.width, r.height, 224);
    const n = 224 * 224;
    const out = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < 3; c++) {
        out[c * n + i] = (crop[i * 3 + c] / 255 - MEAN[c]) / STD[c];
      }
    }
    return { tensor: out, crop, resized: r };
  }

  root.JaundicePreprocess = { preprocess, pillowResize, resizeShortSide, centerCrop };
})(typeof window !== 'undefined' ? window : globalThis);
