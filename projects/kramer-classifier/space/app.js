/* HAM10000 7-class learning demo: client-side ONNX inference.
   Model: ResNet50 with a 7-class head (Run 2, class-weighted), exported to ONNX.
   Output: temperature-scaled probabilities, softmax(logits / T), T = 0.8320. */
(function () {
  'use strict';

  const ORT_VERSION = '1.31.1';
  const MODEL_URL = 'model.onnx';
  const TEMPERATURE = 0.8320;
  // ImageFolder order used during training (alphabetical).
  const CLASSES = [
    ['akiec', 'Actinic keratoses / intraepithelial carcinoma'],
    ['bcc', 'Basal cell carcinoma'],
    ['bkl', 'Benign keratosis-like lesion'],
    ['df', 'Dermatofibroma'],
    ['mel', 'Melanoma'],
    ['nv', 'Melanocytic nevus'],
    ['vasc', 'Vascular lesion'],
  ];
  const EXAMPLES = [
    'akiec_ISIC_0024511.jpg', 'bcc_ISIC_0024432.jpg', 'bkl_ISIC_0024312.jpg',
    'df_ISIC_0025373.jpg', 'mel_ISIC_0024323.jpg', 'nv_ISIC_0024309.jpg',
    'vasc_ISIC_0024475.jpg',
  ];

  const $ = (id) => document.getElementById(id);
  let session = null;
  let lastResult = null; // { logits: Float32Array }
  let showRaw = false;
  let pendingImage = null; // image waiting for the model to finish loading
  let expectedClass = null; // HAM10000 code when an example with a known label is scored
  let classifySeq = 0; // ignore completions from an older overlapping run
  // WASM keeps one active run. Overlapping session.run calls throw
  // "Session already started" and would fail the latest selection.
  let inferenceChain = Promise.resolve();

  function queueInference(fn) {
    const result = inferenceChain.then(fn, fn);
    inferenceChain = result.catch(() => undefined);
    return result;
  }

  // Exposed for debugging / automated checks.
  window.jaundiceDemo = { ready: false, lastLogits: null, temperature: TEMPERATURE, classes: CLASSES.map(c => c[0]) };

  // ---------------- Tabs ----------------
  const tabs = Array.from(document.querySelectorAll('.tab'));
  function activateTab(tab) {
    tabs.forEach((t) => {
      const on = t === tab;
      t.classList.toggle('active', on);
      t.setAttribute('aria-selected', on ? 'true' : 'false');
      $(t.getAttribute('aria-controls')).hidden = !on;
      $(t.getAttribute('aria-controls')).classList.toggle('active', on);
    });
  }
  tabs.forEach((t) => t.addEventListener('click', () => activateTab(t)));

  // ---------------- Model loading ----------------
  function setStatus(kind, text, pct) {
    const el = $('model-status');
    el.className = 'status ' + kind;
    $('model-status-text').textContent = text;
    if (pct != null) $('model-progress').value = pct;
  }

  async function fetchWithProgress(url) {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error('Could not download model (' + resp.status + ')');
    const total = Number(resp.headers.get('Content-Length')) || 0;
    if (!resp.body || !total) return new Uint8Array(await resp.arrayBuffer());
    const reader = resp.body.getReader();
    const chunks = [];
    let received = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.length;
      setStatus('loading', 'Loading model… ' + (received / 1048576).toFixed(0) + ' / ' + (total / 1048576).toFixed(0) + ' MB', (received / total) * 100);
    }
    const buf = new Uint8Array(received);
    let off = 0;
    for (const c of chunks) { buf.set(c, off); off += c.length; }
    return buf;
  }

  async function loadModel() {
    try {
      if (typeof ort === 'undefined') throw new Error('ONNX Runtime Web failed to load from the CDN.');
      ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@' + ORT_VERSION + '/dist/';
      ort.env.wasm.numThreads = 1; // no cross-origin isolation needed on static hosting
      const bytes = await fetchWithProgress(MODEL_URL);
      setStatus('loading', 'Preparing model…', 100);
      session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
      setStatus('ready', 'Model ready. Click an example or upload an image.');
      window.jaundiceDemo.ready = true;
      if (pendingImage) { const img = pendingImage; pendingImage = null; classifyImage(img.img, img.label, img.seq); }
    } catch (err) {
      console.error(err);
      setStatus('error', 'Model failed to load: ' + err.message);
    }
  }

  // ---------------- Image handling ----------------
  function loadImageFromUrl(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      // HF serves LFS files (the example JPGs) via a redirect to its CDN, which
      // would taint the canvas. Request CORS mode so pixels stay readable.
      img.crossOrigin = 'anonymous';
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error('Could not read that image.'));
      img.src = url;
    });
  }

  function imageToRgb(img) {
    const w = img.naturalWidth, h = img.naturalHeight;
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(img, 0, 0);
    const d = ctx.getImageData(0, 0, w, h).data;
    const rgb = new Uint8Array(w * h * 3);
    for (let i = 0, j = 0; i < d.length; i += 4) { rgb[j++] = d[i]; rgb[j++] = d[i + 1]; rgb[j++] = d[i + 2]; }
    return { rgb, w, h };
  }

  function softmax(logits, T) {
    const z = Array.from(logits, (v) => v / T);
    const m = Math.max(...z);
    const e = z.map((v) => Math.exp(v - m));
    const s = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / s);
  }

  function clearResult() {
    lastResult = null;
    window.jaundiceDemo.lastLogits = null;
    $('result').hidden = true;
    $('result-empty').hidden = false;
    $('expected-row').hidden = true;
    $('bars').innerHTML = '';
  }

  function showClassifyError(message) {
    clearResult();
    $('result-error').hidden = false;
    $('result-error').textContent = message;
  }

  async function classifyImage(img, previewSrc, seq) {
    if (seq == null) seq = ++classifySeq;
    if (seq !== classifySeq) return;
    if (!session) { pendingImage = { img, label: previewSrc, seq }; setStatus('loading', 'Model still loading… your image will be classified when it is ready.'); return; }
    $('result-error').hidden = true;
    clearResult();
    try {
      const { rgb, w, h } = imageToRgb(img);
      const { tensor } = window.JaundicePreprocess.preprocess(rgb, w, h);
      const input = new ort.Tensor('float32', tensor, [1, 3, 224, 224]);
      const out = await queueInference(() => {
        if (seq !== classifySeq) return null;
        return session.run({ [session.inputNames[0]]: input });
      });
      if (out == null || seq !== classifySeq) return;
      const logits = out[session.outputNames[0]].data;
      lastResult = { logits: Float32Array.from(logits) };
      window.jaundiceDemo.lastLogits = Array.from(logits);
      renderResult();
    } catch (err) {
      if (seq !== classifySeq) return;
      console.error(err);
      showClassifyError('Inference failed: ' + err.message);
    }
  }

  function pct(v) { return (v * 100).toFixed(1) + '%'; }

  function renderResult() {
    if (!lastResult) return;
    const cal = softmax(lastResult.logits, TEMPERATURE);
    const raw = softmax(lastResult.logits, 1.0);
    const top = cal.indexOf(Math.max(...cal));
    $('pred-class').textContent = CLASSES[top][0] + ' (' + CLASSES[top][1] + ')';
    $('pred-cal').textContent = pct(cal[top]);
    $('pred-raw').textContent = pct(Math.max(...raw));
    const expectedRow = $('expected-row');
    if (expectedClass) {
      const expected = CLASSES.find((c) => c[0] === expectedClass);
      $('expected-class').textContent = expected ? expected[0] + ' (' + expected[1] + ')' : expectedClass;
      const match = expectedClass === CLASSES[top][0];
      $('match-label').textContent = match ? ' — match' : ' — mismatch';
      $('match-label').className = match ? 'ok' : 'miss';
      expectedRow.hidden = false;
    } else {
      expectedRow.hidden = true;
    }

    const probs = showRaw ? raw : cal;
    const order = probs.map((p, i) => i).sort((a, b) => probs[b] - probs[a]);
    const bars = $('bars');
    bars.innerHTML = '';
    bars.dataset.mode = showRaw ? 'raw' : 'calibrated';
    order.forEach((i, rank) => {
      const row = document.createElement('div');
      row.className = 'bar-row' + (rank === 0 ? ' top' : '');
      row.dataset.class = CLASSES[i][0];
      row.dataset.prob = probs[i].toFixed(6);
      row.innerHTML = '<span class="bar-label"></span><span class="bar-track"><span class="bar-fill"></span></span><span class="bar-value"></span>';
      row.querySelector('.bar-label').textContent = CLASSES[i][0] + ' — ' + CLASSES[i][1];
      row.querySelector('.bar-fill').style.width = (probs[i] * 100).toFixed(2) + '%';
      row.querySelector('.bar-value').textContent = pct(probs[i]);
      bars.appendChild(row);
    });
    $('result-empty').hidden = true;
    $('result').hidden = false;
  }

  function showPreview(src) {
    const p = $('preview');
    p.src = src;
    p.hidden = false;
    $('preview-empty').hidden = true;
  }

  // ---------------- Examples ----------------
  const exWrap = $('examples');
  EXAMPLES.forEach((name) => {
    const btn = document.createElement('button');
    btn.className = 'example';
    btn.type = 'button';
    btn.dataset.example = name;
    const label = name.split('_')[0];
    const pretty = (CLASSES.find((c) => c[0] === label) || [label, label])[1];
    btn.innerHTML = '<img alt="HAM10000 example: ' + pretty + '" loading="lazy"><span>' + pretty + '</span>';
    btn.querySelector('img').src = 'examples/' + name;
    btn.addEventListener('click', async () => {
      const seq = ++classifySeq;
      document.querySelectorAll('.example').forEach((b) => b.classList.remove('selected'));
      btn.classList.add('selected');
      expectedClass = label;
      const url = 'examples/' + name;
      showPreview(url);
      clearResult();
      try {
        const img = await loadImageFromUrl(url);
        if (seq !== classifySeq) return;
        await classifyImage(img, null, seq);
      } catch (err) {
        if (seq !== classifySeq) return;
        showClassifyError(err.message);
      }
    });
    exWrap.appendChild(btn);
  });

  // ---------------- Upload / drag-and-drop ----------------
  const dz = $('dropzone');
  const fileInput = $('file-input');
  dz.addEventListener('click', () => fileInput.click());
  dz.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); } });
  ['dragenter', 'dragover'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add('dragover'); }));
  ['dragleave', 'drop'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove('dragover'); }));
  async function handleFile(file) {
    if (!file || !file.type.startsWith('image/')) {
      $('result-error').hidden = false;
      $('result-error').textContent = 'Please choose an image file.';
      return;
    }
    const seq = ++classifySeq;
    document.querySelectorAll('.example').forEach((b) => b.classList.remove('selected'));
    expectedClass = null;
    const url = URL.createObjectURL(file);
    showPreview(url);
    clearResult();
    try {
      const img = await loadImageFromUrl(url);
      if (seq !== classifySeq) return;
      await classifyImage(img, null, seq);
    } catch (err) {
      if (seq !== classifySeq) return;
      showClassifyError(err.message);
    }
  }
  dz.addEventListener('drop', (e) => handleFile(e.dataTransfer.files[0]));
  fileInput.addEventListener('change', () => handleFile(fileInput.files[0]));

  // ---------------- Toggle ----------------
  $('btn-cal').addEventListener('click', () => { showRaw = false; updateToggle(); renderResult(); });
  $('btn-raw').addEventListener('click', () => { showRaw = true; updateToggle(); renderResult(); });
  function updateToggle() {
    $('btn-cal').classList.toggle('active', !showRaw);
    $('btn-cal').setAttribute('aria-pressed', String(!showRaw));
    $('btn-raw').classList.toggle('active', showRaw);
    $('btn-raw').setAttribute('aria-pressed', String(showRaw));
  }

  loadModel();
})();
