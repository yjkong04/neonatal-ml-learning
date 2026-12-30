/* Drive space/app.js with a fake session to check stale, failed, and overlapping runs. */
'use strict';

const fs = require('fs');
const path = require('path');
const vm = require('vm');

const APP = path.join(__dirname, '..', 'space', 'app.js');

function el(id) {
  const node = {
    id,
    hidden: ['result', 'expected-row', 'result-error', 'preview'].includes(id),
    textContent: '',
    className: '',
    style: {},
    dataset: {},
    children: [],
    innerHTML: '',
    value: 0,
    src: '',
    classList: {
      add() {},
      remove() {},
      toggle() {},
    },
    setAttribute() {},
    addEventListener(type, fn) {
      this._listeners = this._listeners || {};
      this._listeners[type] = fn;
    },
    querySelector() { return el(id + '-child'); },
    appendChild(child) { this.children.push(child); },
    click() {
      if (this._listeners && this._listeners.click) return this._listeners.click();
    },
  };
  return node;
}

function makeDom() {
  const ids = [
    'model-status', 'model-status-text', 'model-progress', 'preview', 'preview-empty',
    'result-empty', 'result', 'pred-class', 'pred-cal', 'pred-raw', 'expected-row',
    'expected-class', 'match-label', 'bars', 'result-error', 'examples', 'dropzone',
    'file-input', 'btn-cal', 'btn-raw',
  ];
  const nodes = {};
  ids.forEach((id) => { nodes[id] = el(id); });
  nodes['result-empty'].hidden = false;
  const tabs = ['tab-live', 'tab-calibration', 'tab-fairness', 'tab-imbalance'].map((id) => {
    const tab = el(id);
    tab.getAttribute = (name) => (name === 'aria-controls' ? id.replace('tab-', 'panel-') : null);
    return tab;
  });
  const document = {
    getElementById: (id) => nodes[id] || el(id),
    querySelectorAll: (sel) => {
      if (sel === '.tab') return tabs;
      if (sel === '.example') return nodes.examples.children;
      return [];
    },
    createElement: (tag) => {
      const node = el(tag);
      if (tag === 'canvas') {
        node.getContext = () => ({
          drawImage() {},
          getImageData: () => ({ data: new Uint8ClampedArray(8 * 8 * 4) }),
        });
      }
      return node;
    },
  };
  return { document, nodes };
}

function logitsFor(winner) {
  const values = new Float32Array(7);
  values[winner] = 4;
  return values;
}

async function waitFor(predicate, label) {
  const start = Date.now();
  while (!predicate()) {
    if (Date.now() - start > 3000) throw new Error('timeout: ' + label);
    await new Promise((r) => setTimeout(r, 10));
  }
}

async function loadApp(sessionImpl) {
  const { document, nodes } = makeDom();
  class FakeImage {
    set src(url) {
      this._src = url;
      const delay = String(url).includes('ISIC_0024511') ? 50 : 5;
      setTimeout(() => {
        this.naturalWidth = 8;
        this.naturalHeight = 8;
        if (String(url).includes('broken')) {
          if (this.onerror) this.onerror();
          return;
        }
        if (this.onload) this.onload();
      }, delay);
    }
  }
  const context = {
    console,
    setTimeout,
    clearTimeout,
    Float32Array,
    Uint8Array,
    Uint8ClampedArray,
    Math,
    Array,
    Error,
    Promise,
    document,
    Image: FakeImage,
    URL: { createObjectURL: () => 'blob:upload' },
    fetch: async () => ({
      ok: true,
      headers: { get: () => '0' },
      arrayBuffer: async () => new ArrayBuffer(8),
    }),
    ort: {
      env: { wasm: {} },
      Tensor: function Tensor() {},
      InferenceSession: { create: async () => sessionImpl },
    },
  };
  context.window = context;
  context.window.JaundicePreprocess = {
    preprocess: () => ({ tensor: new Float32Array(3 * 224 * 224) }),
  };
  vm.createContext(context);
  vm.runInContext(fs.readFileSync(APP, 'utf8'), context);
  await waitFor(() => context.window.jaundiceDemo.ready, 'model ready');
  return { context, nodes };
}

async function testStaleCompletion() {
  const resolvers = [];
  const session = {
    inputNames: ['input'],
    outputNames: ['logits'],
    run() {
      return new Promise((resolve) => { resolvers.push(resolve); });
    },
  };
  const { nodes } = await loadApp(session);
  const buttons = nodes.examples.children;
  const first = buttons[0].click(); // akiec, slow image
  await waitFor(() => resolvers.length >= 1, 'first inference');
  const second = buttons[5].click(); // nv, faster image
  resolvers[0]({ logits: { data: logitsFor(0) } });
  await waitFor(() => resolvers.length >= 2, 'second inference after first finishes');
  resolvers[1]({ logits: { data: logitsFor(5) } });
  await Promise.all([first, second]);
  await waitFor(() => nodes.result.hidden === false, 'newer result');
  if (!String(nodes['pred-class'].textContent).startsWith('nv')) {
    throw new Error('stale completion painted over the newer image: ' + nodes['pred-class'].textContent);
  }
  if (nodes['match-label'].className !== 'ok') {
    throw new Error('newer nv example should match, got ' + nodes['match-label'].className + ' ' + nodes['match-label'].textContent);
  }
}

async function testFailureClearsResult() {
  let fail = false;
  const session = {
    inputNames: ['input'],
    outputNames: ['logits'],
    run: async () => {
      if (fail) throw new Error('boom');
      return { logits: { data: logitsFor(5) } };
    },
  };
  const { nodes } = await loadApp(session);
  await nodes.examples.children[5].click();
  await waitFor(() => nodes.result.hidden === false, 'first result');
  if (!String(nodes['pred-class'].textContent).startsWith('nv')) {
    throw new Error('expected nv before failure, got ' + nodes['pred-class'].textContent);
  }
  fail = true;
  await nodes.examples.children[0].click();
  await waitFor(() => nodes['result-error'].hidden === false, 'error shown');
  if (nodes.result.hidden !== true) {
    throw new Error('failed later classification left the previous result visible');
  }
  if (nodes['result-empty'].hidden !== false) {
    throw new Error('empty result placeholder stayed hidden after failure');
  }
}

async function testOverlapDoesNotFailLatest() {
  let inFlight = 0;
  let maxInFlight = 0;
  let started = 0;
  const session = {
    inputNames: ['input'],
    outputNames: ['logits'],
    run() {
      inFlight += 1;
      maxInFlight = Math.max(maxInFlight, inFlight);
      started += 1;
      if (inFlight > 1) {
        inFlight -= 1;
        return Promise.reject(new Error('Session already started'));
      }
      const winner = started === 1 ? 0 : 5;
      return new Promise((resolve) => {
        setTimeout(() => {
          inFlight -= 1;
          resolve({ logits: { data: logitsFor(winner) } });
        }, 40);
      });
    },
  };
  const { nodes } = await loadApp(session);
  const first = nodes.examples.children[0].click();
  await waitFor(() => started >= 1, 'first WASM run');
  const second = nodes.examples.children[5].click();
  await Promise.all([first, second]);
  await waitFor(() => nodes.result.hidden === false || nodes['result-error'].hidden === false, 'latest selection settled');
  if (maxInFlight > 1) {
    throw new Error('overlapping session.run calls: max in flight ' + maxInFlight);
  }
  if (nodes['result-error'].hidden === false) {
    throw new Error('latest selection failed after overlap: ' + nodes['result-error'].textContent);
  }
  if (!String(nodes['pred-class'].textContent).startsWith('nv')) {
    throw new Error('latest nv selection did not show its prediction: ' + nodes['pred-class'].textContent);
  }
}

async function main() {
  await testStaleCompletion();
  await testFailureClearsResult();
  await testOverlapDoesNotFailLatest();
  console.log('ok');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
