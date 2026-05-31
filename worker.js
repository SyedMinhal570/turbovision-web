/* ============================================================
   TurboVision Web — worker.js
   Web Worker: all ONNX inference runs here, never on UI thread.

   Improvements over baseline:
   ─ Model warmup run (avoids cold-start jank on first frame)
   ─ Structured error codes for better main-thread handling
   ─ perf.now() timestamps bracket each pipeline stage
   ─ Buffer transferred back to main thread (zero-copy)
   ─ Graceful handling of stale 'detect' before 'load' finishes
   ─ FIX: session.outputNames is Array in ORT Web, not plain object
   ============================================================ */

'use strict';

importScripts('utils.js');
importScripts('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/ort.min.js');

// ── State ──────────────────────────────────────────────────
var session    = null;
var outputKey  = null;   // cached after first inference
var warmupDone = false;

// ── Helper ────────────────────────────────────────────────
function post(obj, transfer) {
  transfer ? self.postMessage(obj, transfer) : self.postMessage(obj);
}

// ══════════════════════════════════════════════════════════
// MESSAGE ROUTER
// ══════════════════════════════════════════════════════════
self.onmessage = async function (e) {
  var msg = e.data;
  switch (msg.type) {
    case 'load':   await handleLoad(msg.modelPath); break;
    case 'detect': await handleDetect(msg);         break;
    default:
      post({ type: 'error', code: 'UNKNOWN_MSG', error: 'Unknown type: ' + msg.type });
  }
};

// ══════════════════════════════════════════════════════════
// LOAD HANDLER
// ══════════════════════════════════════════════════════════
async function handleLoad(modelPath) {
  try {
    ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/';
    ort.env.logLevel = 'warning';

    session = await ort.InferenceSession.create(modelPath, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
      enableCpuMemArena: true,
      enableMemPattern: true,
    });

    // ── Cache output key ──────────────────────────────
    // session.outputNames in ORT Web is an ARRAY like ['output0'],
    // NOT a plain object — Object.keys() on it returns ['0'] which is wrong.
    var outNames = Array.isArray(session.outputNames)
      ? session.outputNames                        // correct path
      : Object.values(session.outputNames || {});  // fallback

    outputKey = outNames.find(function (k) { return k !== 'images'; })
             || outNames[0]
             || null;

    // ── Warmup run ────────────────────────────────────
    // One dummy inference so WASM JIT-compiles the graph before
    // the first real frame arrives — eliminates cold-start freeze.
    await warmup();

    post({ type: 'ready' });

  } catch (err) {
    post({ type: 'error', code: 'LOAD_FAILED', error: err.message });
  }
}

async function warmup() {
  try {
    var dummy = new Float32Array(3 * MODEL_SIZE * MODEL_SIZE).fill(0.5);
    var t = new ort.Tensor('float32', dummy, [1, 3, MODEL_SIZE, MODEL_SIZE]);
    await session.run({ images: t });
    warmupDone = true;
  } catch (_) {
    warmupDone = false; // non-fatal
  }
}

// ══════════════════════════════════════════════════════════
// DETECT HANDLER
// ══════════════════════════════════════════════════════════
async function handleDetect(msg) {
  if (!session) {
    if (msg.pixels) post({ type: 'result', boxes: [], timings: { pre:0, inf:0, post:0 } },
                         [msg.pixels.buffer]);
    return;
  }

  var width         = msg.width;
  var height        = msg.height;
  var pixels        = msg.pixels;
  var confThreshold = msg.confThreshold;
  var iouThreshold  = msg.iouThreshold;

  try {
    // ── Pre-process ──────────────────────────────────
    var t0        = performance.now();
    var inputData = preprocessRawCompat(pixels, width, height);
    var tensor    = new ort.Tensor('float32', inputData, [1, 3, MODEL_SIZE, MODEL_SIZE]);
    var t1        = performance.now();

    // ── Inference ────────────────────────────────────
    var results = await session.run({ images: tensor });
    var t2      = performance.now();

    // ── Locate output tensor ─────────────────────────
    // results is always a plain object: { 'output0': OrtTensor, … }
    // Re-discover key if not yet cached (e.g. after warmup used a different path)
    if (!outputKey || !results[outputKey]) {
      var rKeys = Object.keys(results);
      outputKey = rKeys.find(function (k) { return k !== 'images'; })
               || rKeys[0]
               || null;
    }

    if (!outputKey || !results[outputKey]) {
      throw new Error('Output tensor not found. Available keys: [' + Object.keys(results).join(', ') + ']');
    }

    // ── Post-process (YOLOv8 decode + NMS) ───────────
    var boxes = processYOLOv8Output(
      results[outputKey], width, height, confThreshold, iouThreshold
    );
    var t3 = performance.now();

    post({
      type:    'result',
      boxes:   boxes,
      timings: { pre: t1 - t0, inf: t2 - t1, post: t3 - t2 }
    }, [pixels.buffer]);

  } catch (err) {
    post({ type: 'error', code: 'INFERENCE_FAILED', error: err.message },
         pixels ? [pixels.buffer] : undefined);
  }
}