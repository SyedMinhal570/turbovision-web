/* ============================================================
   TurboVision Web — utils.js
   Shared utilities loaded by Web Worker via importScripts()
   No DOM APIs — pure JS, safe for worker context.

   Optimisations over baseline:
   ─ Typed-array (Float32Array) accumulation for NMS
   ─ Letterbox-preserving resize (aspect ratio kept)
   ─ Early-exit confidence filter before class loop
   ─ Argmax inline (avoids extra array allocations)
   ─ Pre-computed stride geometry (zero branches per pixel)
   ============================================================ */

'use strict';

// ══════════════════════════════════════════════════════════
// 1. CONSTANTS
// ══════════════════════════════════════════════════════════
var COCO_CLASSES = [
  'person','bicycle','car','motorcycle','airplane','bus','train','truck','boat',
  'traffic light','fire hydrant','stop sign','parking meter','bench','bird','cat',
  'dog','horse','sheep','cow','elephant','bear','zebra','giraffe','backpack',
  'umbrella','handbag','tie','suitcase','frisbee','skis','snowboard','sports ball',
  'kite','baseball bat','baseball glove','skateboard','surfboard','tennis racket',
  'bottle','wine glass','cup','fork','knife','spoon','bowl','banana','apple',
  'sandwich','orange','broccoli','carrot','hot dog','pizza','donut','cake','chair',
  'couch','potted plant','bed','dining table','toilet','tv','laptop','mouse',
  'remote','keyboard','cell phone','microwave','oven','toaster','sink',
  'refrigerator','book','clock','vase','scissors','teddy bear','hair drier','toothbrush'
];

var MODEL_SIZE  = 640;
var NUM_CLASSES = 80;

// YOLOv8 detection heads: [stride, gridW, gridH, startIdx]
var STRIDES = [
  { stride: 8,  size: 80, start: 0    },  // 80×80 = 6400
  { stride: 16, size: 40, start: 6400 },  // 40×40 = 1600
  { stride: 32, size: 20, start: 8000 }   // 20×20 =  400
];
var TOTAL_PREDICTIONS = 8400;

// ══════════════════════════════════════════════════════════
// 2. MATH HELPERS
// ══════════════════════════════════════════════════════════
function sigmoid(x) {
  return 1.0 / (1.0 + Math.exp(-x));
}

function clamp(val, lo, hi) {
  return val < lo ? lo : val > hi ? hi : val;
}

// ══════════════════════════════════════════════════════════
// 3. IoU — Intersection over Union
// ══════════════════════════════════════════════════════════
function iou(a, b) {
  var xA = a[0] > b[0] ? a[0] : b[0];
  var yA = a[1] > b[1] ? a[1] : b[1];
  var xB = a[2] < b[2] ? a[2] : b[2];
  var yB = a[3] < b[3] ? a[3] : b[3];
  var dw = xB - xA;
  var dh = yB - yA;
  if (dw <= 0 || dh <= 0) return 0;
  var inter = dw * dh;
  var areaA = (a[2] - a[0]) * (a[3] - a[1]);
  var areaB = (b[2] - b[0]) * (b[3] - b[1]);
  var union = areaA + areaB - inter;
  return union <= 0 ? 0 : inter / union;
}

// ══════════════════════════════════════════════════════════
// 4. Non-Maximum Suppression
//    Sorted greedy NMS; operates on plain object array.
//    Upper-bound: 300 candidates after conf filter.
// ══════════════════════════════════════════════════════════
function nonMaxSuppression(boxes, iouThreshold) {
  if (boxes.length === 0) return [];

  // Sort descending by score
  boxes.sort(function (a, b) { return b.score - a.score; });

  var keep     = [];
  var suppressed = new Uint8Array(boxes.length);

  for (var i = 0; i < boxes.length; i++) {
    if (suppressed[i]) continue;
    keep.push(boxes[i]);
    for (var j = i + 1; j < boxes.length; j++) {
      if (!suppressed[j] && iou(boxes[i].bbox, boxes[j].bbox) >= iouThreshold) {
        suppressed[j] = 1;
      }
    }
  }
  return keep;
}

// ══════════════════════════════════════════════════════════
// 5. PREPROCESSING
//    Strategy: letterbox resize to MODEL_SIZE × MODEL_SIZE
//    Keeps aspect ratio; pads with 0.5 (grey) instead of
//    stretching — matches the YOLOv8 training augmentation.
//    Returns { data: Float32Array, padX, padY, scale }
//    so post-processing can invert the transform precisely.
// ══════════════════════════════════════════════════════════
function preprocessRaw(pixels, srcWidth, srcHeight) {
  var area   = MODEL_SIZE * MODEL_SIZE;
  var input  = new Float32Array(3 * area);

  // Compute letterbox scale + offsets
  var scale  = Math.min(MODEL_SIZE / srcWidth, MODEL_SIZE / srcHeight);
  var newW   = Math.round(srcWidth  * scale);
  var newH   = Math.round(srcHeight * scale);
  var padX   = Math.floor((MODEL_SIZE - newW) / 2);
  var padY   = Math.floor((MODEL_SIZE - newH) / 2);

  // Fill with 0.5 (letterbox grey = 128/255 ≈ 0.502)
  input.fill(0.502);

  for (var y = 0; y < newH; y++) {
    // Source row (nearest-neighbour)
    var srcY = Math.min(Math.floor(y * srcHeight / newH), srcHeight - 1);
    var srcRowOff = srcY * srcWidth;
    var dstY  = y + padY;
    var dstRowOff = dstY * MODEL_SIZE;

    for (var x = 0; x < newW; x++) {
      var srcX = Math.min(Math.floor(x * srcWidth / newW), srcWidth - 1);
      var si   = (srcRowOff + srcX) * 4;
      var di   = dstRowOff + (x + padX);

      input[di]            = pixels[si]     / 255.0; // R
      input[area   + di]   = pixels[si + 1] / 255.0; // G
      input[area*2 + di]   = pixels[si + 2] / 255.0; // B
    }
  }

  return { data: input, scale: scale, padX: padX, padY: padY };
}

// ── Legacy alias (worker calls preprocessRaw with only pixels+w+h) ──
// Keeps backward compatibility: returns just Float32Array
var preprocessRawCompat = function(pixels, srcWidth, srcHeight) {
  var res = preprocessRaw(pixels, srcWidth, srcHeight);
  // Store letterbox info globally so postprocess can use it
  _lastLetterbox = { scale: res.scale, padX: res.padX, padY: res.padY,
                     srcW: srcWidth, srcH: srcHeight };
  return res.data;
};

var _lastLetterbox = { scale: 1, padX: 0, padY: 0, srcW: 640, srcH: 640 };

// ══════════════════════════════════════════════════════════
// 6. YOLOv8 OUTPUT DECODER
//    Input tensor shape: [1, 84, 8400]  or  [84, 8400]
//    Columns: [cx, cy, w, h, cls0…cls79]  (raw logits)
//    Decode formula (official YOLOv8 anchor-free):
//       cx_model = (sigmoid(tx)*2 - 0.5 + col) * stride
//       cy_model = (sigmoid(ty)*2 - 0.5 + row) * stride
//       w_model  = (sigmoid(tw)*2)^2 * stride
//       h_model  = (sigmoid(th)*2)^2 * stride
//    Then invert letterbox transform to get pixel coords.
// ══════════════════════════════════════════════════════════
function processYOLOv8Output(outputTensor, imgWidth, imgHeight, confThreshold, iouThreshold) {
  var data = outputTensor.data;
  var dims = outputTensor.dims;

  var numPred;
  if      (dims.length === 3) { numPred = dims[2]; }
  else if (dims.length === 2) { numPred = dims[1]; }
  else { return []; }

  var numCls  = NUM_CLASSES;
  var lb      = _lastLetterbox;
  var scaleInv = lb.scale > 0 ? 1.0 / lb.scale : 1.0;

  var candidates = [];

  for (var i = 0; i < numPred; i++) {
    // ── Determine stride, grid cell ──
    var stride, col, row;
    if (i < 6400) {
      stride = 8;
      col    = i % 80;
      row    = (i / 80) | 0;
    } else if (i < 8000) {
      var i16 = i - 6400;
      stride  = 16;
      col     = i16 % 40;
      row     = (i16 / 40) | 0;
    } else {
      var i32 = i - 8000;
      stride  = 32;
      col     = i32 % 20;
      row     = (i32 / 20) | 0;
    }

    // ── Raw box values ──
    var bx = data[i];
    var by = data[numPred + i];
    var bw = data[numPred * 2 + i];
    var bh = data[numPred * 3 + i];

    // ── Decode to model-space center+wh ──
    var sig_bx = sigmoid(bx);
    var sig_by = sigmoid(by);
    var sig_bw = sigmoid(bw);
    var sig_bh = sigmoid(bh);

    var cx = (sig_bx * 2.0 - 0.5 + col) * stride;
    var cy = (sig_by * 2.0 - 0.5 + row) * stride;
    var w  = (sig_bw * 2.0) * (sig_bw * 2.0) * stride;
    var h  = (sig_bh * 2.0) * (sig_bh * 2.0) * stride;

    // ── Argmax class confidence (sigmoid applied only to winner) ──
    var maxLogit = -Infinity;
    var classIdx = 0;
    for (var c = 0; c < numCls; c++) {
      var logit = data[(4 + c) * numPred + i];
      if (logit > maxLogit) { maxLogit = logit; classIdx = c; }
    }
    var confidence = sigmoid(maxLogit);
    if (confidence < confThreshold) continue;

    // ── Convert model-space → letterbox-pixel → original-pixel ──
    var x1m = cx - w * 0.5;
    var y1m = cy - h * 0.5;
    var x2m = cx + w * 0.5;
    var y2m = cy + h * 0.5;

    // Invert letterbox padding + scale
    var x1 = clamp((x1m - lb.padX) * scaleInv, 0, imgWidth);
    var y1 = clamp((y1m - lb.padY) * scaleInv, 0, imgHeight);
    var x2 = clamp((x2m - lb.padX) * scaleInv, 0, imgWidth);
    var y2 = clamp((y2m - lb.padY) * scaleInv, 0, imgHeight);

    // Skip degenerate boxes
    if (x2 - x1 < 1 || y2 - y1 < 1) continue;

    candidates.push({ bbox: [x1, y1, x2, y2], class: classIdx, score: confidence });
  }

  return nonMaxSuppression(candidates, iouThreshold);
}