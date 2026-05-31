/* ============================================================
   TurboVision Web — main.js
   Author: You (ITU Lahore, 4th Sem CSE)
   Architecture: Clean state machine · Web Worker IPC · rAF loop
   ============================================================ */

'use strict';

// ══════════════════════════════════════════════════════════
// 1. DOM REFS
// ══════════════════════════════════════════════════════════
const video          = document.getElementById('webcam');
const canvas         = document.getElementById('output');
const ctx            = canvas.getContext('2d', { willReadFrequently: false });
const startBtn       = document.getElementById('startBtn');
const stopBtn        = document.getElementById('stopBtn');
const uploadBtn      = document.getElementById('uploadBtn');
const imageFile      = document.getElementById('imageFile');
const snapshotBtn    = document.getElementById('snapshotBtn');
const recordBtn      = document.getElementById('recordBtn');
const fullscreenBtn  = document.getElementById('fullscreenBtn');
const modelSelect    = document.getElementById('modelSelect');
const confSlider     = document.getElementById('confSlider');
const iouSlider      = document.getElementById('iouSlider');
const classFilter    = document.getElementById('classFilter');
const confVal        = document.getElementById('confVal');
const iouVal         = document.getElementById('iouVal');
const confFill       = document.getElementById('confFill');
const iouFill        = document.getElementById('iouFill');
const statusDiv      = document.getElementById('status');
const fpsValue       = document.getElementById('fpsValue');
const objCount       = document.getElementById('objCount');
const tPre           = document.getElementById('tPre');
const tInf           = document.getElementById('tInf');
const tPost          = document.getElementById('tPost');
const tBarPre        = document.getElementById('tBarPre');
const tBarInf        = document.getElementById('tBarInf');
const tBarPost       = document.getElementById('tBarPost');
const objectsList    = document.getElementById('objectsList');
const fpsChartCanvas = document.getElementById('fpsChart');
const chartCtx       = fpsChartCanvas.getContext('2d');
const themeSwitch    = document.getElementById('themeSwitch');
const videoWrapper   = document.getElementById('videoWrapper');
const placeholder    = document.getElementById('placeholder');
const recBadge       = document.getElementById('recBadge');
const inferenceOverlay = document.getElementById('inferenceOverlay');
const bootSplash     = document.getElementById('bootSplash');
const splashBar      = document.getElementById('splashBar');
const splashStatus   = document.getElementById('splashStatus');
const appEl          = document.getElementById('app');
const modelPill      = document.getElementById('modelPill');
const modelPillText  = document.getElementById('modelPillText');
const shortcutsBtn   = document.getElementById('shortcutsBtn');
const shortcutsModal = document.getElementById('shortcutsModal');
const closeShortcuts = document.getElementById('closeShortcuts');
const detBadge       = document.getElementById('detBadge');

// ══════════════════════════════════════════════════════════
// 2. CONSTANTS
// ══════════════════════════════════════════════════════════
const COCO_CLASSES = [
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

// Per-class color palette (HSL hue, evenly spaced)
const CLASS_COLORS = COCO_CLASSES.map((_, i) => {
  const hue = Math.round((i / COCO_CLASSES.length) * 360);
  return { stroke: `hsl(${hue},90%,60%)`, fill: `hsla(${hue},90%,60%,0.18)` };
});

const FPS_HISTORY_LEN  = 80;
const FPS_WARN         = 20;
const FPS_SLOW         = 10;
const CHART_LINE_COLOR_DARK  = '#00ffa3';
const CHART_LINE_COLOR_LIGHT = '#0055ff';

// ══════════════════════════════════════════════════════════
// 3. APPLICATION STATE
// ══════════════════════════════════════════════════════════
const state = {
  worker:         null,
  stream:         null,
  animId:         null,
  workerBusy:     false,
  imageMode:      false,
  staticImage:    null,
  mediaRecorder:  null,
  recordedChunks: [],
  fps:            0,
  frameCount:     0,
  lastFpsTime:    performance.now(),
  fpsHistory:     new Float32Array(FPS_HISTORY_LEN),   // typed for perf
  confThreshold:  0.40,
  iouThreshold:   0.45,
  selectedClasses: new Set(['all']),
  lastBoxes:      [],      // keep last good frame for image mode
  totalFrames:    0,
  isRecording:    false,
};

// ══════════════════════════════════════════════════════════
// 4. BOOT & SPLASH
// ══════════════════════════════════════════════════════════
function setSplash(pct, msg) {
  splashBar.style.width = pct + '%';
  splashStatus.textContent = msg;
}

function hideSplash() {
  bootSplash.classList.add('fade-out');
  appEl.classList.add('visible');
}

// ══════════════════════════════════════════════════════════
// 5. CLASS FILTER POPULATION
// ══════════════════════════════════════════════════════════
function populateClassFilter() {
  const frag = document.createDocumentFragment();
  const allOpt = document.createElement('option');
  allOpt.value = 'all';
  allOpt.textContent = 'All Classes';
  allOpt.selected = true;
  frag.appendChild(allOpt);
  COCO_CLASSES.forEach((name, i) => {
    const opt = document.createElement('option');
    opt.value = String(i);
    opt.textContent = name;
    frag.appendChild(opt);
  });
  classFilter.innerHTML = '';
  classFilter.appendChild(frag);
}

// ══════════════════════════════════════════════════════════
// 6. STATUS HELPER
// ══════════════════════════════════════════════════════════
function setStatus(msg, type = '') {
  statusDiv.textContent = msg;
  statusDiv.className = 'status-bar' + (type ? ' ' + type : '');
}

function setPill(msg, state = '') {
  modelPillText.textContent = msg;
  modelPill.className = 'model-pill' + (state ? ' ' + state : '');
}

// ══════════════════════════════════════════════════════════
// 7. WORKER INIT
// ══════════════════════════════════════════════════════════
function initWorker(modelPath) {
  return new Promise((resolve, reject) => {
    if (state.worker) { state.worker.terminate(); state.worker = null; }

    state.worker = new Worker('worker.js');

    // One-shot load handler
    state.worker.onmessage = function onLoad(e) {
      if (e.data.type === 'ready') {
        state.worker.onmessage = handleWorkerMessage;
        resolve();
      } else if (e.data.type === 'error') {
        reject(new Error(e.data.error));
      }
    };
    state.worker.onerror = (err) => {
      setStatus('Worker error: ' + err.message, 'error');
      setPill('Error', 'error');
      reject(err);
    };
    state.worker.postMessage({ type: 'load', modelPath });
  });
}

// ══════════════════════════════════════════════════════════
// 8. WORKER RESULT HANDLER
// ══════════════════════════════════════════════════════════
function handleWorkerMessage(e) {
  state.workerBusy = false;
  const { type, boxes, timings, error } = e.data;

  if (type === 'result') {
    const filtered = filterBoxes(boxes || []);
    state.lastBoxes = filtered;
    drawDetections(filtered);
    updateMetrics(filtered.length, timings || { pre: 0, inf: 0, post: 0 });
    updateObjectsList(filtered);
    drawFpsChart();
    state.totalFrames++;
  } else if (type === 'error') {
    setStatus('Inference error: ' + error, 'error');
  }
}

function filterBoxes(boxes) {
  if (state.selectedClasses.has('all')) return boxes;
  return boxes.filter(b => state.selectedClasses.has(String(b.class)));
}

// ══════════════════════════════════════════════════════════
// 9. DRAW DETECTIONS
// ══════════════════════════════════════════════════════════
function drawDetections(detections) {
  const W = canvas.width;
  const H = canvas.height;

  ctx.clearRect(0, 0, W, H);

  // Redraw background for image mode (webcam paints through the <video> element)
  if (state.imageMode && state.staticImage) {
    ctx.drawImage(state.staticImage, 0, 0, W, H);
  }

  // Nothing to draw?
  if (!detections.length) return;

  ctx.save();
  ctx.font = 'bold 12px "Space Mono", monospace';

  for (const d of detections) {
    const [x1, y1, x2, y2] = d.bbox;
    const bw = x2 - x1;
    const bh = y2 - y1;
    const col = CLASS_COLORS[d.class % CLASS_COLORS.length];
    const label = `${COCO_CLASSES[d.class] ?? 'obj'} ${Math.round(d.score * 100)}%`;

    // Filled box (subtle)
    ctx.fillStyle = col.fill;
    ctx.fillRect(x1, y1, bw, bh);

    // Stroke — corner accent lines (instead of full box for a modern feel)
    const cs = Math.min(bw, bh) * 0.22;   // corner size
    ctx.strokeStyle = col.stroke;
    ctx.lineWidth   = 2.2;
    ctx.lineCap     = 'square';

    // Top-left
    ctx.beginPath(); ctx.moveTo(x1, y1 + cs); ctx.lineTo(x1, y1); ctx.lineTo(x1 + cs, y1); ctx.stroke();
    // Top-right
    ctx.beginPath(); ctx.moveTo(x2 - cs, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + cs); ctx.stroke();
    // Bottom-left
    ctx.beginPath(); ctx.moveTo(x1, y2 - cs); ctx.lineTo(x1, y2); ctx.lineTo(x1 + cs, y2); ctx.stroke();
    // Bottom-right
    ctx.beginPath(); ctx.moveTo(x2 - cs, y2); ctx.lineTo(x2, y2); ctx.lineTo(x2, y2 - cs); ctx.stroke();

    // Label pill
    const textW   = ctx.measureText(label).width;
    const padX    = 6, padY = 4;
    const boxW    = textW + padX * 2;
    const boxH    = 18;
    const labelY  = y1 - boxH - 2 < 0 ? y2 + 2 : y1 - boxH - 2;

    ctx.fillStyle    = col.stroke;
    roundRect(ctx, x1, labelY, boxW, boxH, 4);
    ctx.fill();

    ctx.fillStyle = '#080810';
    ctx.fillText(label, x1 + padX, labelY + boxH - padY);
  }
  ctx.restore();
}

/** Tiny helper — CanvasRenderingContext2D.roundRect polyfill */
function roundRect(c, x, y, w, h, r) {
  if (c.roundRect) { c.beginPath(); c.roundRect(x, y, w, h, r); return; }
  c.beginPath();
  c.moveTo(x + r, y);
  c.lineTo(x + w - r, y);
  c.quadraticCurveTo(x + w, y, x + w, y + r);
  c.lineTo(x + w, y + h - r);
  c.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  c.lineTo(x + r, y + h);
  c.quadraticCurveTo(x, y + h, x, y + h - r);
  c.lineTo(x, y + r);
  c.quadraticCurveTo(x, y, x + r, y);
  c.closePath();
}

// ══════════════════════════════════════════════════════════
// 10. METRICS & CHART
// ══════════════════════════════════════════════════════════
function updateMetrics(count, timings) {
  const now = performance.now();
  state.frameCount++;
  if (now - state.lastFpsTime >= 1000) {
    state.fps = state.frameCount;
    state.frameCount = 0;
    state.lastFpsTime = now;
    // Shift history
    state.fpsHistory.copyWithin(0, 1);
    state.fpsHistory[FPS_HISTORY_LEN - 1] = state.fps;
  }

  // FPS with color coding
  fpsValue.textContent = state.fps;
  fpsValue.className = state.fps < FPS_SLOW ? 'slow' : state.fps < FPS_WARN ? 'warn' : '';

  // Counts & timings
  objCount.textContent = count;
  detBadge.textContent = count;
  tPre.textContent  = timings.pre.toFixed(1)  + ' ms';
  tInf.textContent  = timings.inf.toFixed(1)  + ' ms';
  tPost.textContent = timings.post.toFixed(1) + ' ms';

  // Timing proportion bar
  const total = timings.pre + timings.inf + timings.post || 1;
  tBarPre.style.width  = (timings.pre  / total * 100) + '%';
  tBarInf.style.width  = (timings.inf  / total * 100) + '%';
  tBarPost.style.width = (timings.post / total * 100) + '%';
}

function drawFpsChart() {
  const W = fpsChartCanvas.width  = fpsChartCanvas.offsetWidth  || 240;
  const H = fpsChartCanvas.height = fpsChartCanvas.offsetHeight || 72;
  const isLight = document.body.classList.contains('light-mode');

  chartCtx.clearRect(0, 0, W, H);

  // Grid lines
  chartCtx.strokeStyle = isLight ? 'rgba(0,0,0,0.06)' : 'rgba(255,255,255,0.05)';
  chartCtx.lineWidth   = 1;
  for (let i = 0; i < 4; i++) {
    const y = Math.round(H / 4 * i) + 0.5;
    chartCtx.beginPath(); chartCtx.moveTo(0, y); chartCtx.lineTo(W, y); chartCtx.stroke();
  }

  // FPS line
  const hist  = state.fpsHistory;
  const maxFPS = Math.max(30, ...hist);
  const lineColor = isLight ? CHART_LINE_COLOR_LIGHT : CHART_LINE_COLOR_DARK;

  // Gradient fill
  const grad = chartCtx.createLinearGradient(0, 0, 0, H);
  grad.addColorStop(0, isLight ? 'rgba(0,85,255,0.18)' : 'rgba(0,255,163,0.18)');
  grad.addColorStop(1, 'rgba(0,0,0,0)');

  chartCtx.beginPath();
  for (let i = 0; i < hist.length; i++) {
    const x = (i / (hist.length - 1)) * W;
    const y = H - (hist[i] / maxFPS) * H;
    i === 0 ? chartCtx.moveTo(x, y) : chartCtx.lineTo(x, y);
  }

  // Fill area
  chartCtx.lineTo(W, H); chartCtx.lineTo(0, H); chartCtx.closePath();
  chartCtx.fillStyle = grad;
  chartCtx.fill();

  // Line itself
  chartCtx.beginPath();
  for (let i = 0; i < hist.length; i++) {
    const x = (i / (hist.length - 1)) * W;
    const y = H - (hist[i] / maxFPS) * H;
    i === 0 ? chartCtx.moveTo(x, y) : chartCtx.lineTo(x, y);
  }
  chartCtx.strokeStyle = lineColor;
  chartCtx.lineWidth   = 2;
  chartCtx.lineJoin    = 'round';
  chartCtx.stroke();

  // Current FPS dot
  const lastX = W;
  const lastY = H - (hist[hist.length - 1] / maxFPS) * H;
  chartCtx.beginPath();
  chartCtx.arc(lastX - 1, lastY, 3.5, 0, Math.PI * 2);
  chartCtx.fillStyle = lineColor;
  chartCtx.fill();
}

function updateObjectsList(detections) {
  if (!detections.length) {
    objectsList.innerHTML = '<span class="empty-state">Nothing detected</span>';
    detBadge.textContent  = '0';
    return;
  }
  const frag = document.createDocumentFragment();
  for (const d of detections) {
    const row = document.createElement('div');
    row.className = 'det-row';
    const name  = document.createElement('span');
    name.className = 'det-name';
    name.textContent = COCO_CLASSES[d.class] ?? 'obj';
    const score = document.createElement('span');
    score.className = 'det-score';
    score.textContent = Math.round(d.score * 100) + '%';
    row.appendChild(name);
    row.appendChild(score);
    frag.appendChild(row);
  }
  objectsList.innerHTML = '';
  objectsList.appendChild(frag);
  detBadge.textContent = detections.length;
}

// ══════════════════════════════════════════════════════════
// 11. WEBCAM
// ══════════════════════════════════════════════════════════
async function startCamera() {
  try {
    setStatus('Requesting camera…', 'warn');
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'environment' }
    });
    state.stream = stream;
    video.srcObject = stream;
    await new Promise(res => { video.onloadedmetadata = res; });
    await video.play();

    placeholder.style.display = 'none';
    canvas.width  = video.videoWidth  || 640;
    canvas.height = video.videoHeight || 480;

    videoWrapper.classList.add('active');
    startBtn.disabled  = true;
    stopBtn.disabled   = false;
    recordBtn.disabled = false;
    state.imageMode   = false;
    state.staticImage = null;
    setStatus('Live — webcam active', 'ok');
    loop();
  } catch (err) {
    setStatus('Camera error: ' + err.message, 'error');
  }
}

function stopCamera() {
  if (state.stream) {
    state.stream.getTracks().forEach(t => t.stop());
    state.stream = null;
  }
  if (state.animId) { cancelAnimationFrame(state.animId); state.animId = null; }
  state.workerBusy = false;
  startBtn.disabled  = false;
  stopBtn.disabled   = true;
  recordBtn.disabled = true;
  videoWrapper.classList.remove('active');
  setStatus('Stopped', '');

  // Stop recording if active
  if (state.isRecording && state.mediaRecorder) {
    state.mediaRecorder.stop();
  }
}

// ══════════════════════════════════════════════════════════
// 12. MAIN INFERENCE LOOP
// ══════════════════════════════════════════════════════════
// Offscreen canvas — reuse instead of creating per frame
let tmpCanvas = null;
let tmpCtx    = null;

function ensureTmpCanvas(w, h) {
  if (!tmpCanvas) {
    tmpCanvas = document.createElement('canvas');
    tmpCtx    = tmpCanvas.getContext('2d', { willReadFrequently: true });
  }
  if (tmpCanvas.width !== w)  tmpCanvas.width  = w;
  if (tmpCanvas.height !== h) tmpCanvas.height = h;
}

function loop() {
  state.animId = requestAnimationFrame(loop);
  if (!state.worker || state.workerBusy) return;
  if (!state.imageMode && (!state.stream || video.readyState < 2)) return;

  const W = canvas.width  || 640;
  const H = canvas.height || 480;

  ensureTmpCanvas(W, H);
  if (state.imageMode && state.staticImage) {
    tmpCtx.drawImage(state.staticImage, 0, 0, W, H);
  } else {
    tmpCtx.drawImage(video, 0, 0, W, H);
  }

  const frame = tmpCtx.getImageData(0, 0, W, H);
  state.workerBusy = true;

  state.worker.postMessage(
    { type: 'detect', pixels: frame.data, width: W, height: H,
      confThreshold: state.confThreshold, iouThreshold: state.iouThreshold },
    [frame.data.buffer]
  );
}

// ══════════════════════════════════════════════════════════
// 13. IMAGE UPLOAD
// ══════════════════════════════════════════════════════════
uploadBtn.addEventListener('click', () => imageFile.click());

imageFile.addEventListener('change', e => {
  const file = e.target.files[0];
  if (!file) return;
  const img = new Image();
  img.onload = () => {
    if (state.stream) stopCamera();
    canvas.width  = img.naturalWidth;
    canvas.height = img.naturalHeight;
    ctx.drawImage(img, 0, 0);
    state.staticImage = img;
    state.imageMode   = true;
    placeholder.style.display = 'none';
    videoWrapper.classList.add('active');
    setStatus(`Image: ${img.naturalWidth}×${img.naturalHeight} — detecting…`, 'ok');
    state.workerBusy = false;
    if (!state.animId) loop();
  };
  img.src = URL.createObjectURL(file);
  imageFile.value = '';
});

// ══════════════════════════════════════════════════════════
// 14. SNAPSHOT
// ══════════════════════════════════════════════════════════
snapshotBtn.addEventListener('click', () => {
  // Composite: video frame + detections overlay
  const snap = document.createElement('canvas');
  snap.width  = canvas.width;
  snap.height = canvas.height;
  const sCtx  = snap.getContext('2d');
  if (!state.imageMode && video.readyState >= 2) sCtx.drawImage(video, 0, 0);
  sCtx.drawImage(canvas, 0, 0);

  const a = document.createElement('a');
  a.download = `turbovision-${Date.now()}.png`;
  a.href     = snap.toDataURL('image/png');
  a.click();
  setStatus('Snapshot saved!', 'ok');
  setTimeout(() => setStatus('Live — webcam active', 'ok'), 2000);
});

// ══════════════════════════════════════════════════════════
// 15. RECORDING
// ══════════════════════════════════════════════════════════
recordBtn.addEventListener('click', toggleRecording);

function toggleRecording() {
  if (!state.stream) return;

  if (!state.isRecording) {
    state.recordedChunks = [];
    const mimeType = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
      ? 'video/webm;codecs=vp9' : 'video/webm';
    // Record from the canvas stream (includes overlays) rather than raw webcam
    const fps         = 30;
    const canvasStream = canvas.captureStream(fps);
    // Merge audio tracks from webcam if any
    state.stream.getAudioTracks().forEach(t => canvasStream.addTrack(t));

    state.mediaRecorder = new MediaRecorder(canvasStream, { mimeType, videoBitsPerSecond: 2_500_000 });
    state.mediaRecorder.ondataavailable = e => {
      if (e.data.size > 0) state.recordedChunks.push(e.data);
    };
    state.mediaRecorder.onstop = saveRecording;
    state.mediaRecorder.start(100);

    state.isRecording = true;
    recBadge.hidden   = false;
    recordBtn.textContent = '⏹ Stop Recording';
    recordBtn.classList.add('btn--danger');
    recordBtn.classList.remove('btn--secondary');

  } else {
    state.mediaRecorder.stop();
    state.isRecording = false;
    recBadge.hidden   = true;
    recordBtn.textContent = '🔴 Record';
    recordBtn.classList.remove('btn--danger');
    recordBtn.classList.add('btn--secondary');
  }
}

function saveRecording() {
  const blob = new Blob(state.recordedChunks, { type: 'video/webm' });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href = url;
  a.download = `turbovision-rec-${Date.now()}.webm`;
  a.click();
  URL.revokeObjectURL(url);
  setStatus('Recording saved!', 'ok');
}

// ══════════════════════════════════════════════════════════
// 16. FULLSCREEN
// ══════════════════════════════════════════════════════════
fullscreenBtn.addEventListener('click', () => {
  if (!document.fullscreenElement) {
    videoWrapper.requestFullscreen().catch(() => {});
    fullscreenBtn.textContent = '✕ Exit Full';
  } else {
    document.exitFullscreen();
    fullscreenBtn.textContent = '⛶ Fullscreen';
  }
});
document.addEventListener('fullscreenchange', () => {
  if (!document.fullscreenElement) fullscreenBtn.textContent = '⛶ Fullscreen';
});

// ══════════════════════════════════════════════════════════
// 17. SLIDERS
// ══════════════════════════════════════════════════════════
function syncSlider(slider, valEl, fillEl, stateKey) {
  const v = Number(slider.value);
  valEl.textContent = v;
  state[stateKey] = v / 100;
  const pct = ((v - Number(slider.min)) / (Number(slider.max) - Number(slider.min))) * 100;
  if (fillEl) fillEl.style.width = pct + '%';
  slider.setAttribute('aria-valuenow', v);
}

confSlider.addEventListener('input', () => syncSlider(confSlider, confVal, confFill, 'confThreshold'));
iouSlider.addEventListener('input',  () => syncSlider(iouSlider,  iouVal,  iouFill,  'iouThreshold'));

// Init fills
syncSlider(confSlider, confVal, confFill, 'confThreshold');
syncSlider(iouSlider,  iouVal,  iouFill,  'iouThreshold');

// ══════════════════════════════════════════════════════════
// 18. CLASS FILTER
// ══════════════════════════════════════════════════════════
classFilter.addEventListener('change', () => {
  const sel = Array.from(classFilter.selectedOptions).map(o => o.value);
  state.selectedClasses = new Set(sel);
  if (state.selectedClasses.has('all')) state.selectedClasses = new Set(['all']);
  // Immediately re-draw last frame with new filter (great for image mode)
  if (state.imageMode && state.lastBoxes) {
    drawDetections(filterBoxes(state.lastBoxes));
    updateObjectsList(filterBoxes(state.lastBoxes));
  }
});

// ══════════════════════════════════════════════════════════
// 19. THEME
// ══════════════════════════════════════════════════════════
themeSwitch.addEventListener('change', () => {
  document.body.classList.toggle('light-mode', themeSwitch.checked);
  drawFpsChart(); // re-color chart
});

// ══════════════════════════════════════════════════════════
// 20. MODEL SWITCH
// ══════════════════════════════════════════════════════════
modelSelect.addEventListener('change', async () => {
  const path = 'model/' + modelSelect.value;
  inferenceOverlay.hidden = false;
  setStatus('Loading model…', 'warn');
  setPill('Loading…', '');
  try {
    await initWorker(path);
    inferenceOverlay.hidden = true;
    setStatus('Model loaded. Ready.', 'ok');
    setPill(modelSelect.options[modelSelect.selectedIndex].text, 'ready');
  } catch (err) {
    inferenceOverlay.hidden = true;
    setStatus('Model load failed: ' + err.message, 'error');
    setPill('Error', 'error');
  }
});

// ══════════════════════════════════════════════════════════
// 21. KEYBOARD SHORTCUTS
// ══════════════════════════════════════════════════════════
shortcutsBtn.addEventListener('click', openShortcuts);
closeShortcuts.addEventListener('click', closeShortcutsModal);
shortcutsModal.addEventListener('click', e => {
  if (e.target === shortcutsModal) closeShortcutsModal();
});

function openShortcuts() {
  shortcutsModal.hidden = false;
  closeShortcuts.focus();
}
function closeShortcutsModal() {
  shortcutsModal.hidden = true;
  shortcutsBtn.focus();
}

document.addEventListener('keydown', e => {
  const tag = document.activeElement?.tagName;
  if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;

  switch (e.key) {
    case ' ':
    case 'Space':
      e.preventDefault();
      if (!state.stream && !state.imageMode) startCamera();
      else if (state.stream)                  stopCamera();
      break;
    case 'u': case 'U':  uploadBtn.click();    break;
    case 's': case 'S':  snapshotBtn.click();  break;
    case 'r': case 'R':  if (!recordBtn.disabled) recordBtn.click(); break;
    case 'f': case 'F':  fullscreenBtn.click(); break;
    case 't': case 'T':
      themeSwitch.checked = !themeSwitch.checked;
      themeSwitch.dispatchEvent(new Event('change'));
      break;
    case 'ArrowUp':
      e.preventDefault();
      confSlider.value = Math.min(90, Number(confSlider.value) + 5);
      confSlider.dispatchEvent(new Event('input'));
      break;
    case 'ArrowDown':
      e.preventDefault();
      confSlider.value = Math.max(10, Number(confSlider.value) - 5);
      confSlider.dispatchEvent(new Event('input'));
      break;
    case '?':
      if (shortcutsModal.hidden) openShortcuts(); else closeShortcutsModal();
      break;
    case 'Escape':
      if (!shortcutsModal.hidden) closeShortcutsModal();
      break;
  }
});

// ══════════════════════════════════════════════════════════
// 22. BUTTON WIRING
// ══════════════════════════════════════════════════════════
startBtn.addEventListener('click', startCamera);
stopBtn.addEventListener('click',  stopCamera);

// ══════════════════════════════════════════════════════════
// 23. BOOT SEQUENCE
// ══════════════════════════════════════════════════════════
(async () => {
  populateClassFilter();

  setSplash(10, 'Initializing ONNX Runtime…');
  await new Promise(r => setTimeout(r, 200));

  setSplash(35, 'Loading YOLOv8n model…');
  const modelPath = 'model/' + modelSelect.value;

  try {
    await initWorker(modelPath);
    setSplash(100, 'Ready!');
    setPill(modelSelect.options[modelSelect.selectedIndex].text, 'ready');
    await new Promise(r => setTimeout(r, 400));
    hideSplash();
    setStatus('Model loaded. Click Start Webcam or upload an image.', 'ok');
  } catch (err) {
    setSplash(100, 'Load failed: ' + err.message);
    setPill('Error', 'error');
    await new Promise(r => setTimeout(r, 800));
    hideSplash();
    setStatus('Model load failed: ' + err.message, 'error');
  }
})();