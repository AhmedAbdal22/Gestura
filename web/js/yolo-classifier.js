/**
 * @fileoverview YOLO11 ASL Classifier — browser inference via onnxruntime-web
 *
 * Pipeline (mirrors live_detect_yolo.py):
 *   1. MediaPipe hand landmarks → bounding box
 *   2. Crop + square-pad the hand region from the video frame
 *   3. Resize to 224×224, normalize to [0,1]
 *   4. Run YOLO11 classification ONNX model
 *   5. Return top prediction + top-3
 *
 * The ONNX model is loaded from /models/asl_yolo11.onnx (exported from
 * asl_yolo11_best.pt using: model.export(format='onnx', imgsz=224))
 */

/* ── Class labels (matches model.names from the .pt file) ─────────── */
const YOLO_CLASSES = [
  'A','B','C','D','E','F','G','H','I','J',
  'K','L','M','N','O','P','Q','R','S','T',
  'U','V','W','X','Y','Z','del','nothing','space'
];

/* ── ONNX Runtime Web — served locally from /js/vendor/ ───────────── */
const ORT_LOCAL = '/js/vendor/ort.min.js';

/** @type {any} ort namespace (lazy-loaded) */
let ort = null;

/** Load onnxruntime-web from local vendor folder */
async function loadORT() {
  if (ort) return ort;
  return new Promise((resolve, reject) => {
    if (window.ort) { ort = window.ort; resolve(ort); return; }
    const s = document.createElement('script');
    s.src = ORT_LOCAL;
    s.onload  = () => { ort = window.ort; resolve(ort); };
    s.onerror = () => reject(new Error('Failed to load onnxruntime-web from local vendor'));
    document.head.appendChild(s);
  });
}

/* ═══════════════════════════════════════════════════════════════════ */

export class YOLOClassifier {
  constructor() {
    /** @type {any} InferenceSession */
    this._session = null;
    /** @type {boolean} */
    this._ready = false;
    /** Offscreen canvas for preprocessing */
    this._canvas = document.createElement('canvas');
    this._canvas.width  = 224;
    this._canvas.height = 224;
    this._ctx = this._canvas.getContext('2d', { willReadFrequently: true });
  }

  /* ---------------------------------------------------------------- */
  /*  Initialization                                                   */
  /* ---------------------------------------------------------------- */

  /**
   * Load onnxruntime-web + the ONNX model file.
   * @returns {Promise<boolean>}
   */
  async initialize() {
    try {
      console.log('[YOLOClassifier] Loading onnxruntime-web…');
      await loadORT();
      console.log('[YOLOClassifier] ort loaded, loading ONNX model…');

      // Point WASM loader to local vendor directory
      ort.env.wasm.wasmPaths = '/js/vendor/';

      this._session = await ort.InferenceSession.create(
        '/models/asl_yolo11.onnx',
        { executionProviders: ['wasm'] }
      );

      console.log('[YOLOClassifier] ✓ ONNX session ready');
      console.log('[YOLOClassifier] Inputs:', this._session.inputNames);
      console.log('[YOLOClassifier] Outputs:', this._session.outputNames);

      this._ready = true;
      return true;
    } catch (err) {
      console.error('[YOLOClassifier] Init failed:', err);
      return false;
    }
  }

  get isReady() { return this._ready; }

  /* ---------------------------------------------------------------- */
  /*  Inference                                                         */
  /* ---------------------------------------------------------------- */

  /**
   * Classify a hand gesture given a video element + MediaPipe landmarks.
   *
   * @param {HTMLVideoElement} video   Live webcam feed
   * @param {Array}           landmarks  Normalized [x,y,z] from MediaPipe (21 points)
   * @returns {{ letter: string, confidence: number, top3: Array } | null}
   */
  classify(video, landmarks) {
    if (!this._ready || !this._session) return null;
    if (!landmarks || landmarks.length === 0) return null;

    try {
      /* ── Step 1: compute bounding box from landmarks ─────────────── */
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const PAD = 40; // pixels

      const xs = landmarks.map(p => p.x * vw);
      const ys = landmarks.map(p => p.y * vh);
      const minX = Math.max(0, Math.min(...xs) - PAD);
      const minY = Math.max(0, Math.min(...ys) - PAD);
      const maxX = Math.min(vw, Math.max(...xs) + PAD);
      const maxY = Math.min(vh, Math.max(...ys) + PAD);

      /* ── Step 2: square crop centred on the hand ─────────────────── */
      const size = Math.max(maxX - minX, maxY - minY);
      const cx   = (minX + maxX) / 2;
      const cy   = (minY + maxY) / 2;
      const x1   = Math.max(0, cx - size / 2);
      const y1   = Math.max(0, cy - size / 2);
      const w    = Math.min(vw - x1, size);
      const h    = Math.min(vh - y1, size);

      if (w < 10 || h < 10) return null;

      /* ── Step 3: draw crop into 224×224 offscreen canvas ─────────── */
      this._ctx.drawImage(video, x1, y1, w, h, 0, 0, 224, 224);
      const imgData = this._ctx.getImageData(0, 0, 224, 224).data;

      /* ── Step 4: build Float32 tensor [1, 3, 224, 224] NCHW ──────── */
      //  YOLO expects RGB channels first, normalized to [0, 1]
      const tensor = new Float32Array(1 * 3 * 224 * 224);
      for (let i = 0; i < 224 * 224; i++) {
        tensor[i]               = imgData[i * 4]     / 255; // R
        tensor[224*224 + i]     = imgData[i * 4 + 1] / 255; // G
        tensor[2*224*224 + i]   = imgData[i * 4 + 2] / 255; // B
      }

      return tensor; // Return tensor for async inference
    } catch (err) {
      console.error('[YOLOClassifier] Preprocessing error:', err);
      return null;
    }
  }

  /**
   * Full async inference: preprocess → run ONNX session → postprocess.
   *
   * @param {HTMLVideoElement} video
   * @param {Array}            landmarks
   * @returns {Promise<{ letter: string, confidence: number, top3: Array } | null>}
   */
  async predict(video, landmarks) {
    if (!this._ready || !this._session) return null;

    const tensorData = this.classify(video, landmarks);
    if (!tensorData) return null;

    try {
      const inputTensor = new ort.Tensor('float32', tensorData, [1, 3, 224, 224]);
      const inputName   = this._session.inputNames[0];
      const feeds       = { [inputName]: inputTensor };

      const results = await this._session.run(feeds);
      const outputName = this._session.outputNames[0];
      const output     = results[outputName].data; // Float32Array of logits/probs

      /* ── Softmax ─────────────────────────────────────────────────── */
      const probs = softmax(Array.from(output));

      /* ── Top prediction ──────────────────────────────────────────── */
      const top1Idx  = probs.indexOf(Math.max(...probs));
      const letter   = YOLO_CLASSES[top1Idx] ?? '?';
      const confidence = probs[top1Idx];

      /* ── Top 3 ───────────────────────────────────────────────────── */
      const indexed = probs.map((p, i) => [YOLO_CLASSES[i] ?? i, p]);
      indexed.sort((a, b) => b[1] - a[1]);
      const top3 = indexed.slice(0, 3).map(([l, c]) => ({ letter: l, confidence: c }));

      /* ── Filter noise labels ─────────────────────────────────────── */
      if (letter === 'nothing' || confidence < 0.15) return null;

      return { letter, confidence, top3 };
    } catch (err) {
      console.error('[YOLOClassifier] Inference error:', err);
      return null;
    }
  }
}

/* ── Helper: numerically stable softmax ──────────────────────────── */
function softmax(logits) {
  const maxLogit = Math.max(...logits);
  const exps     = logits.map(x => Math.exp(x - maxLogit));
  const sum      = exps.reduce((a, b) => a + b, 0);
  return exps.map(e => e / sum);
}
