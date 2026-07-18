/**
 * @fileoverview Premium hand skeleton renderer for ASL_DWY
 *
 * Design goals:
 *  - Single cohesive Aurora gradient (teal → purple) across the whole hand
 *  - Double-pass rendering: soft glow layer + crisp bright line on top
 *  - Clean joint dots — no colour noise, just white with alpha
 *  - Fingertip pulse rings for a live, premium feel
 *  - Depth shading using the MediaPipe z-value so the hand looks 3D
 *
 * @module hand-renderer
 * @version 2.0.0
 */

/* ──────────────────────────────────────────────────────────────
 *  Constants
 * ────────────────────────────────────────────────────────────── */

/** Aurora palette — RGB triplets for fast colour math. */
const C = {
  teal:    [0,   206, 201],   // #00CEC9
  purple:  [108,  92, 231],   // #6C5CE7
  pink:    [253, 121, 168],   // #FD79A8
  white:   [255, 255, 255],
};

/**
 * Linearly interpolate between two RGB arrays.
 * @param {number[]} a
 * @param {number[]} b
 * @param {number}   t  0 → a, 1 → b
 * @returns {string}    CSS rgba string
 */
function lerpRgba(a, b, t, alpha = 1) {
  const r = Math.round(a[0] + (b[0] - a[0]) * t);
  const g = Math.round(a[1] + (b[1] - a[1]) * t);
  const bl = Math.round(a[2] + (b[2] - a[2]) * t);
  return `rgba(${r},${g},${bl},${alpha})`;
}

/**
 * Map a landmark index 0-20 to a gradient t-value (0 = wrist, 1 = tip).
 * Used to give the whole hand a smooth colour sweep from teal to purple.
 */
const LANDMARK_T = [
  0.0,                          // 0  wrist
  0.2, 0.35, 0.50, 0.65,       // 1-4  thumb
  0.1, 0.30, 0.50, 0.70,       // 5-8  index
  0.1, 0.30, 0.50, 0.70,       // 9-12 middle
  0.1, 0.30, 0.50, 0.70,       // 13-16 ring
  0.1, 0.30, 0.50, 0.70,       // 17-20 pinky
];

/** MediaPipe bone topology — each pair is one bone segment. */
const CONNECTIONS = [
  // Thumb
  [0, 1], [1, 2], [2, 3], [3, 4],
  // Index
  [0, 5], [5, 6], [6, 7], [7, 8],
  // Middle
  [0, 9], [9, 10], [10, 11], [11, 12],
  // Ring
  [0, 13], [13, 14], [14, 15], [15, 16],
  // Pinky
  [0, 17], [17, 18], [18, 19], [19, 20],
  // Palm knuckles
  [5, 9], [9, 13], [13, 17],
];

/** Fingertip indices */
const FINGERTIPS = new Set([4, 8, 12, 16, 20]);

/** Knuckle (MCP) indices */
const KNUCKLES = new Set([5, 9, 13, 17]);

/* ──────────────────────────────────────────────────────────────
 *  HandRenderer
 * ────────────────────────────────────────────────────────────── */

export class HandRenderer {
  /**
   * @param {HTMLCanvasElement} canvas
   */
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx    = canvas.getContext('2d');

    /** Pulse ring animation phase (0-2π) per fingertip. */
    this._pulsePhase = 0;
    this._lastTime   = 0;
  }

  /* ── Public API ───────────────────────────────────────────── */

  /**
   * Render the hand skeleton onto the canvas.
   *
   * @param {Array<{x:number, y:number, z?:number}>} landmarks  21 normalised points.
   * @param {number} width   Canvas pixel width.
   * @param {number} height  Canvas pixel height.
   * @param {number} [confidence=1]  0-1, controls glow intensity.
   */
  draw(landmarks, width, height, confidence = 1) {
    if (!landmarks || landmarks.length < 21) return;

    const ctx = this.ctx;

    // Sync canvas size
    if (this.canvas.width  !== width)  this.canvas.width  = width;
    if (this.canvas.height !== height) this.canvas.height = height;

    ctx.clearRect(0, 0, width, height);

    // Advance pulse animation
    const now = performance.now();
    const dt  = Math.min((now - this._lastTime) / 1000, 0.05);
    this._lastTime   = now;
    this._pulsePhase = (this._pulsePhase + dt * 2.5) % (Math.PI * 2);

    // Pixel-space points
    // The video element is CSS-flipped (scaleX(-1)) so we mirror X here too
    // so landmarks align with what the user sees on screen.
    const pts = landmarks.map((lm) => ({
      x: (1 - lm.x) * width,
      y: lm.y * height,
      z: lm.z ?? 0,
    }));

    ctx.save();

    // --- Pass 1: soft glow bones ---
    this._drawBones(ctx, pts, confidence, true);

    // --- Pass 2: crisp bright bones ---
    this._drawBones(ctx, pts, confidence, false);

    // --- Joints ---
    this._drawJoints(ctx, pts, confidence);

    // --- Fingertip pulse rings ---
    this._drawFingertipRings(ctx, pts, confidence);

    ctx.restore();
  }

  /** Clear the canvas. */
  clear() {
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  /* ── Private ─────────────────────────────────────────────── */

  /**
   * Draw all bone connections.
   * @param {boolean} glowPass  true = fat blurry glow, false = thin bright line
   */
  _drawBones(ctx, pts, confidence, glowPass) {
    ctx.save();
    ctx.lineCap  = 'round';
    ctx.lineJoin = 'round';

    if (glowPass) {
      ctx.lineWidth  = 10;
      ctx.globalAlpha = 0.18 * confidence;
    } else {
      ctx.lineWidth  = 2.2;
      ctx.globalAlpha = 0.85 * confidence;
    }

    for (const [a, b] of CONNECTIONS) {
      const pa = pts[a];
      const pb = pts[b];

      const ta = LANDMARK_T[a];
      const tb = LANDMARK_T[b];

      // Depth cue: points closer to camera (more negative z) are brighter
      const depthAlpha = Math.max(0.5, 1 - Math.abs((pa.z + pb.z) / 2) * 4);

      // Build a short linear gradient along each bone
      const grad = ctx.createLinearGradient(pa.x, pa.y, pb.x, pb.y);
      grad.addColorStop(0, lerpRgba(C.teal, C.purple, ta, depthAlpha));
      grad.addColorStop(1, lerpRgba(C.teal, C.purple, tb, depthAlpha));

      ctx.strokeStyle = grad;

      if (glowPass) {
        ctx.shadowColor = lerpRgba(C.teal, C.purple, (ta + tb) / 2, 0.9);
        ctx.shadowBlur  = 14;
      } else {
        ctx.shadowBlur  = 0;
      }

      ctx.beginPath();
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
      ctx.stroke();
    }

    ctx.restore();
  }

  /**
   * Draw joint dots — small white circles at every landmark.
   */
  _drawJoints(ctx, pts, confidence) {
    ctx.save();

    for (let i = 0; i < pts.length; i++) {
      const { x, y, z } = pts[i];
      const isTip    = FINGERTIPS.has(i);
      const isWrist  = i === 0;
      const isKnuckle= KNUCKLES.has(i);

      // Size hierarchy
      const r = isTip ? 5 : isWrist ? 5 : isKnuckle ? 3.5 : 2.5;

      // Depth brightness
      const depthAlpha = Math.max(0.5, 1 - Math.abs(z) * 4);
      const tVal = LANDMARK_T[i];

      // Glow ring behind the dot
      ctx.beginPath();
      ctx.arc(x, y, r + 3, 0, Math.PI * 2);
      ctx.fillStyle = lerpRgba(C.teal, C.purple, tVal, 0.15 * confidence);
      ctx.fill();

      // Solid filled dot
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = lerpRgba(C.teal, C.purple, tVal, depthAlpha * confidence);
      ctx.shadowColor = lerpRgba(C.teal, C.purple, tVal, 0.8);
      ctx.shadowBlur  = isTip ? 10 : 5;
      ctx.fill();

      // White specular highlight
      ctx.shadowBlur = 0;
      ctx.beginPath();
      ctx.arc(x - r * 0.25, y - r * 0.3, r * 0.38, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(255,255,255,${0.55 * confidence})`;
      ctx.fill();
    }

    ctx.restore();
  }

  /**
   * Animated expanding ring at each fingertip — gives a living, glowing feel.
   */
  _drawFingertipRings(ctx, pts, confidence) {
    if (confidence < 0.5) return;

    ctx.save();

    const tips = [4, 8, 12, 16, 20];
    tips.forEach((idx, fi) => {
      const { x, y } = pts[idx];
      const tVal  = LANDMARK_T[idx];

      // Each fingertip has a slightly offset phase so they don't all pulse together
      const phase = (this._pulsePhase + fi * 0.8) % (Math.PI * 2);
      const pulse = (Math.sin(phase) + 1) / 2;  // 0-1

      const ringR   = 7 + pulse * 8;
      const ringAlpha = (1 - pulse) * 0.35 * confidence;

      ctx.beginPath();
      ctx.arc(x, y, ringR, 0, Math.PI * 2);
      ctx.strokeStyle = lerpRgba(C.teal, C.pink, tVal * 0.5, ringAlpha);
      ctx.lineWidth   = 1.5;
      ctx.shadowColor = lerpRgba(C.teal, C.purple, tVal, 0.6);
      ctx.shadowBlur  = 8;
      ctx.stroke();
    });

    ctx.restore();
  }
}
