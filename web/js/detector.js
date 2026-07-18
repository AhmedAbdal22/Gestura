/**
 * @fileoverview MediaPipe Hand Detection Module for ASL_DWY
 * 
 * Handles real-time hand landmark detection using the MediaPipe Tasks Vision SDK.
 * Provides normalized 63-feature extraction (21 landmarks × 3 axes) for downstream
 * ASL letter classification via the MLP model.
 * 
 * @module detector
 * @version 1.0.0
 */

import {
  HandLandmarker,
  FilesetResolver
} from './vendor/vision_bundle.mjs';

/**
 * Local path to the hand landmarker model (bundled in APK / served locally).
 * Falls back to the Google CDN if the local file isn't found yet.
 */
const MODEL_URL = '/models/hand_landmarker.task';

/**
 * Wraps the MediaPipe HandLandmarker for single-hand video-mode detection
 * and exposes a convenience method that returns wrist-relative normalised
 * landmark features ready for the classifier.
 *
 * @example
 * ```js
 * const detector = new HandDetector();
 * await detector.initialize();
 * const results = detector.detect(videoEl, performance.now());
 * if (results?.landmarks?.length) {
 *   const features = detector.extractNormalizedLandmarks(results.landmarks[0]);
 * }
 * ```
 */
export class HandDetector {
  constructor() {
    /** @type {HandLandmarker|null} */
    this.handLandmarker = null;

    /** Whether the detector has been successfully initialised */
    this.running = false;

    /**
     * Guards against duplicate frames — MediaPipe throws when a timestamp
     * is re-used with `detectForVideo`.
     * @private
     */
    this.lastVideoTime = -1;
  }

  /* ------------------------------------------------------------------ */
  /*  Lifecycle                                                          */
  /* ------------------------------------------------------------------ */

  /**
   * Asynchronously loads the MediaPipe WASM runtime and the hand-landmarker
   * model from CDN.  Call once before the first {@link detect} invocation.
   *
   * @returns {Promise<boolean>} `true` when initialisation succeeds,
   *   `false` on any failure (logged to console).
   */
  async initialize() {
    try {
      console.log('[HandDetector] Resolving vision WASM fileset…');
      const vision = await FilesetResolver.forVisionTasks(
        '/js/vendor/wasm'   // local WASM files — works offline in Capacitor APK
      );

      console.log('[HandDetector] Creating HandLandmarker…');
      this.handLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: MODEL_URL,
          delegate: 'GPU'                // Falls back to CPU automatically
        },
        numHands: 1,
        runningMode: 'VIDEO',
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5
      });

      this.running = true;
      console.log('[HandDetector] ✓ Initialised successfully');
      return true;
    } catch (err) {
      console.error('[HandDetector] Initialisation failed:', err);
      this.running = false;
      return false;
    }
  }

  /* ------------------------------------------------------------------ */
  /*  Detection                                                          */
  /* ------------------------------------------------------------------ */

  /**
   * Run landmark detection on the current video frame.
   *
   * @param {HTMLVideoElement} videoElement — Must be playing and have valid
   *   `videoWidth` / `videoHeight`.
   * @param {number} timestamp — Monotonically increasing timestamp in **ms**
   *   (e.g. from `performance.now()`).  Duplicate timestamps are silently
   *   skipped and return `null`.
   *
   * @returns {{ landmarks: Array, worldLandmarks: Array, handedness: Array }|null}
   *   MediaPipe result object, or `null` when no hand is detected, the
   *   detector is not ready, or the frame has already been processed.
   */
  detect(videoElement, timestamp) {
    if (!this.handLandmarker || !this.running) {
      return null;
    }

    // Avoid re-processing the same frame (causes MediaPipe to throw)
    if (timestamp <= this.lastVideoTime) {
      return null;
    }

    // Ensure the video actually has data to sample
    if (videoElement.readyState < 2) {
      return null;
    }

    this.lastVideoTime = timestamp;

    try {
      const results = this.handLandmarker.detectForVideo(videoElement, timestamp);

      // Return null when no hands are present
      if (!results || !results.landmarks || results.landmarks.length === 0) {
        return null;
      }

      return results;
    } catch (err) {
      console.warn('[HandDetector] Detection error:', err.message);
      return null;
    }
  }

  /* ------------------------------------------------------------------ */
  /*  Feature extraction                                                 */
  /* ------------------------------------------------------------------ */

  /**
   * Produce a wrist-relative normalised feature vector from raw MediaPipe
   * landmarks.  The wrist (index 0) becomes the origin so that hand
   * position in the frame is invariant.
   *
   * Layout: `[Δx₀, Δy₀, Δz₀,  Δx₁, Δy₁, Δz₁, …, Δx₂₀, Δy₂₀, Δz₂₀]`
   * — 21 landmarks × 3 components = **63 values**.
   *
   * @param {Array<{x: number, y: number, z: number}>} landmarks —
   *   The 21-point hand landmark array from MediaPipe.
   * @returns {Float32Array} 63-element feature vector.
   */
  extractNormalizedLandmarks(landmarks) {
    const features = new Float32Array(63);
    const wrist = landmarks[0];

    for (let i = 0; i < 21; i++) {
      const lm = landmarks[i];
      features[i * 3 + 0] = lm.x - wrist.x;
      features[i * 3 + 1] = lm.y - wrist.y;
      features[i * 3 + 2] = lm.z - wrist.z;
    }

    return features;
  }

  /* ------------------------------------------------------------------ */
  /*  Cleanup                                                            */
  /* ------------------------------------------------------------------ */

  /**
   * Release the underlying HandLandmarker and free GPU / WASM resources.
   * Safe to call multiple times.
   */
  close() {
    if (this.handLandmarker) {
      try {
        this.handLandmarker.close();
        console.log('[HandDetector] Closed and resources released');
      } catch (err) {
        console.warn('[HandDetector] Error during close:', err.message);
      }
      this.handLandmarker = null;
    }
    this.running = false;
    this.lastVideoTime = -1;
  }
}
