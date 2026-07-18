/**
 * @fileoverview MediaPipe Gesture Recognizer wrapper for GESTURA
 *
 * Uses the MediaPipe Tasks Vision GestureRecognizer to detect
 * 7 standard hand gestures. Provides the same interface as
 * HandDetector so app.js can swap models transparently.
 *
 * @module gesture-recognizer
 * @version 1.0.0
 */

import {
  GestureRecognizer,
  FilesetResolver,
} from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs';

const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task';

export class GestureRecognizerModel {
  constructor() {
    /** @type {GestureRecognizer|null} */
    this.recognizer   = null;
    this.running      = false;
    this.lastVideoTime = -1;

    // Mirrors HandDetector interface so app.js can use either
    this.handLandmarker = null; // not used but keeps interface compatible
  }

  async initialize() {
    try {
      console.log('[GestureRecognizer] Resolving vision WASM…');
      const vision = await FilesetResolver.forVisionTasks(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm'
      );

      console.log('[GestureRecognizer] Loading model…');
      this.recognizer = await GestureRecognizer.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: MODEL_URL,
          delegate: 'GPU',
        },
        numHands: 1,
        runningMode: 'VIDEO',
      });

      this.running = true;
      console.log('[GestureRecognizer] ✓ Ready');
      return true;
    } catch (err) {
      console.error('[GestureRecognizer] Init failed:', err);
      this.running = false;
      return false;
    }
  }

  /**
   * Detect gestures on the current video frame.
   * Returns {landmarks, gestures} or null.
   */
  detect(videoElement, timestamp) {
    if (!this.recognizer || !this.running) return null;
    if (timestamp <= this.lastVideoTime)    return null;
    if (videoElement.readyState < 2)       return null;

    this.lastVideoTime = timestamp;

    try {
      const result = this.recognizer.recognizeForVideo(videoElement, timestamp);
      if (!result?.landmarks?.length) return null;
      return result;
    } catch (err) {
      console.warn('[GestureRecognizer] Error:', err.message);
      return null;
    }
  }

  /**
   * Extract normalized landmarks — same as HandDetector.extractNormalizedLandmarks
   * so the hand renderer still works.
   */
  extractNormalizedLandmarks(landmarks) {
    const features = new Float32Array(63);
    const wrist    = landmarks[0];
    for (let i = 0; i < 21; i++) {
      const lm = landmarks[i];
      features[i * 3 + 0] = lm.x - wrist.x;
      features[i * 3 + 1] = lm.y - wrist.y;
      features[i * 3 + 2] = lm.z - wrist.z;
    }
    return features;
  }

  /**
   * Classify from a GestureRecognizer result.
   * Returns the same shape as ASLClassifier.classify() → {letter, confidence, top3}
   */
  classifyFromResult(result) {
    if (!result?.gestures?.[0]?.length) return null;

    const gestures = result.gestures[0]; // array of {categoryName, score}
    const sorted   = [...gestures].sort((a, b) => b.score - a.score);
    const top      = sorted[0];

    return {
      letter:     top.categoryName,
      confidence: top.score,
      top3: sorted.slice(0, 3).map((g) => ({
        letter:     g.categoryName,
        confidence: g.score,
      })),
    };
  }

  close() {
    if (this.recognizer) {
      try { this.recognizer.close(); } catch (_) {}
      this.recognizer = null;
    }
    this.running      = false;
    this.lastVideoTime = -1;
  }
}
