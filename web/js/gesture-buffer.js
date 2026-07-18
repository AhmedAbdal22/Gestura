/**
 * @fileoverview Prediction smoothing and hold-to-confirm buffer for ASL
 * gesture recognition.
 *
 * Port of the Python `gesture_buffer.py` module. Provides:
 *   • Sliding-window majority vote for flicker reduction
 *   • Dwell-time (hold) confirmation before committing a letter
 *   • Confidence gating to reject low-quality predictions
 *   • Special-case handling for "space", "del", and "nothing"
 *
 * @module gesture-buffer
 * @version 1.0.0
 */

/* ──────────────────────────────────────────────────────────────
 *  GestureBuffer
 * ────────────────────────────────────────────────────────────── */

export class GestureBuffer {
  /**
   * @typedef {Object} GestureBufferOptions
   * @property {number} [holdTime=1.0]             Seconds the user must hold a
   *   sign before it is committed to the text.
   * @property {number} [confidenceThreshold=0.6]  Minimum smoothed confidence
   *   required for a letter to be eligible for confirmation.
   * @property {number} [smoothingWindow=7]        Number of recent predictions
   *   to keep for the majority-vote filter.
   */

  /**
   * Create a GestureBuffer.
   *
   * @param {GestureBufferOptions} [options={}]
   */
  constructor(options = {}) {
    /** @type {number} Hold duration in seconds */
    this.holdTime = options.holdTime ?? 1.0;

    /** @type {number} Minimum confidence to accept a letter */
    this.confidenceThreshold = options.confidenceThreshold ?? 0.6;

    /** @type {number} Sliding window size for majority vote */
    this.smoothingWindow = options.smoothingWindow ?? 7;

    /**
     * Recent prediction history.
     * @type {{letter: string, confidence: number}[]}
     */
    this.history = [];

    /** @type {string|null} Current candidate letter being held */
    this.currentLetter = null;

    /** @type {number|null} Timestamp (ms) when the current letter started */
    this.letterStartTime = null;

    /** @type {string} Accumulated confirmed text */
    this.text = '';
  }

  /* ── Primary API ─────────────────────────────────────────── */

  /**
   * @typedef {Object} GestureState
   * @property {string|null}  smoothedLetter     Majority-voted letter from the
   *   sliding window (or `null` if nothing/empty).
   * @property {number}       smoothedConfidence  Average confidence of the
   *   majority letter in the window.
   * @property {number}       holdProgress        0 → 1 progress towards the
   *   hold-time confirmation threshold.
   * @property {string}       text                Full confirmed text so far.
   * @property {boolean}      justConfirmed       `true` on the exact frame a
   *   letter was committed to the text.
   */

  /**
   * Feed a new frame prediction into the buffer.
   *
   * @param {string}  letter      Predicted letter from the classifier.
   * @param {number}  confidence  Softmax confidence (0 – 1).
   * @returns {GestureState} Current state after processing.
   */
  update(letter, confidence) {
    const now = performance.now();
    let justConfirmed = false;

    /* ── 1. Push into sliding window ── */
    this.history.push({ letter, confidence });
    if (this.history.length > this.smoothingWindow) {
      this.history.shift();
    }

    /* ── 2. Majority vote ── */
    const { smoothedLetter, smoothedConfidence } = this._majorityVote();

    /* ── 3. Hold-to-confirm logic ── */
    let holdProgress = 0;

    if (
      smoothedLetter &&
      smoothedLetter !== 'nothing' &&
      smoothedConfidence >= this.confidenceThreshold
    ) {
      if (smoothedLetter === this.currentLetter) {
        /* Still holding the same letter — compute progress */
        const elapsed = (now - this.letterStartTime) / 1000; // → seconds
        holdProgress = Math.min(elapsed / this.holdTime, 1);

        if (holdProgress >= 1) {
          /* ✅ Confirmed! Commit to text */
          this._commitLetter(smoothedLetter);
          justConfirmed = true;
          holdProgress = 0;

          /* Reset for next letter */
          this.currentLetter = null;
          this.letterStartTime = null;
          this.history = [];
        }
      } else {
        /* New letter detected — restart hold timer */
        this.currentLetter = smoothedLetter;
        this.letterStartTime = now;
        holdProgress = 0;
      }
    } else {
      /* Below threshold or "nothing" — reset hold */
      this.currentLetter = null;
      this.letterStartTime = null;
      holdProgress = 0;
    }

    return {
      smoothedLetter,
      smoothedConfidence,
      holdProgress,
      text: this.text,
      justConfirmed,
    };
  }

  /* ── Text manipulation ───────────────────────────────────── */

  /**
   * Clear all state — text, history, and hold timer.
   */
  clear() {
    this.text = '';
    this.history = [];
    this.currentLetter = null;
    this.letterStartTime = null;
  }

  /**
   * Remove the last character from the confirmed text.
   */
  backspace() {
    this.text = this.text.slice(0, -1);
  }

  /**
   * Append a space to the confirmed text.
   */
  addSpace() {
    this.text += ' ';
  }

  /**
   * Get the current confirmed text.
   *
   * @returns {string}
   */
  getText() {
    return this.text;
  }

  /**
   * Reset prediction state (history + hold) but keep the text intact.
   */
  reset() {
    this.history = [];
    this.currentLetter = null;
    this.letterStartTime = null;
  }

  /* ── Internal helpers ────────────────────────────────────── */

  /**
   * Run majority-vote smoothing over the sliding window.
   *
   * @returns {{smoothedLetter: string|null, smoothedConfidence: number}}
   * @private
   */
  _majorityVote() {
    if (this.history.length === 0) {
      return { smoothedLetter: null, smoothedConfidence: 0 };
    }

    /* Tally votes and accumulate confidences per letter */
    /** @type {Map<string, {count: number, totalConf: number}>} */
    const votes = new Map();

    for (const entry of this.history) {
      const existing = votes.get(entry.letter);
      if (existing) {
        existing.count += 1;
        existing.totalConf += entry.confidence;
      } else {
        votes.set(entry.letter, { count: 1, totalConf: entry.confidence });
      }
    }

    /* Find the letter with the most votes */
    let bestLetter = null;
    let bestCount = 0;
    let bestTotalConf = 0;

    for (const [letter, data] of votes) {
      if (
        data.count > bestCount ||
        (data.count === bestCount && data.totalConf > bestTotalConf)
      ) {
        bestLetter = letter;
        bestCount = data.count;
        bestTotalConf = data.totalConf;
      }
    }

    const smoothedConfidence =
      bestCount > 0
        ? Math.round((bestTotalConf / bestCount) * 10000) / 10000
        : 0;

    return { smoothedLetter: bestLetter, smoothedConfidence };
  }

  /**
   * Commit a confirmed letter to the text buffer, handling special gestures.
   *
   * @param {string} letter - The confirmed letter/gesture name.
   * @private
   */
  _commitLetter(letter) {
    const lower = letter.toLowerCase();

    switch (lower) {
      case 'space':
        this.text += ' ';
        break;
      case 'del':
      case 'delete':
        this.text = this.text.slice(0, -1);
        break;
      case 'nothing':
        /* Intentionally ignored */
        break;
      default:
        this.text += letter;
        break;
    }
  }
}
