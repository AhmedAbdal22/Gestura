/**
 * @fileoverview Pure JavaScript MLP classifier for ASL hand sign recognition.
 *
 * Loads weights exported from a PyTorch model (stored as JSON) and runs
 * inference entirely in the browser — zero ML-framework dependencies.
 *
 * Architecture:
 *   Linear(63 → 256) → BatchNorm(256) → ReLU
 *   Linear(256 → 128) → BatchNorm(128) → ReLU
 *   Linear(128 →  64) → BatchNorm(64)  → ReLU
 *   Linear(64  →  24) → Softmax
 *
 * @module classifier
 * @version 1.0.0
 */

/* ──────────────────────────────────────────────────────────────
 *  ASLClassifier
 * ────────────────────────────────────────────────────────────── */

export class ASLClassifier {
  /**
   * Create an ASLClassifier instance.
   * Call {@link ASLClassifier#load} before using {@link ASLClassifier#predict}.
   */
  constructor() {
    /** @type {Object|null} Raw weight tensors keyed by layer name */
    this.weights = null;

    /** @type {string[]|null} Ordered class labels (length 24) */
    this.classes = null;

    /** @type {boolean} Whether the model has been loaded successfully */
    this.loaded = false;
  }

  /* ── Loading ─────────────────────────────────────────────── */

  /**
   * Fetch the JSON weight file and prepare the model for inference.
   *
   * @param {string} [modelPath='models/model_weights.json'] - Relative or
   *   absolute URL to the exported model weights.
   * @returns {Promise<ASLClassifier>} The classifier instance (for chaining).
   * @throws {Error} If the fetch fails or the JSON is malformed.
   *
   * @example
   * const clf = await new ASLClassifier().load();
   * const result = clf.predict(landmarks);
   */
  async load(modelPath = 'models/model_weights.json') {
    try {
      const response = await fetch(modelPath);

      if (!response.ok) {
        throw new Error(
          `Failed to fetch model weights: ${response.status} ${response.statusText}`
        );
      }

      const data = await response.json();

      /* ── Validate minimum required keys ── */
      if (!data.weights || !data.classes) {
        throw new Error(
          'Invalid model file: missing "weights" or "classes" key.'
        );
      }

      this.weights = data.weights;
      this.classes = data.classes;
      this.loaded = true;

      console.log(
        `%c✦ ASL Classifier loaded — ${this.classes.length} classes`,
        'color:#00CEC9;font-weight:bold'
      );

      return this;
    } catch (err) {
      console.error('ASLClassifier.load():', err);
      throw err;
    }
  }

  /* ── Inference ───────────────────────────────────────────── */

  /**
   * Run a forward pass through the MLP and return the predicted class.
   *
   * @param {Float32Array|number[]} features - 63-element vector of normalised
   *   hand landmarks (21 points × 3 coords each).
   * @returns {{
   *   letter:     string,
   *   confidence: number,
   *   top3:       {letter: string, confidence: number}[]
   * }} Prediction result with the top-1 class, its softmax probability,
   *   and the top-3 ranked predictions.
   * @throws {Error} If the model has not been loaded or features length is wrong.
   */
  predict(features) {
    if (!this.loaded) {
      throw new Error('Model not loaded. Call load() first.');
    }

    /* Normalise input to a plain Array<number> */
    let x = features instanceof Float32Array
      ? Array.from(features)
      : [...features];

    if (x.length !== 63) {
      throw new Error(
        `Expected 63 input features, received ${x.length}.`
      );
    }

    const w = this.weights;

    /* ── Block 1: Linear(63→256) → BN → ReLU ── */
    x = this._linear(x, w['net.0.weight'], w['net.0.bias']);
    x = this._batchNorm(
      x,
      w['net.1.weight'],
      w['net.1.bias'],
      w['net.1.running_mean'],
      w['net.1.running_var']
    );
    x = this._relu(x);

    /* ── Block 2: Linear(256→128) → BN → ReLU ── */
    x = this._linear(x, w['net.4.weight'], w['net.4.bias']);
    x = this._batchNorm(
      x,
      w['net.5.weight'],
      w['net.5.bias'],
      w['net.5.running_mean'],
      w['net.5.running_var']
    );
    x = this._relu(x);

    /* ── Block 3: Linear(128→64) → BN → ReLU ── */
    x = this._linear(x, w['net.8.weight'], w['net.8.bias']);
    x = this._batchNorm(
      x,
      w['net.9.weight'],
      w['net.9.bias'],
      w['net.9.running_mean'],
      w['net.9.running_var']
    );
    x = this._relu(x);

    /* ── Final: Linear(64→24) → Softmax ── */
    x = this._linear(x, w['net.12.weight'], w['net.12.bias']);
    const probs = this._softmax(x);

    /* ── Decode results ── */
    return this._decodeOutput(probs);
  }

  /* ── Math helpers ────────────────────────────────────────── */

  /**
   * Fully-connected (dense) layer: y = W·x + b.
   *
   * @param {number[]} input  - Input vector of length *in*.
   * @param {number[][]} weight - Weight matrix of shape [out, in].
   * @param {number[]} bias   - Bias vector of length *out*.
   * @returns {number[]} Output vector of length *out*.
   * @private
   */
  _linear(input, weight, bias) {
    const outSize = weight.length;
    const output = new Array(outSize);

    for (let i = 0; i < outSize; i++) {
      const row = weight[i];
      let sum = bias[i];
      for (let j = 0, len = row.length; j < len; j++) {
        sum += row[j] * input[j];
      }
      output[i] = sum;
    }

    return output;
  }

  /**
   * Batch Normalisation (evaluation / inference mode).
   *
   * y = ((x − μ) / √(σ² + ε)) · γ + β
   *
   * @param {number[]} input       - Input vector.
   * @param {number[]} weight      - Learned scale (γ).
   * @param {number[]} bias        - Learned shift (β).
   * @param {number[]} runningMean - Running mean (μ) from training.
   * @param {number[]} runningVar  - Running variance (σ²) from training.
   * @param {number}   [eps=1e-5]  - Numerical stability constant.
   * @returns {number[]} Normalised output vector.
   * @private
   */
  _batchNorm(input, weight, bias, runningMean, runningVar, eps = 1e-5) {
    const len = input.length;
    const output = new Array(len);

    for (let i = 0; i < len; i++) {
      const normalized = (input[i] - runningMean[i]) / Math.sqrt(runningVar[i] + eps);
      output[i] = normalized * weight[i] + bias[i];
    }

    return output;
  }

  /**
   * Rectified Linear Unit: y = max(0, x).
   *
   * @param {number[]} input - Input vector.
   * @returns {number[]} Output vector with negatives clamped to zero.
   * @private
   */
  _relu(input) {
    const len = input.length;
    const output = new Array(len);

    for (let i = 0; i < len; i++) {
      output[i] = input[i] > 0 ? input[i] : 0;
    }

    return output;
  }

  /**
   * Softmax — numerically stable version (subtract max before exp).
   *
   * @param {number[]} input - Raw logits vector.
   * @returns {number[]} Probability distribution that sums to 1.
   * @private
   */
  _softmax(input) {
    const len = input.length;

    /* Find the max for numerical stability */
    let max = -Infinity;
    for (let i = 0; i < len; i++) {
      if (input[i] > max) max = input[i];
    }

    /* Exponentiate and sum */
    const exps = new Array(len);
    let sum = 0;
    for (let i = 0; i < len; i++) {
      exps[i] = Math.exp(input[i] - max);
      sum += exps[i];
    }

    /* Normalise */
    for (let i = 0; i < len; i++) {
      exps[i] /= sum;
    }

    return exps;
  }

  /* ── Output decoding ─────────────────────────────────────── */

  /**
   * Turn a probability vector into a structured prediction result.
   *
   * @param {number[]} probs - Softmax probabilities (length = num classes).
   * @returns {{letter: string, confidence: number, top3: {letter: string, confidence: number}[]}}
   * @private
   */
  _decodeOutput(probs) {
    /* Build index-probability pairs and sort descending */
    const indexed = probs.map((p, i) => ({ index: i, probability: p }));
    indexed.sort((a, b) => b.probability - a.probability);

    const top1 = indexed[0];
    const top3 = indexed.slice(0, 3).map((item) => ({
      letter:     this.classes[item.index],
      confidence: Math.round(item.probability * 10000) / 10000,
    }));

    return {
      letter:     this.classes[top1.index],
      confidence: Math.round(top1.probability * 10000) / 10000,
      top3,
    };
  }
}
