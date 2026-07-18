/**
 * @fileoverview GESTURA — Main Application Orchestrator
 *
 * Entry-point ES module. Wires together:
 *   • MediaPipe hand detection      (detector.js)
 *   • MLP classification            (classifier.js)
 *   • Gesture buffering             (gesture-buffer.js)
 *   • Canvas hand-skeleton render   (hand-renderer.js)
 *   • DOM / animation updates       (ui.js)
 *   • Model registry & switching    (model-registry.js)
 *
 * @module app
 * @version 2.0.0
 */

import { HandDetector }               from './detector.js';
import { ASLClassifier }             from './classifier.js';
import { GestureBuffer }             from './gesture-buffer.js';
import { HandRenderer }              from './hand-renderer.js';
import { UI }                        from './ui.js';
import { MODEL_REGISTRY, getModelById } from './model-registry.js';
// GestureRecognizerModel and YOLOClassifier are loaded dynamically on demand

/* ═══════════════════════════════════════════════════════════════════ */
/*  ASL Letter Descriptions (used on the Learn page modal)            */
/* ═══════════════════════════════════════════════════════════════════ */

/** @type {Record<string, string>} */
const ASL_DESCRIPTIONS = {
  A: 'Make a fist with your thumb resting on the side of your index finger, not tucked inside.',
  B: 'Hold all four fingers straight up and together, with the thumb folded across the palm.',
  C: 'Curve all fingers and thumb into a C shape, as if holding a small cup.',
  D: 'Touch the tips of the middle, ring, and pinky fingers to the thumb; extend the index finger straight up.',
  E: 'Curl all four fingertips down to touch the palm, with the thumb tucked in front of the fingers.',
  F: 'Touch the tip of the index finger to the thumb forming a circle; extend the remaining three fingers straight up.',
  G: 'Point the index finger and thumb sideways (parallel to the ground), with other fingers curled in.',
  H: 'Extend the index and middle fingers together sideways (horizontally), with other fingers and thumb curled.',
  I: 'Make a fist with the pinky finger extended straight up; thumb rests across the front of the fingers.',
  J: 'Start with the I handshape (pinky up), then trace the letter J in the air by sweeping the pinky downward and curving it.',
  K: 'Extend the index and middle fingers upward in a V shape with the thumb touching the middle finger between the first and second knuckle.',
  L: 'Extend the index finger up and the thumb out to the side, forming an L shape; curl the remaining fingers.',
  M: 'Tuck the thumb under the index, middle, and ring fingers, which are draped over the thumb.',
  N: 'Tuck the thumb under the index and middle fingers, which are draped over the thumb.',
  O: 'Curve all fingers and the thumb to form an O shape, with fingertips touching the thumb tip.',
  P: 'Like the K handshape but tilted downward at the wrist so the middle finger points toward the ground.',
  Q: 'Like the G handshape but tilted downward at the wrist so the index finger and thumb point toward the ground.',
  R: 'Cross the index and middle fingers (index in front), extending them upward; curl the remaining fingers.',
  S: 'Make a fist with the thumb wrapped over the front of the curled fingers.',
  T: 'Tuck the thumb between the index and middle fingers while making a fist.',
  U: 'Extend the index and middle fingers straight up and together; curl the other fingers with the thumb.',
  V: 'Extend the index and middle fingers straight up and apart in a V shape; curl the other fingers.',
  W: 'Extend the index, middle, and ring fingers straight up and apart; the thumb holds down the pinky.',
  X: 'Hold up the index finger and bend it into a hook shape at the top knuckle; curl all other fingers.',
  Y: 'Extend the thumb and pinky outward; curl the index, middle, and ring fingers into the palm.',
  Z: 'Extend the index finger and trace the letter Z in the air, moving right, diagonally down-left, then right again.',
};

/* ═══════════════════════════════════════════════════════════════════ */
/*  Application Class                                                 */
/* ═══════════════════════════════════════════════════════════════════ */

class GesturaApp {
  constructor() {
    /** @type {HandDetector} */
    this.detector   = new HandDetector();
    /** @type {ASLClassifier} */
    this.classifier = new ASLClassifier();
    /** @type {GestureBuffer} */
    this.buffer     = new GestureBuffer();
    /** @type {HandRenderer|null} */
    this.renderer   = null;
    /** @type {UI|null} */
    this.ui         = null;

    /** Currently active model ID @type {string} */
    this.activeModelId = 'landmark-mlp';
    /** GestureRecognizer instance (lazy-loaded) @type {GestureRecognizerModel|null} */
    this._gestureRecognizer = null;
    /** YOLO11 classifier (lazy-loaded via ONNX) @type {YOLOClassifier|null} */
    this._yoloClassifier = null;
    /** Throttle YOLO to every N frames (ONNX is async) */
    this._yoloFrameCount = 0;
    this._yoloPending    = false;
    this._yoloPrediction = null;

    /** @type {HTMLVideoElement|null} */
    this.video  = null;
    /** @type {HTMLCanvasElement|null} */
    this.canvas = null;
    /** @type {MediaStream|null} */
    this.stream = null;

    /** @private */
    this.animationId = null;
    /** @private */
    this.isRunning   = false;

    // Bind the loop once so we can cleanly cancel it
    this._boundDetectLoop = this.detectLoop.bind(this);
  }

  /* ================================================================ */
  /*  Bootstrap                                                        */
  /* ================================================================ */

  /**
   * Master initialisation — called once on `DOMContentLoaded`.
   * Loads the UI, sets up routing & event listeners, then loads the ML
   * pipeline (model + MediaPipe) in parallel.
   */
  async init() {
    console.log('[GESTURA] Initialising…');

    /* ── DOM references ────────────────────────────────────────── */
    this.video  = document.getElementById('webcamVideo');
    this.canvas = document.getElementById('webcamCanvas');
    this.ui     = new UI();

    /* ── routing & listeners ───────────────────────────────────── */
    this.setupNavigation();
    this.setupEventListeners();
    this.setupModelSelector();

    /* ── pipeline ────────────────────────────────────────────────── */
    this.ui.setStatus('loading', 'Loading models…');

    try {
      const [modelOk, detectorOk] = await Promise.all([
        this._loadClassifier(),
        this.detector.initialize(),
      ]);

      if (modelOk && detectorOk) {
        this.ui.setStatus('ready', 'Ready — start camera');
        console.log('[ASLApp] ✓ Pipeline ready');
      } else {
        const failedParts = [];
        if (!modelOk)    failedParts.push('classifier');
        if (!detectorOk) failedParts.push('hand detector');
        this.ui.setStatus('error', `Failed to load: ${failedParts.join(', ')}`);
        console.error('[ASLApp] Pipeline partially failed:', failedParts);
      }
    } catch (err) {
      console.error('[ASLApp] Fatal init error:', err);
      this.ui.setStatus('error', 'Initialisation error');
    }
  }

  /* ================================================================ */
  /*  Model Loading                                                    */
  /* ================================================================ */

  /**
   * Load the ONNX MLP classifier and update the UI with class count.
   *
   * @private
   * @returns {Promise<boolean>}
   */
  async _loadClassifier() {
    try {
      const ok = await this.classifier.load();
      if (ok) {
        const count = this.classifier.classes?.length ?? '—';
        this.ui.setModelInfo(count, 'Loaded');
        console.log(`[ASLApp] Classifier loaded — ${count} classes`);
      } else {
        this.ui.setModelInfo('—', 'Error');
      }
      return ok;
    } catch (err) {
      console.error('[ASLApp] Classifier load error:', err);
      this.ui.setModelInfo('—', 'Error');
      return false;
    }
  }

  /* ================================================================ */
  /*  Hash-Based Page Routing                                          */
  /* ================================================================ */

  /** Wire up hash-change navigation between page sections. */
  setupNavigation() {
    const navigate = () => {
      const hash = window.location.hash.slice(1) || 'home';

      // Sections — use CSS classes only, no inline display overrides
      document.querySelectorAll('.page').forEach((sec) => {
        if (sec.id === hash) {
          sec.classList.add('active');
        } else {
          sec.classList.remove('active');
        }
      });

      // Nav links
      document.querySelectorAll('.nav-link').forEach((link) => {
        const href = link.getAttribute('href') || '';
        const linkHash = href.startsWith('#') ? href.slice(1) : '';
        link.classList.toggle('active', linkHash === hash);
      });

      // Scroll to top on page change
      window.scrollTo(0, 0);
    };

    window.addEventListener('hashchange', navigate);
    // Initial route
    navigate();
  }

  /* ================================================================ */
  /*  Event Listeners                                                  */
  /* ================================================================ */

  /** Bind buttons, keyboard shortcuts, and learn-page interactions. */
  setupEventListeners() {
    /* ── Mobile hamburger toggle ──────────────────────────────── */
    const navToggle = document.getElementById('navToggle');
    const navLinks  = document.getElementById('navLinks');
    navToggle?.addEventListener('click', () => {
      navToggle.classList.toggle('active');
      navLinks?.classList.toggle('open');
      const expanded = navToggle.getAttribute('aria-expanded') === 'true';
      navToggle.setAttribute('aria-expanded', !expanded);
    });

    // Close mobile menu when a nav link is clicked
    document.querySelectorAll('.nav-link').forEach((link) => {
      link.addEventListener('click', () => {
        navToggle?.classList.remove('active');
        navLinks?.classList.remove('open');
        navToggle?.setAttribute('aria-expanded', 'false');
      });
    });

    /* ── Camera controls ─────────────────────────────────────────── */
    const btnStart = document.getElementById('btnStartCamera');
    const btnStop  = document.getElementById('btnStopCamera');

    btnStart?.addEventListener('click', () => this.startCamera());
    btnStop?.addEventListener('click', () => this.stopCamera());

    /* ── Text actions ────────────────────────────────────────────── */
    const btnClear = document.getElementById('btnClear');
    const btnCopy  = document.getElementById('btnCopy');
    const btnSpeak = document.getElementById('btnSpeak');

    btnClear?.addEventListener('click', () => {
      this.buffer.clear();
      this.ui.updateText('');
      this.ui.flashButton(btnClear);
    });

    btnCopy?.addEventListener('click', async () => {
      const text = this.buffer.getText();
      if (!text) return;
      try {
        await navigator.clipboard.writeText(text);
        console.log('[ASLApp] Text copied to clipboard');
      } catch (err) {
        console.warn('[ASLApp] Clipboard write failed:', err);
      }
      this.ui.flashButton(btnCopy);
    });

    btnSpeak?.addEventListener('click', () => {
      this.speakText(this.buffer.getText());
      this.ui.flashButton(btnSpeak);
    });

    /* ── Keyboard shortcuts ──────────────────────────────────────── */
    document.addEventListener('keydown', (e) => {
      // Ignore when user is typing in an input / textarea
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;

      switch (e.key.toLowerCase()) {
        case 'c':
          if (!e.ctrlKey && !e.metaKey) {
            this.buffer.clear();
            this.ui.updateText('');
          }
          break;
        case ' ':
          e.preventDefault();
          this.buffer.addSpace();
          this.ui.updateText(this.buffer.getText());
          break;
        case 'backspace':
          e.preventDefault();
          this.buffer.backspace();
          this.ui.updateText(this.buffer.getText());
          break;
      }
    });

    /* ── Learn page: letter cards ────────────────────────────────── */
    document.querySelectorAll('.letter-card').forEach((card) => {
      card.addEventListener('click', () => {
        const letter = card.dataset.letter || card.textContent.trim().charAt(0);
        this.showLetterModal(letter.toUpperCase());
      });
    });

    /* ── Modal close ─────────────────────────────────────────────── */
    const modalClose = document.getElementById('modalClose');
    const modal      = document.getElementById('letterModal');

    const closeModal = () => {
      if (modal) {
        modal.classList.remove('active');
        modal.classList.add('hidden');
      }
    };

    modalClose?.addEventListener('click', closeModal);

    // Close on backdrop click
    modal?.addEventListener('click', (e) => {
      if (e.target === modal) closeModal();
    });

    // Close on Escape key
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && modal && !modal.classList.contains('hidden')) {
        closeModal();
      }
    });

    /* ── Practice mode toggle ────────────────────────────────────── */
    const practiceBtn = document.getElementById('btnPracticeMode');
    practiceBtn?.addEventListener('click', () => this.startPractice());
  }

  /* ================================================================ */
  /*  Camera Lifecycle                                                 */
  /* ================================================================ */

  /**
   * Request webcam access, initialise the hand-skeleton renderer,
   * then kick off the real-time detection loop.
   */
  async startCamera() {
    if (this.isRunning) return;

    this.ui.setStatus('loading', 'Starting camera…');

    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
    } catch (err) {
      console.error('[ASLApp] Camera access denied:', err);
      this.ui.setStatus('error', 'Camera permission denied');
      this._showCameraError(err);
      return;
    }

    this.video.srcObject = this.stream;
    this.video.setAttribute('playsinline', '');

    // Wait until the video element has data
    await new Promise((resolve) => {
      this.video.addEventListener('loadeddata', resolve, { once: true });
      this.video.play().catch(() => { /* handled by loadeddata */ });
    });

    // Size the overlay canvas to match the video
    this.canvas.width  = this.video.videoWidth;
    this.canvas.height = this.video.videoHeight;

    // Initialise the hand skeleton renderer
    this.renderer = new HandRenderer(this.canvas);

    this.ui.showWebcam();

    // Toggle button visibility
    this._toggleCameraButtons(true);

    this.isRunning = true;
    this.ui.setStatus('active', 'Detecting…');
    console.log('[ASLApp] Camera started');

    // Start the rAF loop
    this.animationId = requestAnimationFrame(this._boundDetectLoop);
  }

  /** Stop the camera, detection loop, and reset UI. */
  stopCamera() {
    this.isRunning = false;

    if (this.animationId) {
      cancelAnimationFrame(this.animationId);
      this.animationId = null;
    }

    // Release media tracks
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }

    if (this.video) {
      this.video.srcObject = null;
    }

    // Clear the overlay canvas
    if (this.renderer) {
      this.renderer.clear();
    }

    this.ui.hideWebcam();
    this._toggleCameraButtons(false);
    this.ui.setStatus('ready', 'Camera stopped');
    this.ui.updateHoldProgress(0);
    console.log('[ASLApp] Camera stopped');
  }

  /* ================================================================ */
  /*  Detection Loop                                                   */
  /* ================================================================ */

  /**
   * The core requestAnimationFrame loop.  Runs detection, classification,
   * buffering, and UI updates every frame while the camera is active.
   */
  detectLoop() {
    if (!this.isRunning) return;

    const now     = performance.now();
    const results = this.detector.detect(this.video, now);

    if (results && results.landmarks && results.landmarks.length > 0) {
      const landmarks = results.landmarks[0];

      /* ── Render skeleton ───────────────────────────────────────── */
      if (this.renderer) {
        this.renderer.draw(
          landmarks,
          this.canvas.width,
          this.canvas.height,
          1
        );
      }

      /* ── Feature extraction → classification ───────────────────── */
      const features = this.detector.extractNormalizedLandmarks(landmarks);
      const prediction = this.classifier.predict(features);

      if (prediction) {
        const { letter, confidence, top3 } = prediction;

        /* ── Buffer & hold logic ───────────────────────────────── */
        const bufferResult = this.buffer.update(letter, confidence);

        /* ── UI updates ────────────────────────────────────────── */
        this.ui.updateDetectedLetter(letter, confidence);
        this.ui.updateTopPredictions(top3);
        this.ui.updateHoldProgress(bufferResult.holdProgress ?? 0);

        if (bufferResult.justConfirmed) {
          this.ui.showConfirmedAnimation(bufferResult.smoothedLetter ?? letter);
          this.ui.updateText(this.buffer.getText());
        }
      }
    } else {
      /* ── No hand detected ──────────────────────────────────────── */
      if (this.renderer) {
        this.renderer.clear();
      }
      this.buffer.reset();
      this.ui.updateDetectedLetter('—', 0);
      this.ui.updateTopPredictions([]);
      this.ui.updateHoldProgress(0);
    }

    this.animationId = requestAnimationFrame(this._boundDetectLoop);
  }

  /* ================================================================ */
  /*  Speech Synthesis                                                 */
  /* ================================================================ */

  /**
   * Speak text aloud using the Web Speech API.
   *
   * @param {string} text The string to vocalise.
   */
  speakText(text) {
    if (!text || !('speechSynthesis' in window)) {
      console.warn('[ASLApp] Speech synthesis unavailable or empty text');
      return;
    }

    // Cancel any in-progress utterance
    window.speechSynthesis.cancel();

    const utterance  = new SpeechSynthesisUtterance(text);
    utterance.rate   = 0.95;
    utterance.pitch  = 1.0;
    utterance.volume = 1.0;

    // Prefer an English voice if available
    const voices = window.speechSynthesis.getVoices();
    const english = voices.find(
      (v) => v.lang.startsWith('en') && v.localService
    );
    if (english) utterance.voice = english;

    window.speechSynthesis.speak(utterance);
    console.log('[ASLApp] Speaking:', text);
  }

  /* ================================================================ */
  /*  Learn Page — Letter Modal                                        */
  /* ================================================================ */

  /**
   * Open the letter-detail modal with a description of how to form the
   * ASL fingerspelling sign.
   *
   * @param {string} letter  Single uppercase letter A–Z.
   */
  showLetterModal(letter) {
    const modal       = document.getElementById('letterModal');
    const modalLetter = document.getElementById('modalLetterDisplay');
    const modalTitle  = document.getElementById('modalLetterTitle');
    const modalDesc   = document.getElementById('modalLetterDesc');

    if (!modal) return;

    if (modalLetter) {
      modalLetter.textContent = letter;
    }

    if (modalTitle) {
      modalTitle.textContent = `Letter ${letter}`;
    }

    if (modalDesc) {
      modalDesc.textContent =
        ASL_DESCRIPTIONS[letter] ||
        `Form the ASL sign for the letter "${letter}".`;
    }

    modal.classList.remove('hidden');
    modal.classList.add('active');
  }

  /* ================================================================ */
  /*  Practice Mode                                                    */
  /* ================================================================ */

  /**
   * Begin a practice round: pick a random letter, start the camera if
   * needed, and show the target letter in the practice area.
   */
  async startPractice() {
    const practiceArea   = document.getElementById('practiceArea');
    const practiceTarget = document.getElementById('practiceTarget');

    const letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';
    const target  = letters[Math.floor(Math.random() * letters.length)];

    if (practiceTarget) practiceTarget.textContent = target;
    if (practiceArea)   practiceArea.style.display = '';

    // Navigate to detect page and start camera
    window.location.hash = '#detect';

    if (!this.isRunning) {
      await this.startCamera();
    }

    console.log(`[ASLApp] Practice mode — target letter: ${target}`);
  }

  /* ================================================================ */
  /*  Private Helpers                                                   */
  /* ================================================================ */

  /**
   * Toggle visibility of start / stop camera buttons.
   *
   * @private
   * @param {boolean} running `true` when the camera is active.
   */
  _toggleCameraButtons(running) {
    const btnStart = document.getElementById('btnStartCamera');
    const btnStop  = document.getElementById('btnStopCamera');

    if (btnStart) btnStart.style.display = running ? 'none'         : '';
    if (btnStop)  btnStop.style.display  = running ? ''             : 'none';
  }

  /**
   * Display a user-friendly error overlay when camera access is denied.
   *
   * @private
   * @param {Error} err
   */
  _showCameraError(err) {
    const placeholder = this.ui.elements.webcamPlaceholder;
    if (!placeholder) return;

    let message;
    switch (err.name) {
      case 'NotAllowedError':
        message = 'Camera permission was denied. Please allow camera access in your browser settings and reload.';
        break;
      case 'NotFoundError':
        message = 'No camera found. Please connect a webcam and try again.';
        break;
      case 'NotReadableError':
        message = 'Camera is in use by another application. Please close it and try again.';
        break;
      default:
        message = `Camera error: ${err.message}`;
    }

    // Inject a temporary error message into the placeholder
    const errorDiv = document.createElement('div');
    Object.assign(errorDiv.style, {
      padding:      '1.5rem',
      color:        '#E17055',
      textAlign:    'center',
      fontSize:     '0.9rem',
      lineHeight:   '1.5',
      maxWidth:     '320px',
      margin:       '0 auto',
    });
    errorDiv.innerHTML = `
      <div style="font-size:2rem;margin-bottom:0.5rem">⚠️</div>
      <strong>Camera Unavailable</strong>
      <p style="margin-top:0.5rem;color:#8B949E">${message}</p>
    `;

    // Remove any existing error message
    placeholder.querySelector('.camera-error')?.remove();
    errorDiv.className = 'camera-error';
    placeholder.appendChild(errorDiv);
  }
  /* ================================================================ */
  /*  Model Selector                                                   */
  /* ================================================================ */

  setupModelSelector() {
    const btnOpen  = document.getElementById('btnSelectModel');
    const overlay  = document.getElementById('modelModal');
    const btnClose = document.getElementById('modelModalClose');
    const cardsEl  = document.getElementById('modelCards');

    if (!btnOpen || !overlay || !cardsEl) {
      console.warn('[GESTURA] Model selector elements missing from DOM');
      return;
    }

    // Build model cards immediately
    this._buildModelCards(cardsEl);

    /** Open the model modal */
    const openModal = () => {
      overlay.classList.remove('hidden');
      // Small delay so display:none is removed before opacity transition
      requestAnimationFrame(() => overlay.classList.add('active'));
    };

    /** Close the model modal */
    const closeModal = () => {
      overlay.classList.remove('active');
      // Wait for fade-out transition, then hide fully
      overlay.addEventListener('transitionend', () => {
        overlay.classList.add('hidden');
      }, { once: true });
    };

    btnOpen.addEventListener('click', openModal);
    btnClose?.addEventListener('click', closeModal);

    // Close on backdrop click
    overlay.addEventListener('click', (e) => {
      if (e.target === overlay) closeModal();
    });

    // Escape key closes whichever modal is open
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && overlay.classList.contains('active')) closeModal();
    });

    // Sync sidebar button with default model
    this._updateModelSelectorUI(this.activeModelId);
  }

  /** Build model card DOM inside the modal grid. */
  _buildModelCards(container) {
    container.innerHTML = '';

    MODEL_REGISTRY.forEach((model) => {
      const isActive  = model.id === this.activeModelId;
      const isSoon    = !model.available;

      const card = document.createElement('div');
      card.className = `model-card${isActive ? ' model-card--active' : ''}${isSoon ? ' model-card--disabled' : ''}`;
      card.dataset.modelId = model.id;
      card.setAttribute('role', 'button');
      card.setAttribute('tabindex', isSoon ? '-1' : '0');
      card.setAttribute('aria-pressed', isActive ? 'true' : 'false');
      card.setAttribute('aria-label', `Select ${model.name}${isSoon ? ' (coming soon)' : ''}`);

      const badgeClass = isSoon     ? 'model-card-badge--soon'
                       : isActive   ? 'model-card-badge--active' : '';
      const speedClass = `meta-pill--speed-${model.speed}`;
      const accClass   = `meta-pill--acc-${model.accuracy}`;

      card.innerHTML = `
        <div class="model-card-check">✓</div>
        <div class="model-card-header">
          <span class="model-card-icon">${model.icon}</span>
          <span class="model-card-badge ${badgeClass}">${model.badge}</span>
        </div>
        <p class="model-card-name">${model.name}</p>
        <p class="model-card-desc">${model.description}</p>
        <div class="model-card-meta">
          <span class="meta-pill ${speedClass}">${model.speed}</span>
          <span class="meta-pill ${accClass}">${model.accuracy} acc</span>
          <span class="meta-pill meta-pill--size">${model.size}</span>
        </div>
      `;

      if (!isSoon) {
        card.addEventListener('click', () => this._switchModel(model.id));
        card.addEventListener('keydown', (e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            this._switchModel(model.id);
          }
        });
      }

      container.appendChild(card);
    });
  }

  /**
   * Switch the active model.
   * @param {string} modelId
   */
  async _switchModel(modelId) {
    /** Helper to close the model modal cleanly */
    const closeModelModal = () => {
      const overlay = document.getElementById('modelModal');
      if (!overlay) return;
      overlay.classList.remove('active');
      overlay.addEventListener('transitionend', () => {
        overlay.classList.add('hidden');
      }, { once: true });
    };

    if (modelId === this.activeModelId) {
      closeModelModal();
      return;
    }

    const model = getModelById(modelId);
    if (!model?.available) return;

    console.log(`[GESTURA] Switching model → ${modelId}`);
    this.activeModelId = modelId;
    this._updateModelSelectorUI(modelId);

    // Rebuild cards to reflect new active state
    const cardsEl = document.getElementById('modelCards');
    if (cardsEl) this._buildModelCards(cardsEl);

    // Close the modal
    closeModelModal();

    // ── Load the right model ──────────────────────────────────────────
    if (modelId === 'mediapipe-gesture') {
      if (!this._gestureRecognizer) {
        this.ui?.setStatus('loading', 'Loading MediaPipe Gesture model…');
        try {
          const { GestureRecognizerModel } = await import('./gesture-recognizer.js');
          this._gestureRecognizer = new GestureRecognizerModel();
          const ok = await this._gestureRecognizer.initialize();
          if (!ok) throw new Error('initialize() returned false');
        } catch (err) {
          console.error('[GESTURA] Gesture model load failed:', err);
          this._gestureRecognizer = null;
          this.activeModelId = 'landmark-mlp';
          this._updateModelSelectorUI('landmark-mlp');
          const cardsEl = document.getElementById('modelCards');
          if (cardsEl) this._buildModelCards(cardsEl);
          this.ui?.setStatus('error', 'Gesture model unavailable — using Landmark MLP');
          this._showToast('⚠️ Gesture model unavailable');
          return;
        }
      }
      this.ui?.setStatus('ready', 'MediaPipe Gesture active');

    } else if (modelId === 'yolo11') {
      if (!this._yoloClassifier) {
        this.ui?.setStatus('loading', 'Loading YOLO11 ONNX model (6 MB)…');
        this._showToast('⏳ Loading YOLO11… (~6 MB)');
        try {
          const { YOLOClassifier } = await import('./yolo-classifier.js');
          this._yoloClassifier = new YOLOClassifier();
          const ok = await this._yoloClassifier.initialize();
          if (!ok) throw new Error('initialize() returned false');
        } catch (err) {
          console.error('[GESTURA] YOLO model load failed:', err);
          this._yoloClassifier = null;
          this._revertToMLP('YOLO model unavailable');
          return;
        }
      }
      this._yoloPrediction = null;
      this._yoloFrameCount = 0;
      this.ui?.setStatus('ready', '🎯 YOLO11 active');

    } else {
      this.ui?.setStatus('ready', 'Landmark MLP active');
    }

    this._showToast(`✓ ${model.name} ${model.icon}`);
  }

  /** Fall back to Landmark MLP after a model load failure. */
  _revertToMLP(reason) {
    this.activeModelId = 'landmark-mlp';
    this._updateModelSelectorUI('landmark-mlp');
    const cardsEl = document.getElementById('modelCards');
    if (cardsEl) this._buildModelCards(cardsEl);
    this.ui?.setStatus('error', `${reason} — reverting to MLP`);
    this._showToast(`⚠️ ${reason}`);
  }

  /** Update the sidebar trigger button to show the current model. */
  _updateModelSelectorUI(modelId) {
    const model = getModelById(modelId);
    const iconEl = document.getElementById('currentModelIcon');
    const nameEl = document.getElementById('currentModelName');
    const subEl  = document.getElementById('currentModelSub');

    if (iconEl) iconEl.textContent = model.icon;
    if (nameEl) nameEl.textContent = model.name;
    if (subEl)  subEl.textContent  = `${model.speed.charAt(0).toUpperCase() + model.speed.slice(1)} \u00b7 ${model.size}`;
  }

  /** Show a brief floating toast notification. */
  _showToast(message) {
    const existing = document.querySelector('.gestura-toast');
    existing?.remove();

    const toast = document.createElement('div');
    toast.className = 'gestura-toast';
    toast.textContent = message;
    Object.assign(toast.style, {
      position:        'fixed',
      bottom:          '2rem',
      left:            '50%',
      transform:       'translateX(-50%) translateY(20px)',
      background:      'rgba(22,27,38,0.95)',
      backdropFilter:  'blur(12px)',
      border:          '1px solid rgba(108,92,231,0.4)',
      color:           '#fff',
      padding:         '0.6rem 1.4rem',
      borderRadius:    '24px',
      fontSize:        '0.85rem',
      fontWeight:      '600',
      zIndex:          '9999',
      opacity:         '0',
      transition:      'all 0.3s ease',
      pointerEvents:   'none',
      boxShadow:       '0 8px 32px rgba(0,0,0,0.4)',
    });
    document.body.appendChild(toast);

    requestAnimationFrame(() => {
      toast.style.opacity   = '1';
      toast.style.transform = 'translateX(-50%) translateY(0)';
    });
    setTimeout(() => {
      toast.style.opacity   = '0';
      toast.style.transform = 'translateX(-50%) translateY(10px)';
      setTimeout(() => toast.remove(), 350);
    }, 2500);
  }
}

/* ═══════════════════════════════════════════════════════════════════ */
/*  Bootstrap                                                         */
/* ═══════════════════════════════════════════════════════════════════ */

const app = new GesturaApp();
document.addEventListener('DOMContentLoaded', () => app.init());
