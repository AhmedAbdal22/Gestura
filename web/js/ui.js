/**
 * @fileoverview UI Management Module for ASL_DWY
 *
 * Centralises every DOM mutation on the detection page: detected-letter
 * display, confidence bar, radial hold-progress ring, top-3 prediction
 * badges, text output area, status indicators, and webcam visibility.
 *
 * All colour values reference the Aurora dark-theme design tokens.
 *
 * @module ui
 * @version 1.0.0
 */

/* ── Aurora palette constants ─────────────────────────────────────── */
const COLORS = {
  success:  '#00B894',   // Mint Green
  warning:  '#FDCB6E',   // Amber Gold
  error:    '#E17055',   // Coral Red
  primary:  '#6C5CE7',   // Soft Purple
  secondary:'#00CEC9',   // Teal Cyan
  accent:   '#FD79A8',   // Warm Pink
  muted:    '#8B949E',   // Dim Gray
  text:     '#E6EDF3',   // Soft White
  surface:  '#21262D',   // Surface
};

/**
 * Manages all DOM updates and micro-animations for the detection page.
 *
 * Instantiate **once** after `DOMContentLoaded` — the constructor eagerly
 * caches every element it will later touch so look-ups never happen on
 * the hot detection path.
 *
 * @example
 * ```js
 * const ui = new UI();
 * ui.setStatus('active', 'Detecting…');
 * ui.updateDetectedLetter('A', 0.94);
 * ```
 */
export class UI {
  constructor() {
    /** @type {Record<string, HTMLElement|null>} */
    this.elements = {
      detectedLetter:   document.getElementById('detectedLetter'),
      confidenceValue:  document.getElementById('confidenceValue'),
      confidenceFill:   document.getElementById('confidenceFill'),
      holdContainer:    document.getElementById('holdContainer'),
      holdFill:         document.getElementById('holdFill'),
      topPredictions:   document.getElementById('topPredictions'),
      outputText:       document.getElementById('outputText'),
      statusDot:        document.getElementById('statusDot'),
      statusText:       document.getElementById('statusText'),
      modelStatus:      document.getElementById('modelStatus'),
      modelClasses:     document.getElementById('modelClasses'),
      webcamPlaceholder:document.getElementById('webcamPlaceholder'),
    };

    /** Track the previously displayed letter to avoid redundant DOM work */
    this._prevLetter = '';
  }

  /* ================================================================ */
  /*  Detected Letter & Confidence                                     */
  /* ================================================================ */

  /**
   * Update the large detected-letter hero and the confidence bar beneath it.
   *
   * @param {string}  letter      Single uppercase letter (or '?' / '—')
   * @param {number}  confidence  Value in `[0, 1]`
   */
  updateDetectedLetter(letter, confidence) {
    const { detectedLetter, confidenceValue, confidenceFill } = this.elements;

    /* ── colour by confidence tier ───────────────────────────────── */
    let color;
    if (confidence > 0.8)      color = COLORS.success;
    else if (confidence > 0.6) color = COLORS.warning;
    else                       color = COLORS.error;

    /* ── letter display ──────────────────────────────────────────── */
    if (detectedLetter) {
      if (letter !== this._prevLetter) {
        // Trigger the pop-in animation by cycling the class
        detectedLetter.classList.remove('letterPop');
        // Force a reflow so the browser re-starts the animation
        void detectedLetter.offsetWidth;
        detectedLetter.classList.add('letterPop');
        this._prevLetter = letter;
      }
      detectedLetter.textContent = letter;
      detectedLetter.style.color = color;
    }

    /* ── confidence bar ──────────────────────────────────────────── */
    const pct = Math.round(confidence * 100);
    if (confidenceFill) {
      confidenceFill.style.width = `${pct}%`;
      confidenceFill.style.background = color;
    }
    if (confidenceValue) {
      confidenceValue.textContent = `${pct}%`;
      confidenceValue.style.color = color;
    }
  }

  /* ================================================================ */
  /*  Hold / Confirmation Progress Ring                                */
  /* ================================================================ */

  /**
   * Drive the radial SVG progress ring shown while the user holds a sign
   * steady before it is committed to the text buffer.
   *
   * @param {number} progress Value in `[0, 1]`. Pass `0` (or negative) to
   *   hide the ring entirely.
   */
  updateHoldProgress(progress) {
    const { holdContainer, holdFill } = this.elements;
    if (!holdContainer || !holdFill) return;

    if (progress <= 0) {
      holdContainer.style.opacity = '0';
      holdContainer.style.pointerEvents = 'none';
      return;
    }

    holdContainer.style.opacity = '1';
    holdContainer.style.pointerEvents = 'auto';

    // SVG <circle> with r≈15.9155 → circumference ≈ 100
    const dashOn  = Math.min(progress, 1) * 100;
    holdFill.style.strokeDasharray = `${dashOn}, 100`;

    // Interpolate colour: warning → success
    holdFill.style.stroke = this._lerpColor(
      COLORS.warning, COLORS.success, Math.min(progress, 1)
    );
  }

  /* ================================================================ */
  /*  Top-3 Predictions                                                */
  /* ================================================================ */

  /**
   * Render the top-3 prediction badges below the detected letter.
   *
   * @param {Array<{letter: string, confidence: number}>} top3
   */
  updateTopPredictions(top3) {
    const container = this.elements.topPredictions;
    if (!container) return;

    container.innerHTML = '';

    if (!top3 || top3.length === 0) {
      container.innerHTML =
        `<span style="color:${COLORS.muted};font-size:0.85rem">No predictions</span>`;
      return;
    }

    top3.forEach((pred, idx) => {
      const badge = document.createElement('div');
      badge.className = 'prediction-badge';

      const isFirst = idx === 0;
      const bg    = isFirst ? COLORS.primary : COLORS.surface;
      const border = isFirst ? COLORS.primary : `${COLORS.muted}44`;
      const fg    = isFirst ? '#fff' : COLORS.muted;

      Object.assign(badge.style, {
        display:       'inline-flex',
        alignItems:    'center',
        gap:           '6px',
        padding:       '4px 12px',
        borderRadius:  '20px',
        background:    isFirst ? `${bg}22` : bg,
        border:        `1px solid ${border}`,
        color:         fg,
        fontSize:      '0.85rem',
        fontWeight:    isFirst ? '600' : '400',
        transition:    'all 0.2s ease',
      });

      const letterSpan = document.createElement('span');
      letterSpan.textContent = pred.letter;
      letterSpan.style.fontFamily = "'JetBrains Mono', monospace";
      letterSpan.style.fontWeight = '700';
      letterSpan.style.color = isFirst ? COLORS.primary : COLORS.text;

      const confSpan = document.createElement('span');
      confSpan.textContent = `${Math.round(pred.confidence * 100)}%`;
      confSpan.style.opacity = '0.8';

      badge.appendChild(letterSpan);
      badge.appendChild(confSpan);
      container.appendChild(badge);
    });
  }

  /* ================================================================ */
  /*  Text Output                                                      */
  /* ================================================================ */

  /**
   * Set the accumulated text in the output area with a blinking cursor.
   *
   * @param {string} text Current sentence / word buffer content.
   */
  updateText(text) {
    const el = this.elements.outputText;
    if (!el) return;

    // Build inner HTML: text + blinking cursor span
    const escaped = this._escapeHtml(text);
    el.innerHTML = escaped
      ? `${escaped}<span class="cursor" style="display:inline-block;width:2px;height:1.1em;background:${COLORS.primary};margin-left:2px;vertical-align:text-bottom;animation:blink 1s step-end infinite"></span>`
      : `<span style="color:${COLORS.muted};font-style:italic">Detected letters will appear here…</span>`;
  }

  /* ================================================================ */
  /*  Confirmed-Letter Animation                                       */
  /* ================================================================ */

  /**
   * Play a brief confirmation ripple + floating-letter animation when a
   * sign is committed to the text buffer.
   *
   * @param {string} letter The letter that was just confirmed.
   */
  showConfirmedAnimation(letter) {
    const target = this.elements.detectedLetter;
    if (!target) return;

    /* ── ripple ring ─────────────────────────────────────────────── */
    const ripple = document.createElement('div');
    Object.assign(ripple.style, {
      position:      'absolute',
      top:           '50%',
      left:          '50%',
      width:         '0',
      height:        '0',
      borderRadius:  '50%',
      border:        `2px solid ${COLORS.success}`,
      transform:     'translate(-50%, -50%)',
      opacity:       '1',
      pointerEvents: 'none',
      zIndex:        '50',
    });

    const parent = target.parentElement || target;
    if (getComputedStyle(parent).position === 'static') {
      parent.style.position = 'relative';
    }
    parent.appendChild(ripple);

    // Animate outward
    ripple.animate([
      { width: '0px',   height: '0px',   opacity: 1 },
      { width: '120px', height: '120px', opacity: 0 },
    ], { duration: 500, easing: 'ease-out' }).onfinish = () => ripple.remove();

    /* ── floating letter toward text area ────────────────────────── */
    const floater = document.createElement('span');
    floater.textContent = letter;
    Object.assign(floater.style, {
      position:     'fixed',
      fontFamily:   "'JetBrains Mono', monospace",
      fontSize:     '1.6rem',
      fontWeight:   '700',
      color:        COLORS.success,
      pointerEvents:'none',
      zIndex:       '9999',
      textShadow:   `0 0 12px ${COLORS.success}88`,
    });

    document.body.appendChild(floater);

    // Positions: start at the detected-letter element, end at outputText
    const startRect = target.getBoundingClientRect();
    const endEl     = this.elements.outputText;
    const endRect   = endEl
      ? endEl.getBoundingClientRect()
      : { left: startRect.left, top: startRect.top + 120 };

    floater.animate([
      {
        top:       `${startRect.top}px`,
        left:      `${startRect.left + startRect.width / 2}px`,
        opacity:   1,
        transform: 'scale(1) translate(-50%, -50%)',
      },
      {
        top:       `${endRect.top + 10}px`,
        left:      `${endRect.right - 16}px`,
        opacity:   0,
        transform: 'scale(0.4) translate(-50%, -50%)',
      },
    ], { duration: 480, easing: 'cubic-bezier(.4,0,.2,1)' })
      .onfinish = () => floater.remove();

    /* ── flash the letter card ───────────────────────────────────── */
    target.style.textShadow = `0 0 24px ${COLORS.success}`;
    setTimeout(() => { target.style.textShadow = ''; }, 350);
  }

  /* ================================================================ */
  /*  Status Indicators                                                */
  /* ================================================================ */

  /**
   * Update the connection / pipeline status indicator.
   *
   * @param {'ready'|'loading'|'active'|'error'} status
   * @param {string} text  Human-readable status label.
   */
  setStatus(status, text) {
    const { statusDot, statusText } = this.elements;

    const colorMap = {
      ready:   COLORS.muted,
      loading: COLORS.warning,
      active:  COLORS.success,
      error:   COLORS.error,
    };
    const color = colorMap[status] || COLORS.muted;

    if (statusDot) {
      statusDot.style.background = color;
      statusDot.style.boxShadow  = `0 0 8px ${color}88`;

      // Pulsing animation for loading & active states
      if (status === 'loading' || status === 'active') {
        statusDot.style.animation = 'pulse 1.4s ease-in-out infinite';
      } else {
        statusDot.style.animation = 'none';
      }
    }

    if (statusText) {
      statusText.textContent = text;
      statusText.style.color = color;
    }
  }

  /**
   * Display model metadata (number of classes, load status).
   *
   * @param {number|string} classes  Class count (e.g. 26).
   * @param {string}        status   e.g. 'Loaded', 'Error', 'Loading…'
   */
  setModelInfo(classes, status) {
    if (this.elements.modelClasses) {
      this.elements.modelClasses.textContent = classes;
    }
    if (this.elements.modelStatus) {
      this.elements.modelStatus.textContent = status;

      const isOk = /loaded|ready/i.test(status);
      this.elements.modelStatus.style.color = isOk
        ? COLORS.success
        : COLORS.warning;
    }
  }

  /* ================================================================ */
  /*  Webcam Visibility                                                */
  /* ================================================================ */

  /** Reveal the live video feed and hide the placeholder graphic. */
  showWebcam() {
    const ph = this.elements.webcamPlaceholder;
    if (ph) {
      ph.style.opacity = '0';
      ph.style.pointerEvents = 'none';
      setTimeout(() => { ph.style.display = 'none'; }, 300);
    }
  }

  /** Show the placeholder and conceal the video feed. */
  hideWebcam() {
    const ph = this.elements.webcamPlaceholder;
    if (ph) {
      ph.style.display = '';
      // Force reflow for transition
      void ph.offsetWidth;
      ph.style.opacity = '1';
      ph.style.pointerEvents = 'auto';
    }
  }

  /* ================================================================ */
  /*  Button Flash                                                     */
  /* ================================================================ */

  /**
   * Briefly flash a button to confirm an action (copy / speak / clear).
   *
   * @param {HTMLElement} buttonElement
   */
  flashButton(buttonElement) {
    if (!buttonElement) return;
    buttonElement.classList.add('flash');
    setTimeout(() => buttonElement.classList.remove('flash'), 300);
  }

  /* ================================================================ */
  /*  Private Helpers                                                   */
  /* ================================================================ */

  /**
   * Linearly interpolate between two hex colours.
   *
   * @private
   * @param {string} a  Start hex colour (e.g. `#FDCB6E`)
   * @param {string} b  End hex colour
   * @param {number} t  Interpolant `[0, 1]`
   * @returns {string}  Interpolated hex colour
   */
  _lerpColor(a, b, t) {
    const parse = (hex) => [
      parseInt(hex.slice(1, 3), 16),
      parseInt(hex.slice(3, 5), 16),
      parseInt(hex.slice(5, 7), 16),
    ];
    const ca = parse(a);
    const cb = parse(b);
    const mix = ca.map((v, i) => Math.round(v + (cb[i] - v) * t));
    return `#${mix.map((v) => v.toString(16).padStart(2, '0')).join('')}`;
  }

  /**
   * Escape HTML entities to prevent XSS when inserting user-assembled text.
   *
   * @private
   * @param {string} str
   * @returns {string}
   */
  _escapeHtml(str) {
    const map = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;' };
    return str.replace(/[&<>"']/g, (c) => map[c]);
  }
}
