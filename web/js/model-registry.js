/**
 * @fileoverview Model Registry for GESTURA
 *
 * Defines all available recognition models with their metadata,
 * capabilities, and loader functions. Only Landmark MLP and
 * MediaPipe Gesture Recognizer are fully implemented; others
 * are listed as "coming soon" placeholders.
 *
 * @module model-registry
 * @version 1.0.0
 */

/* ─────────────────────────────────────────────────────────────────
 *  Model definitions
 * ───────────────────────────────────────────────────────────────── */

/**
 * @typedef {Object} ModelDef
 * @property {string}   id            Unique model identifier
 * @property {string}   name          Display name
 * @property {string}   badge         Short badge label
 * @property {string}   icon          Emoji icon
 * @property {string}   description   Short description shown in the card
 * @property {string}   details       Longer description for the modal
 * @property {'fast'|'medium'|'slow'} speed   Inference speed rating
 * @property {'low'|'medium'|'high'}  accuracy Accuracy rating
 * @property {string}   size          Model file size string
 * @property {boolean}  available     Whether the model is ready to use
 * @property {string}   [comingSoon]  Label for unavailable models
 * @property {string[]} classes       Class labels this model outputs
 */

/** @type {ModelDef[]} */
export const MODEL_REGISTRY = [
  {
    id:          'landmark-mlp',
    name:        'Landmark MLP',
    badge:       'DEFAULT',
    icon:        '⚡',
    description: '4-layer MLP on MediaPipe hand landmarks. Ultra-fast, no GPU needed.',
    details:     'Extracts 63 wrist-relative features (21 landmarks × XYZ) and classifies them through a 4-layer MLP: 63 → 256 → 128 → 64 → 24. Batch-normalised for stability. Runs at ~60fps on any device.',
    speed:       'fast',
    accuracy:    'high',
    size:        '1.3 MB',
    available:   true,
    classes:     ['A','B','C','D','E','F','G','H','I','K','L','M',
                  'N','O','P','Q','R','S','T','U','V','W','X','Y'],
  },
  {
    id:          'mediapipe-gesture',
    name:        'MediaPipe Gesture',
    badge:       'BUILT-IN',
    icon:        '🖐️',
    description: "Google's built-in gesture recognizer — detects common hand gestures.",
    details:     'Uses the MediaPipe GestureRecognizer task to detect 7 standard hand gestures: Closed Fist, Open Palm, Pointing Up, Thumbs Up, Thumbs Down, Victory, ILoveYou. Great for command-based interaction.',
    speed:       'fast',
    accuracy:    'medium',
    size:        '3.8 MB',
    available:   true,
    classes:     ['Closed_Fist','Open_Palm','Pointing_Up',
                  'Thumb_Up','Thumb_Down','Victory','ILoveYou'],
  },
  {
    id:          'yolo11',
    name:        'YOLO11 Classifier',
    badge:       'NEW',
    icon:        '🎯',
    description: 'Your trained YOLO11n model running via ONNX Runtime Web. Crops hand → classifies the image directly.',
    details:     'YOLO11n-cls fine-tuned on ASL (29 classes). Uses MediaPipe to locate the hand, crops the region, and runs ONNX inference at 224×224. Same model powering live_detect_yolo.py — now in the browser.',
    speed:       'medium',
    accuracy:    'high',
    size:        '3.5 MB',
    available:   true,
    classes:     ['A','B','C','D','E','F','G','H','I','J','K','L','M',
                  'N','O','P','Q','R','S','T','U','V','W','X','Y','Z',
                  'del','nothing','space'],
  },
  {
    id:          'vision-transformer',
    name:        'Vision Transformer',
    badge:       'COMING SOON',
    icon:        '🧠',
    description: 'MobileViT-based whole-frame classifier. No hand tracking needed — just point your camera.',
    details:     'A lightweight MobileViT-S model quantized to INT8 and exported to ONNX. Processes the raw video frame directly without needing a hand landmarking step. Highest accuracy but requires WebGPU for smooth performance.',
    speed:       'slow',
    accuracy:    'high',
    size:        '18 MB',
    available:   false,
    comingSoon:  'Q4 2026',
    classes:     [],
  },
  {
    id:          'cnn-lightweight',
    name:        'Lightweight CNN',
    badge:       'COMING SOON',
    icon:        '🔬',
    description: 'MobileNetV3-Small fine-tuned on hand-crops. Optimized for low-power mobile devices.',
    details:     'Takes a cropped hand image from MediaPipe and classifies it with MobileNetV3-Small (TensorFlow.js). Runs fully in WebGL for hardware acceleration. Supports 26 ASL letters including J and Z.',
    speed:       'medium',
    accuracy:    'medium',
    size:        '4.1 MB',
    available:   false,
    comingSoon:  'Q1 2027',
    classes:     [],
  },
];

/** Quick lookup by ID */
export function getModelById(id) {
  return MODEL_REGISTRY.find((m) => m.id === id) ?? MODEL_REGISTRY[0];
}
