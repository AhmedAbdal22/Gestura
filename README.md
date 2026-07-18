# ASL Detection System (ASL_DWY)

> **Real-time American Sign Language (ASL) fingerspelling recognition** using webcam, MediaPipe hand tracking, and deep learning classifiers.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Solution Overview](#solution-overview)
- [System Architecture](#system-architecture)
- [Approaches Tried & Model Comparison](#approaches-tried--model-comparison)
- [Challenges Faced & How They Were Solved](#challenges-faced--how-they-were-solved)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
- [Results](#results)
- [Future Work](#future-work)

---

## Problem Statement

ASL (American Sign Language) is the primary language for many deaf and hard-of-hearing individuals. Communication between ASL users and non-signers is a daily challenge. The goal of this project is to build a **real-time system** that can:

1. **Detect a hand** from a live webcam feed
2. **Recognize ASL letters** (A–Z fingerspelling)
3. **Form words/sentences** with a text buffer and hold-to-confirm mechanism

---

## Solution Overview

After extensive experimentation with multiple approaches (see below), the final solution uses a **two-stage pipeline**:

1. **MediaPipe Hand Landmarker** — Detects the hand and extracts 21 3D landmark coordinates
2. **MLP Classifier** — Classifies the 63 normalized landmark features (21 landmarks × 3 coordinates) into ASL letters

This approach was chosen because landmarks are **camera-independent, lighting-independent, and background-independent** — solving the critical "domain gap" problem that plagued our image-based models.

---

## System Architecture

```
┌─────────────┐     ┌─────────────────────┐     ┌─────────────────┐     ┌──────────────┐
│   Webcam     │────▶│  MediaPipe Hands     │────▶│  Normalize      │────▶│  MLP          │
│   (640×480)  │     │  (21 landmarks)      │     │  (63 features)  │     │  Classifier   │
└─────────────┘     └─────────────────────┘     └─────────────────┘     └──────┬───────┘
                                                                                │
                                                                                ▼
                    ┌─────────────────────┐     ┌─────────────────┐     ┌──────────────┐
                    │   Text Output        │◀────│  Hold-to-Confirm │◀────│  Prediction   │
                    │   "HELLO"            │     │  (1 sec hold)    │     │  Smoothing    │
                    └─────────────────────┘     └─────────────────┘     └──────────────┘
```

**Pipeline Details:**

| Stage | Component | Details |
|-------|-----------|---------|
| 1. Capture | OpenCV | 640×480 webcam, horizontally flipped |
| 2. Detection | MediaPipe Tasks API (v0.10.32+) | 21 hand landmarks, real-time |
| 3. Normalization | Custom | Landmarks normalized relative to wrist (translation invariance) |
| 4. Classification | PyTorch MLP (256→128→64→24) | 63 input features → 24 letter classes |
| 5. Smoothing | Majority voting | 7-frame sliding window for stability |
| 6. Confirmation | Hold-to-confirm | Hold letter 1 second to add to text |

---

## Approaches Tried & Model Comparison

### Approach 1: MediaPipe Landmark Extraction from Image Dataset (Hand-Gestures)

| Aspect | Details |
|--------|---------|
| **Dataset** | Hand-Gestures (27,455 train / 7,172 test images, 24 classes) |
| **Image Size** | 28×28 pixels (MNIST-like) |
| **Method** | Extract MediaPipe landmarks from images, then train MLP |
| **Result** | ❌ **FAILED** — MediaPipe detected hands in only **0.3%** of images (77/27,455) |
| **Root Cause** | Images too small (28×28) for MediaPipe's hand detection model |

### Approach 2: CNN Image Classifier on Hand-Gestures Dataset

| Aspect | Details |
|--------|---------|
| **Dataset** | Hand-Gestures (28×28 pixel images, 24 classes) |
| **Architecture** | CNN: Conv blocks (32→64→128) → FC layers (256→128→24) |
| **Training** | 50 epochs, weighted sampling, data augmentation |
| **Validation Accuracy** | ✅ **100%** at epoch 20 |
| **Live Performance** | ❌ **POOR** — Domain gap between MNIST-style images and webcam footage |
| **Model Size** | ~2.5M parameters |

### Approach 3: CNN Image Classifier on Kaggle ASL Alphabet Dataset

| Aspect | Details |
|--------|---------|
| **Dataset** | Kaggle ASL Alphabet (87,000 train images, 29 classes, 200×200px) |
| **Architecture** | FastCNN: Conv blocks (64→128→256→512) → AdaptivePool → FC (256→29) |
| **Training** | 11 epochs, OneCycleLR, weighted sampling, augmentation |
| **Validation Accuracy** | ✅ **100%** at epoch 10 |
| **Live Performance** | ❌ **POOR** — Studio dataset photos don't match webcam conditions |
| **Model Size** | ~2.5M parameters, ~9.9MB |

### Approach 4: Landmark MLP on Personal Webcam Data ⭐ (Current)

| Aspect | Details |
|--------|---------|
| **Dataset** | Self-collected from webcam (1,200 samples, 50 per letter, 24 classes) |
| **Architecture** | MLP: 63→256→128→64→24 with BatchNorm + Dropout |
| **Training** | 100 epochs, 5.2 seconds total |
| **Validation Accuracy** | ✅ **100%** |
| **Live Performance** | ✅ **GOOD** — Trained on same camera, same person |
| **Model Size** | ~251KB (tiny!) |
| **Key Advantage** | Landmarks are camera/lighting/background independent |

### Model Comparison Summary

| Model | Dataset | Val Acc | Live Acc | Size | Training Time | Status |
|-------|---------|---------|----------|------|---------------|--------|
| CNN (28×28) | Hand-Gestures | 100% | ❌ Poor | 9.9MB | 16 min | Deprecated |
| FastCNN (64×64) | Kaggle ASL | 100% | ❌ Poor | 9.9MB | ~2 hrs | Deprecated |
| **Landmark MLP** | **Webcam** | **100%** | **✅ Good** | **251KB** | **5 sec** | **Active** |

> **Key Insight:** High validation accuracy ≠ good real-world performance. The **domain gap** between training data (studio/processed images) and live webcam data was the critical challenge. Using landmarks instead of raw pixels solved this.

---

## Challenges Faced & How They Were Solved

### Challenge 1: MediaPipe API Compatibility
- **Problem:** MediaPipe v0.10.32+ removed the legacy `mp.solutions.hands` API
- **Error:** `AttributeError: module 'mediapipe' has no attribute 'solutions'`
- **Solution:** Migrated to the new **MediaPipe Tasks API** (`mp.tasks.vision.HandLandmarker`)

### Challenge 2: Tiny Dataset Images (28×28)
- **Problem:** Hand-Gestures dataset images were only 28×28 pixels
- **Impact:** MediaPipe couldn't detect hands (0.3% detection rate)
- **Solution:** Switched to CNN-based direct image classification, then finally to landmark-based approach

### Challenge 3: Domain Gap (Critical)
- **Problem:** Models trained on Kaggle/studio images achieved 100% val accuracy but performed terribly on live webcam
- **Root Cause:** Different lighting, backgrounds, hand angles, camera quality between training data and webcam
- **Solution:** Collected training data directly from user's webcam + used landmarks instead of raw pixels

### Challenge 4: Class Imbalance
- **Problem:** Different datasets had varying numbers of samples per class
- **Solution:** Implemented `WeightedRandomSampler` and weighted `CrossEntropyLoss` for balanced training

### Challenge 5: Training Speed on CPU
- **Problem:** No GPU available, training 87K images was very slow (~12 min/epoch)
- **Solution:** Optimized with larger batch sizes, parallel data loading (4 workers), `AdamW` optimizer, and `OneCycleLR` scheduler

### Challenge 6: Unicode Encoding on Windows
- **Problem:** Star character (★) in print statements crashed on Windows (cp1252 encoding)
- **Solution:** Replaced Unicode characters with ASCII equivalents

---

## Project Structure

```
ASL_DWY/
├── config.py                    # Central configuration (paths, parameters)
├── live_detect.py               # 🎯 Main live detection application
├── main.py                      # Original main app (legacy, uses old API)
├── requirements.txt             # Python dependencies
│
├── src/                         # Core modules
│   ├── webcam.py                # OpenCV webcam capture
│   ├── hand_tracker.py          # Hand tracking (legacy MediaPipe API)
│   ├── asl_classifier.py        # PyTorch MLP classifier
│   └── gesture_buffer.py        # Letter confirmation & word building
│
├── tools/                       # Training & data collection
│   ├── collect_landmarks.py     # 🎯 Webcam landmark data collector
│   ├── train_landmarks.py       # 🎯 Landmark MLP trainer
│   ├── train_simple.py          # CNN trainer (Kaggle dataset)
│   ├── train_fast.py            # Optimized CNN trainer
│   ├── train_cnn.py             # Original CNN trainer
│   ├── train_robust.py          # Robust trainer with class balancing
│   ├── train_model.py           # Basic MLP trainer
│   ├── resume_train.py          # Resume CNN training from checkpoint
│   ├── collect_data.py          # Legacy data collector
│   └── extract_landmarks.py     # Extract landmarks from image datasets
│
├── models/                      # Saved model weights
│   ├── asl_landmark.pth         # 🎯 Active landmark model (251KB)
│   ├── asl_cnn.pth              # Best CNN model (Kaggle data)
│   ├── asl_cnn_epoch*.pth       # CNN checkpoints
│   └── hand_landmarker.task     # MediaPipe hand detection model
│
├── data/
│   └── landmarks/
│       └── collected_landmarks.csv  # Webcam collected landmark data
│
├── Hand-Gestures/               # Dataset: 28×28 images (24 classes)
│   ├── Train/
│   └── Test/
│
└── new_asl_data/                # Dataset: Kaggle ASL Alphabet
    ├── asl_alphabet_train/      # 87K images (29 classes, 200×200px)
    └── asl_alphabet_test/       # 28 test images
```

---

## How It Works

### Step 1: Hand Detection (MediaPipe)
```
Webcam frame → RGB conversion → MediaPipe HandLandmarker → 21 3D landmarks
```
MediaPipe detects the hand and returns 21 key points (wrist, finger joints, fingertips) with x, y, z coordinates.

### Step 2: Landmark Normalization
```python
# All landmarks normalized relative to wrist for translation invariance
for each landmark:
    feature_x = landmark.x - wrist.x
    feature_y = landmark.y - wrist.y
    feature_z = landmark.z - wrist.z
# Result: 63 features (21 landmarks × 3 coordinates)
```

### Step 3: Classification (MLP)
```
63 features → Linear(256) → BN → ReLU → Dropout(0.3)
           → Linear(128) → BN → ReLU → Dropout(0.3)
           → Linear(64)  → BN → ReLU → Dropout(0.2)
           → Linear(24)  → Softmax → Predicted letter
```

### Step 4: Prediction Smoothing
- 7-frame sliding window with majority voting
- Eliminates flickering between predictions
- Requires ≥70% confidence threshold

### Step 5: Hold-to-Confirm
- Hold the same letter steady for 1 second to add it to the text buffer
- Prevents accidental letter input
- Visual progress bar shows confirmation progress

---

## Setup & Installation

### Prerequisites
- Python 3.10+
- Webcam

### Install Dependencies
```bash
pip install -r requirements.txt
pip install torchvision
```

### Dependencies
| Package | Purpose |
|---------|---------|
| `opencv-python` | Webcam capture & display |
| `mediapipe` | Hand landmark detection |
| `torch` | Deep learning framework |
| `torchvision` | Image transforms |
| `numpy` | Numerical computing |
| `pandas` | Data handling |
| `scikit-learn` | Metrics & preprocessing |
| `tqdm` | Progress bars |

---

## Usage

### Quick Start — Run Live Detection
```bash
python live_detect.py
```

### Collect Your Own Training Data
```bash
python tools/collect_landmarks.py
```
- Press **SPACE** to start collecting for each letter
- Hold the ASL sign steady — auto-collects 50 samples
- Press **S** to skip, **Q** to quit

### Train the Landmark Model
```bash
python tools/train_landmarks.py
```

### Controls (Live Detection)
| Key | Action |
|-----|--------|
| `Q` | Quit |
| `C` | Clear text |
| `SPACE` | Add space to text |
| `BACKSPACE` | Delete last letter |

---

## Results

### Landmark MLP (Active Model)

- **Training data:** 1,200 samples (50 per letter × 24 letters)
- **Architecture:** MLP with 63 input features
- **Training time:** 5.2 seconds (100 epochs)
- **Validation accuracy:** 100%
- **Live webcam performance:** Good — detects letters reliably

### Supported Letters
`A B C D E F G H I K L M N O P Q R S T U V W X Y`

> **Note:** J and Z are excluded as they require hand motion (dynamic gestures), not static poses.

---

## Future Work

- [ ] **Phase 3:** Add facial emotion detection
- [ ] **Phase 4:** Text-to-speech with emotional voice output
- [ ] **Dynamic gestures:** Support J, Z, and common ASL words
- [ ] **Two-hand support:** Detect and classify both hands simultaneously
- [ ] **Larger vocabulary:** Move beyond fingerspelling to common ASL signs
- [ ] **Continuous signing:** Automatically detect letter transitions without hold-to-confirm
- [ ] **Model improvements:** Collect more training data, add data augmentation on landmarks

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.10 / JavaScript (ES6+) |
| Hand Detection | MediaPipe Tasks API (v0.10.32) |
| Deep Learning | PyTorch 2.10 / ONNX Runtime Web |
| Computer Vision | OpenCV |
| Data Processing | NumPy, Pandas |
| Web & Mobile Bridge | Capacitor v8.3.4, Vanilla CSS (Aurora Theme) |

---

## Web Application (GESTURA)

We have built a premium, client-side web application named **GESTURA** that performs real-time ASL fingerspelling and hand gesture recognition directly in the web browser.

### Key Features
- **100% Client-Side AI**: No server required. Models load from local directory assets and run locally via WebAssembly (WASM).
- **Multi-Model Selector**: Swap between different models live:
  - **Landmark MLP**: Forward-pass multilayer perceptron using MediaPipe landmarks.
  - **YOLO11 Classifier**: Deep-learning classifier run locally via ONNX Runtime Web.
- **Responsive "Aurora" Design**: Clean dark-mode theme, smooth animations, and optimized layout.

### Running the Web App Locally
To run the local development server for the web app:
```bash
npm run dev
```
Then open `http://localhost:8080` in your web browser.

---

## Mobile Application Packaging (Capacitor)

The GESTURA web application is fully packaged into an offline-capable Android mobile application.

### Mobile Packaging Architecture
- **Runtime Bridge**: Capacitor is used to wrap the SPA inside a native WebView.
- **Offline Assets**: All WASM files (ONNX Runtime, MediaPipe) and model weights (`asl_yolo11.onnx`, `hand_landmarker.task`) are bundled directly within the APK's assets folder (`android/app/src/main/assets/public`).
- **Hardware Integration**: Requests local webcam permissions natively at launch.

### Compilation Prerequisites
- **JDK Version**: JDK 21 is required for compiling the Android Gradle project.
- **Android SDK**: Install API 36 platforms and build-tools.

### Compilation Commands
To sync assets and build the debug APK:
```bash
# Sync web assets to the Android project folder
npx cap sync android

# Run the Gradle build with JDK 21
$env:JAVA_HOME="C:\Users\user-name\AppData\Local\Java\jdk21"; .\gradlew.bat assembleDebug
```
The output APK is generated at:
`android/app/build/outputs/apk/debug/app-debug.apk`

---

*Built as part of the ASL to Emotional Voice project (ASL_DWY)*
