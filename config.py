"""
ASL Detection System - Configuration
All configurable parameters for the system.
"""

import os
from pathlib import Path

# =============================================================================
# PATHS
# =============================================================================
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
LANDMARKS_DIR = DATA_DIR / "landmarks"

# Create directories if they don't exist
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
LANDMARKS_DIR.mkdir(exist_ok=True)

# =============================================================================
# CAMERA SETTINGS
# =============================================================================
CAMERA_ID = 0  # Default webcam
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# =============================================================================
# MEDIAPIPE SETTINGS
# =============================================================================
MP_MAX_HANDS = 1  # Detect only one hand for ASL
MP_MIN_DETECTION_CONFIDENCE = 0.7
MP_MIN_TRACKING_CONFIDENCE = 0.5

# Hand landmarks: 21 points × 3 coordinates (x, y, z) = 63 features
NUM_LANDMARKS = 21
NUM_FEATURES = NUM_LANDMARKS * 3  # 63

# =============================================================================
# ASL CLASSES
# =============================================================================
ASL_CLASSES = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
    'U', 'V', 'W', 'X', 'Y', 'Z',
    'space', 'del', 'nothing'
]
NUM_CLASSES = len(ASL_CLASSES)  # 29

# =============================================================================
# CLASSIFIER SETTINGS
# =============================================================================
MODEL_PATH = MODELS_DIR / "asl_classifier.pth"

# MLP Architecture
HIDDEN_LAYERS = [256, 128, 64]
DROPOUT_RATE = 0.3

# Training
LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 50
TRAIN_SPLIT = 0.8

# =============================================================================
# GESTURE BUFFER SETTINGS
# =============================================================================
CONFIDENCE_THRESHOLD = 0.7  # Minimum confidence to accept prediction
LETTER_HOLD_TIME = 0.5  # Seconds to hold same letter before confirming
PREDICTION_SMOOTHING = 5  # Number of frames to average

# =============================================================================
# DATA COLLECTION SETTINGS
# =============================================================================
SAMPLES_PER_CLASS = 200  # Number of samples to collect per letter
COLLECTION_DELAY = 0.1  # Seconds between samples during collection
