"""
Image to Landmarks Extraction Tool
Uses MediaPipe Tasks API (v0.10.32+) for hand landmark extraction.
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import sys
from collections import Counter
import urllib.request
import os

# MediaPipe Tasks API
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

sys.path.insert(0, str(Path(__file__).parent.parent))

import config

# Path to hand landmarker model
MODEL_PATH = config.MODELS_DIR / "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"


def download_model():
    """Download the hand landmarker model if not present."""
    if not MODEL_PATH.exists():
        print(f"Downloading hand landmarker model...")
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"Model saved to: {MODEL_PATH}")
    return MODEL_PATH


def create_hand_landmarker():
    """Create a HandLandmarker instance."""
    model_path = download_model()
    
    base_options = python.BaseOptions(model_asset_path=str(model_path))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    return vision.HandLandmarker.create_from_options(options)


def extract_landmarks_from_image(image_path, landmarker):
    """
    Extract hand landmarks from a single image.
    
    Args:
        image_path: Path to image file
        landmarker: MediaPipe HandLandmarker instance
        
    Returns:
        numpy array of 63 features or None if no hand detected
    """
    # Read image
    image = cv2.imread(str(image_path))
    if image is None:
        return None
    
    # Convert BGR to RGB
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Create MediaPipe Image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
    
    # Detect hands
    result = landmarker.detect(mp_image)
    
    if not result.hand_landmarks:
        return None
    
    # Get first hand's landmarks, normalize to wrist
    hand_landmarks = result.hand_landmarks[0]
    wrist = hand_landmarks[0]
    
    landmarks = []
    for lm in hand_landmarks:
        landmarks.extend([
            lm.x - wrist.x,
            lm.y - wrist.y,
            lm.z - wrist.z
        ])
    
    return np.array(landmarks, dtype=np.float32)


def process_dataset(data_dir, output_file=None, split_name="data"):
    """
    Process all images in a dataset directory.
    
    Args:
        data_dir: Root directory with class subdirectories
        output_file: Output CSV path
        split_name: Name for the split (train/test)
        
    Returns:
        Path to saved CSV file
    """
    data_dir = Path(data_dir)
    
    if output_file is None:
        output_file = config.LANDMARKS_DIR / f"landmarks_{split_name}.csv"
    else:
        output_file = Path(output_file)
    
    # Get all class directories
    class_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    
    print(f"\n{'='*60}")
    print(f"Processing {split_name} dataset")
    print(f"{'='*60}")
    print(f"Directory: {data_dir}")
    print(f"Classes found: {len(class_dirs)}")
    print(f"Classes: {[d.name for d in class_dirs]}")
    
    # Create hand landmarker
    landmarker = create_hand_landmarker()
    
    all_landmarks = []
    all_labels = []
    failed_counts = Counter()
    success_counts = Counter()
    
    for class_dir in class_dirs:
        class_name = class_dir.name
        image_files = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png")) + list(class_dir.glob("*.jpeg"))
        
        print(f"\nProcessing class '{class_name}': {len(image_files)} images")
        
        for img_path in tqdm(image_files, desc=class_name, ncols=80):
            landmarks = extract_landmarks_from_image(img_path, landmarker)
            
            if landmarks is not None:
                all_landmarks.append(landmarks)
                all_labels.append(class_name)
                success_counts[class_name] += 1
            else:
                failed_counts[class_name] += 1
    
    landmarker.close()
    
    # Create DataFrame
    columns = [f"lm_{i}_{coord}" for i in range(21) for coord in ['x', 'y', 'z']]
    df = pd.DataFrame(all_landmarks, columns=columns)
    df['label'] = all_labels
    
    # Save
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)
    
    # Print summary
    print(f"\n{'='*60}")
    print("EXTRACTION SUMMARY")
    print(f"{'='*60}")
    print(f"Total images processed: {sum(success_counts.values()) + sum(failed_counts.values())}")
    print(f"Successful extractions: {sum(success_counts.values())}")
    print(f"Failed extractions: {sum(failed_counts.values())}")
    print(f"\nPer-class breakdown:")
    
    for class_name in sorted(set(list(success_counts.keys()) + list(failed_counts.keys()))):
        s = success_counts.get(class_name, 0)
        f = failed_counts.get(class_name, 0)
        total = s + f
        pct = 100 * s / total if total > 0 else 0
        print(f"  {class_name}: {s}/{total} ({pct:.1f}% success)")
    
    print(f"\nSaved to: {output_file}")
    
    return output_file


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Extract landmarks from image dataset')
    parser.add_argument('--data-dir', type=str, required=True,
                       help='Directory containing class subdirectories')
    parser.add_argument('--output', type=str, default=None,
                       help='Output CSV file path')
    parser.add_argument('--name', type=str, default='data',
                       help='Name for this split (e.g., train, test)')
    
    args = parser.parse_args()
    
    process_dataset(args.data_dir, args.output, args.name)


if __name__ == "__main__":
    main()
