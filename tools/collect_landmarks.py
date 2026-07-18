"""
Quick Landmark Data Collector
Uses MediaPipe Tasks API for hand tracking.
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import time
import urllib.request

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

MODEL_PATH = config.MODELS_DIR / "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"

def download_model():
    if not MODEL_PATH.exists():
        print("Downloading hand model...")
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


# Letters to collect (excluding J and Z which need motion)
LETTERS = list("ABCDEFGHIKLMNOPQRSTUVWXY")
SAMPLES_PER_LETTER = 50


def main():
    download_model()
    
    # Setup hand detector
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        num_hands=1, min_hand_detection_confidence=0.5
    )
    detector = vision.HandLandmarker.create_from_options(options)
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    all_data = []
    
    print("\n" + "="*50)
    print("LANDMARK DATA COLLECTOR")
    print("="*50)
    print(f"Collecting {SAMPLES_PER_LETTER} samples for each of {len(LETTERS)} letters")
    print("Press SPACE to start collecting for each letter")
    print("Press S to skip a letter")
    print("Press Q to quit")
    print("="*50)
    
    for letter in LETTERS:
        print(f"\n>>> Prepare to show letter: {letter}")
        print("Press SPACE when ready...")
        
        # Wait for user to be ready
        waiting = True
        while waiting:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            
            cv2.putText(frame, f"Next: {letter}", (200, 200), 
                       cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 4)
            cv2.putText(frame, "SPACE=Start  S=Skip  Q=Quit", (100, 400),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.imshow("Collector", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                waiting = False
            elif key == ord('s'):
                print(f"  Skipping {letter}")
                waiting = False
                continue
            elif key == ord('q'):
                print("Quitting...")
                cap.release()
                cv2.destroyAllWindows()
                detector.close()
                return
        
        # Collect samples
        collected = 0
        while collected < SAMPLES_PER_LETTER:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            
            # Detect hand
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_img)
            
            if result.hand_landmarks:
                lm = result.hand_landmarks[0]
                wrist = lm[0]
                
                # Extract normalized landmarks (63 features)
                landmarks = []
                for p in lm:
                    landmarks.extend([p.x - wrist.x, p.y - wrist.y, p.z - wrist.z])
                
                all_data.append(landmarks + [letter])
                collected += 1
                
                # Draw progress
                h, w = frame.shape[:2]
                for p in lm:
                    cx, cy = int(p.x * w), int(p.y * h)
                    cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)
                
                color = (0, 255, 0)
            else:
                color = (0, 0, 255)
            
            # UI
            cv2.putText(frame, f"{letter}: {collected}/{SAMPLES_PER_LETTER}", (20, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
            
            # Progress bar
            pct = collected / SAMPLES_PER_LETTER
            cv2.rectangle(frame, (20, 70), (620, 90), (50, 50, 50), -1)
            cv2.rectangle(frame, (20, 70), (20 + int(600 * pct), 90), color, -1)
            
            cv2.imshow("Collector", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        print(f"  Collected {collected} samples for {letter}")
    
    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    
    # Save data
    if all_data:
        cols = [f"lm_{i}_{c}" for i in range(21) for c in ['x', 'y', 'z']] + ['label']
        df = pd.DataFrame(all_data, columns=cols)
        
        output_path = config.LANDMARKS_DIR / "collected_landmarks.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        
        print(f"\n{'='*50}")
        print(f"SAVED: {output_path}")
        print(f"Total samples: {len(df)}")
        print(f"Letters: {df['label'].nunique()}")
        print(f"{'='*50}")
    else:
        print("No data collected!")


if __name__ == "__main__":
    main()
