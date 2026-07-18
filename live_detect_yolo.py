"""
Live ASL Detection using YOLO Classification model
Uses MediaPipe for hand detection + YOLO for classification
"""

import cv2
import time
import numpy as np
from pathlib import Path
import urllib.request

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from ultralytics import YOLO

MODEL_DIR = Path(__file__).parent / "yolo_models"
HAND_MODEL = Path(__file__).parent / "models" / "hand_landmarker.task"

def main():
    # Load YOLO classification model
    model_path = MODEL_DIR / "asl_new" / "weights" / "best.pt"
    if not model_path.exists():
        model_path = MODEL_DIR / "asl_yolo11_best.pt"
    
    print(f"Loading YOLO model: {model_path}")
    model = YOLO(str(model_path))
    print(f"Classes: {model.names}")
    
    # MediaPipe hand detector
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(HAND_MODEL)),
        num_hands=1, min_hand_detection_confidence=0.5
    )
    detector = vision.HandLandmarker.create_from_options(options)
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    text = ""
    last_letter = None
    last_time = 0
    history = []
    
    print("\n" + "="*40)
    print("LIVE ASL - YOLO CLASSIFIER")
    print("="*40)
    print("Q=Quit C=Clear SPACE=Space")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        
        # Detect hand with MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(mp_img)
        
        letter, conf, top3 = None, 0, []
        
        if result.hand_landmarks:
            lm = result.hand_landmarks[0]
            xs = [p.x*w for p in lm]; ys = [p.y*h for p in lm]
            pad = 40
            x1,y1 = max(0,int(min(xs))-pad), max(0,int(min(ys))-pad)
            x2,y2 = min(w,int(max(xs))+pad), min(h,int(max(ys))+pad)
            size = max(x2-x1, y2-y1)
            cx,cy = (x1+x2)//2, (y1+y2)//2
            x1,y1 = max(0,cx-size//2), max(0,cy-size//2)
            x2,y2 = min(w,x1+size), min(h,y1+size)
            
            # Crop hand region
            roi = frame[y1:y2, x1:x2]
            if roi.size > 0:
                # YOLO classify on cropped hand
                results = model(roi, verbose=False)
                if results and results[0].probs is not None:
                    probs = results[0].probs
                    top1_idx = probs.top1
                    conf = float(probs.top1conf)
                    letter = model.names[top1_idx]
                    
                    # Top 3
                    top5_idx = probs.top5
                    top5_conf = probs.top5conf.cpu().numpy()
                    top3 = [(model.names[idx], float(c)) for idx, c in zip(top5_idx[:3], top5_conf[:3])]
            
            # Draw box and landmarks
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 3)
            for p in lm:
                cv2.circle(frame, (int(p.x*w), int(p.y*h)), 4, (255,0,0), -1)
            
            # Smoothing
            if letter:
                history.append((letter, conf))
                if len(history) > 7: history.pop(0)
                from collections import Counter
                votes = Counter([h[0] for h in history])
                best = votes.most_common(1)[0]
                if best[1] >= 4:
                    letter = best[0]
                    conf = np.mean([h[1] for h in history if h[0]==best[0]])
                
                # Hold to confirm
                if conf >= 0.5:
                    now = time.time()
                    if letter == last_letter:
                        if now - last_time >= 1.0:
                            if letter.lower() == 'space': text += ' '
                            elif letter.lower() == 'del': text = text[:-1]
                            elif letter.lower() != 'nothing': text += letter
                            last_time = now
                    else:
                        last_letter = letter
                        last_time = now
        else:
            history.clear()
            last_letter = None
        
        # Top bar
        cv2.rectangle(frame, (0,0), (w,90), (30,30,30), -1)
        if letter and conf > 0.3:
            color = (0,255,0) if conf>0.8 else (0,255,255) if conf>0.6 else (0,100,255)
            cv2.putText(frame, letter, (15,70), cv2.FONT_HERSHEY_SIMPLEX, 2.5, color, 4)
            cv2.rectangle(frame, (100,25), (300,45), (50,50,50), -1)
            cv2.rectangle(frame, (100,25), (100+int(200*conf),45), color, -1)
            cv2.putText(frame, f"{conf:.0%}", (310,42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
            
            if last_letter == letter:
                hold = min(1, time.time() - last_time)
                cv2.rectangle(frame, (100,55), (100+int(200*hold),65), (255,165,0), -1)
            
            if top3:
                txt = "  ".join([f"{l}:{c:.0%}" for l,c in top3])
                cv2.putText(frame, txt, (100,82), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180,180,180), 1)
        
        cv2.putText(frame, "[YOLO MODEL]", (w-220, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,255), 2)
        
        # Bottom bar
        cv2.rectangle(frame, (0,h-50), (w,h), (30,30,30), -1)
        display = text if text else "(hold letter 1s to confirm)"
        cv2.putText(frame, display, (15,h-15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.putText(frame, "Q=Quit C=Clear", (10,h-38), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120,120,120), 1)
        
        cv2.imshow('ASL Live - YOLO', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        elif key == ord('c'): text = ""
        elif key == ord(' '): text += " "
        elif key == 8: text = text[:-1]
    
    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    if text:
        print(f"\nText: {text}")


if __name__ == "__main__":
    main()
