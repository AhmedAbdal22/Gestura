"""
Live ASL Detection using CNN model (for comparison)
"""

import cv2
import torch
import torchvision.transforms as transforms
import numpy as np
from pathlib import Path
import sys
import time
import urllib.request

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

sys.path.insert(0, str(Path(__file__).parent))
import config
from tools.train_simple import FastCNN

MODEL_PATH = config.MODELS_DIR / "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"

def download_model():
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

class LiveDetectorCNN:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        model_path = config.MODELS_DIR / "asl_cnn.pth"
        print(f"Loading CNN model: {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device)
        
        self.classes = checkpoint.get('classes', list('ABCDEFGHIJKLMNOPQRSTUVWXYZ') + ['del','nothing','space'])
        self.img_size = checkpoint.get('img_size', 64)
        
        self.model = FastCNN(len(self.classes), self.img_size).to(self.device)
        self.model.load_state_dict(checkpoint['state_dict'])
        self.model.eval()
        print(f"Classes: {len(self.classes)}, Image size: {self.img_size}")
        
        download_model()
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
            num_hands=1, min_hand_detection_confidence=0.5
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])
        
        self.history = []
        self.text = ""
        self.last_letter = None
        self.last_time = 0

    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        print("\n" + "="*40)
        print("LIVE ASL - CNN MODEL")
        print("="*40)
        
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self.detector.detect(mp_img)
            
            letter, conf, top3 = None, 0, []
            
            if result.hand_landmarks:
                lm = result.hand_landmarks[0]
                h, w = frame.shape[:2]
                xs = [p.x*w for p in lm]; ys = [p.y*h for p in lm]
                pad = 40
                x1,y1 = max(0,int(min(xs))-pad), max(0,int(min(ys))-pad)
                x2,y2 = min(w,int(max(xs))+pad), min(h,int(max(ys))+pad)
                size = max(x2-x1, y2-y1)
                cx,cy = (x1+x2)//2, (y1+y2)//2
                x1,y1 = max(0,cx-size//2), max(0,cy-size//2)
                x2,y2 = min(w,x1+size), min(h,y1+size)
                
                roi = frame[y1:y2, x1:x2]
                if roi.size > 0:
                    tensor = self.transform(roi).unsqueeze(0).to(self.device)
                    with torch.no_grad():
                        out = self.model(tensor)
                        probs = torch.softmax(out, 1)
                        conf, idx = probs.max(1)
                        conf = conf.item()
                        letter = self.classes[idx.item()]
                        top_p, top_i = probs.topk(3,1)
                        top3 = [(self.classes[i.item()],p.item()) for i,p in zip(top_i[0],top_p[0])]
                
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 3)
                for p in lm:
                    cv2.circle(frame, (int(p.x*w),int(p.y*h)), 4, (255,0,0), -1)
                
                # Smoothing
                if letter:
                    self.history.append((letter, conf))
                    if len(self.history) > 7: self.history.pop(0)
                    from collections import Counter
                    votes = Counter([h[0] for h in self.history])
                    best = votes.most_common(1)[0]
                    if best[1] >= 4:
                        letter = best[0]
                        conf = np.mean([h[1] for h in self.history if h[0]==best[0]])
                    
                    # Hold to confirm
                    if conf >= 0.7:
                        now = time.time()
                        if letter == self.last_letter:
                            if now - self.last_time >= 1.0:
                                if letter == 'space': self.text += ' '
                                elif letter == 'del': self.text = self.text[:-1]
                                elif letter != 'nothing': self.text += letter
                                self.last_time = now
                        else:
                            self.last_letter = letter
                            self.last_time = now
            else:
                self.history.clear()
                self.last_letter = None
            
            # Draw UI
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0,0), (w,90), (30,30,30), -1)
            if letter and conf > 0.3:
                color = (0,255,0) if conf>0.8 else (0,255,255) if conf>0.6 else (0,100,255)
                cv2.putText(frame, letter, (15,70), cv2.FONT_HERSHEY_SIMPLEX, 2.5, color, 4)
                cv2.rectangle(frame, (100,25), (300,45), (50,50,50), -1)
                cv2.rectangle(frame, (100,25), (100+int(200*conf),45), color, -1)
                cv2.putText(frame, f"{conf:.0%}", (310,42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
                if top3:
                    txt = "  ".join([f"{l}:{c:.0%}" for l,c in top3])
                    cv2.putText(frame, txt, (100,82), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180,180,180), 1)
            
            cv2.putText(frame, "[CNN MODEL]", (w-200, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,165,255), 2)
            
            cv2.rectangle(frame, (0,h-50), (w,h), (30,30,30), -1)
            display = self.text if self.text else "(hold letter 1s to confirm)"
            cv2.putText(frame, display, (15,h-15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            
            cv2.imshow('ASL Live - CNN Model', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break
            elif key == ord('c'): self.text = ""
        
        cap.release()
        cv2.destroyAllWindows()
        self.detector.close()

if __name__ == "__main__":
    LiveDetectorCNN().run()
