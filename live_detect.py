"""
Live ASL Detection - Unified App with Model Selection
Supports: Landmark MLP, YOLO, CNN (Kaggle), FastCNN (28x28)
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

HAND_MODEL_PATH = config.MODELS_DIR / "hand_landmarker.task"
HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"


def download_hand_model():
    if not HAND_MODEL_PATH.exists():
        print("Downloading hand detection model...")
        HAND_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)


def select_model():
    """Interactive model selection menu."""
    models = []
    
    # Check which models are available
    if (config.MODELS_DIR / "asl_landmark.pth").exists():
        models.append(("1", "Landmark MLP", "Your webcam data, 251KB, fastest"))
    
    yolo_path = Path(__file__).parent / "yolo_models" / "asl_new" / "weights" / "best.pt"
    if not yolo_path.exists():
        yolo_path = Path(__file__).parent / "yolo_models" / "asl_yolo11_best.pt"
    if yolo_path.exists():
        models.append(("2", "YOLO Classifier", "Kaggle data, 9.6MB"))
    
    if (config.MODELS_DIR / "asl_cnn.pth").exists():
        models.append(("3", "CNN (Kaggle)", "Kaggle 64x64, 9.9MB"))
    
    if (config.MODELS_DIR / "asl_cnn_epoch100.pth").exists():
        models.append(("4", "FastCNN (28x28)", "Hand-Gestures dataset, 9.9MB"))
    
    print("\n" + "=" * 50)
    print("   ASL LIVE DETECTION - MODEL SELECTION")
    print("=" * 50)
    print()
    for num, name, desc in models:
        print(f"  [{num}] {name}")
        print(f"      {desc}")
        print()
    print("=" * 50)
    
    while True:
        choice = input("Select model (1-4): ").strip()
        valid = [m[0] for m in models]
        if choice in valid:
            selected = [m for m in models if m[0] == choice][0]
            print(f"\n>>> Using: {selected[1]}")
            return int(choice)
        print(f"Invalid. Choose from: {', '.join(valid)}")


# ========== MODEL LOADERS ==========

def load_landmark_model(device):
    from tools.train_landmarks import LandmarkMLP
    checkpoint = torch.load(config.MODELS_DIR / "asl_landmark.pth", map_location=device)
    classes = checkpoint['classes']
    model = LandmarkMLP(len(classes)).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, classes, "LANDMARK MLP"


def load_cnn_model(device):
    from tools.train_simple import FastCNN
    checkpoint = torch.load(config.MODELS_DIR / "asl_cnn.pth", map_location=device)
    classes = checkpoint['classes']
    img_size = checkpoint.get('img_size', 64)
    model = FastCNN(len(classes), img_size).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, classes, img_size, "CNN (KAGGLE)"


def load_fastcnn_model(device):
    from tools.train_fast import FastASLCNN
    checkpoint = torch.load(config.MODELS_DIR / "asl_cnn_epoch100.pth", map_location=device)
    classes = checkpoint['classes']
    model = FastASLCNN(len(classes)).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, classes, "FAST CNN (28x28)"


def load_yolo_model():
    from ultralytics import YOLO
    yolo_path = Path(__file__).parent / "yolo_models" / "asl_new" / "weights" / "best.pt"
    if not yolo_path.exists():
        yolo_path = Path(__file__).parent / "yolo_models" / "asl_yolo11_best.pt"
    model = YOLO(str(yolo_path))
    return model, "YOLO"


# ========== PREDICTION FUNCTIONS ==========

def predict_landmark(model, classes, landmarks, device):
    """Predict using landmark features."""
    wrist = landmarks[0]
    features = []
    for p in landmarks:
        features.extend([p.x - wrist.x, p.y - wrist.y, p.z - wrist.z])
    
    tensor = torch.FloatTensor(features).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(tensor)
        probs = torch.softmax(out, 1)
        conf, idx = probs.max(1)
        top_p, top_i = probs.topk(3, 1)
        top3 = [(classes[i.item()], p.item()) for i, p in zip(top_i[0], top_p[0])]
    return classes[idx.item()], conf.item(), top3


def predict_cnn(model, classes, roi, img_size, device):
    """Predict using CNN on cropped image."""
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    tensor = transform(roi).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(tensor)
        probs = torch.softmax(out, 1)
        conf, idx = probs.max(1)
        top_p, top_i = probs.topk(3, 1)
        top3 = [(classes[i.item()], p.item()) for i, p in zip(top_i[0], top_p[0])]
    return classes[idx.item()], conf.item(), top3


def predict_fastcnn(model, classes, roi, device):
    """Predict using FastCNN (28x28) on cropped image."""
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    tensor = transform(roi).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(tensor)
        probs = torch.softmax(out, 1)
        conf, idx = probs.max(1)
        top_p, top_i = probs.topk(3, 1)
        top3 = [(classes[i.item()], p.item()) for i, p in zip(top_i[0], top_p[0])]
    return classes[idx.item()], conf.item(), top3


def predict_yolo(model, roi):
    """Predict using YOLO classifier."""
    results = model(roi, verbose=False)
    if results and results[0].probs is not None:
        probs = results[0].probs
        conf = float(probs.top1conf)
        letter = model.names[probs.top1]
        top5_idx = probs.top5
        top5_conf = probs.top5conf.cpu().numpy()
        top3 = [(model.names[i], float(c)) for i, c in zip(top5_idx[:3], top5_conf[:3])]
        return letter, conf, top3
    return None, 0, []


# ========== MAIN APP ==========

def run(model_choice):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    download_hand_model()
    
    # Load selected model
    model_label = ""
    label_color = (0, 255, 0)
    model = classes = img_size = None
    
    if model_choice == 1:
        model, classes, model_label = load_landmark_model(device)
        label_color = (0, 255, 0)  # Green
    elif model_choice == 2:
        model, model_label = load_yolo_model()
        label_color = (255, 0, 255)  # Purple
    elif model_choice == 3:
        model, classes, img_size, model_label = load_cnn_model(device)
        label_color = (0, 165, 255)  # Orange
    elif model_choice == 4:
        model, classes, model_label = load_fastcnn_model(device)
        label_color = (0, 0, 255)  # Red
    
    # MediaPipe hand detector
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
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
    
    print(f"\n{'='*40}")
    print(f"LIVE ASL - {model_label}")
    print(f"{'='*40}")
    print("Q=Quit C=Clear SPACE=Space BS=Delete")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        fh, fw = frame.shape[:2]
        
        # Detect hand
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(mp_img)
        
        letter, conf, top3, landmarks_px = None, 0, [], None
        
        if result.hand_landmarks:
            lm = result.hand_landmarks[0]
            xs = [p.x * fw for p in lm]
            ys = [p.y * fh for p in lm]
            landmarks_px = [(int(p.x * fw), int(p.y * fh)) for p in lm]
            
            # Get bounding box
            pad = 40
            x1, y1 = max(0, int(min(xs)) - pad), max(0, int(min(ys)) - pad)
            x2, y2 = min(fw, int(max(xs)) + pad), min(fh, int(max(ys)) + pad)
            size = max(x2 - x1, y2 - y1)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            x1, y1 = max(0, cx - size // 2), max(0, cy - size // 2)
            x2, y2 = min(fw, x1 + size), min(fh, y1 + size)
            
            roi = frame[y1:y2, x1:x2]
            
            # Predict based on model type
            if model_choice == 1:
                letter, conf, top3 = predict_landmark(model, classes, lm, device)
            elif model_choice == 2 and roi.size > 0:
                letter, conf, top3 = predict_yolo(model, roi)
            elif model_choice == 3 and roi.size > 0:
                letter, conf, top3 = predict_cnn(model, classes, roi, img_size, device)
            elif model_choice == 4 and roi.size > 0:
                letter, conf, top3 = predict_fastcnn(model, classes, roi, device)
            
            # Draw box & landmarks
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            if landmarks_px:
                conns = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
                         (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
                         (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)]
                for s, e in conns:
                    cv2.line(frame, landmarks_px[s], landmarks_px[e], (0, 200, 0), 2)
                for pt in landmarks_px:
                    cv2.circle(frame, pt, 4, (255, 0, 0), -1)
            
            # Smoothing
            if letter:
                history.append((letter, conf))
                if len(history) > 7:
                    history.pop(0)
                from collections import Counter
                votes = Counter([h[0] for h in history])
                best = votes.most_common(1)[0]
                if best[1] >= 4:
                    letter = best[0]
                    conf = np.mean([h[1] for h in history if h[0] == best[0]])
                
                # Hold to confirm
                if conf >= 0.6:
                    now = time.time()
                    if letter == last_letter:
                        if now - last_time >= 1.0:
                            ll = letter.lower() if isinstance(letter, str) else letter
                            if ll == 'space':
                                text += ' '
                            elif ll == 'del':
                                text = text[:-1]
                            elif ll != 'nothing':
                                text += letter
                            last_time = now
                    else:
                        last_letter = letter
                        last_time = now
        else:
            history.clear()
            last_letter = None
        
        # ===== DRAW UI =====
        # Top bar
        cv2.rectangle(frame, (0, 0), (fw, 90), (30, 30, 30), -1)
        
        if letter and conf > 0.3:
            color = (0, 255, 0) if conf > 0.8 else (0, 255, 255) if conf > 0.6 else (0, 100, 255)
            cv2.putText(frame, str(letter), (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 2.5, color, 4)
            
            # Confidence bar
            cv2.rectangle(frame, (100, 25), (300, 45), (50, 50, 50), -1)
            cv2.rectangle(frame, (100, 25), (100 + int(200 * conf), 45), color, -1)
            cv2.putText(frame, f"{conf:.0%}", (310, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Hold progress bar
            if last_letter == letter:
                hold = min(1, time.time() - last_time)
                cv2.rectangle(frame, (100, 55), (100 + int(200 * hold), 65), (255, 165, 0), -1)
            
            # Top 3 predictions
            if top3:
                txt = "  ".join([f"{l}:{c:.0%}" for l, c in top3])
                cv2.putText(frame, txt, (100, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
        
        # Model label
        cv2.putText(frame, f"[{model_label}]", (fw - 30 - len(model_label) * 16, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, label_color, 2)
        
        # Bottom bar
        cv2.rectangle(frame, (0, fh - 50), (fw, fh), (30, 30, 30), -1)
        display = text if text else "(hold letter 1s to confirm)"
        cv2.putText(frame, display, (15, fh - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, "Q=Quit C=Clear SPACE=Space BS=Delete", (10, fh - 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1)
        
        cv2.imshow(f'ASL Live - {model_label}', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            text = ""
        elif key == ord(' '):
            text += " "
        elif key == 8:
            text = text[:-1]
    
    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    
    if text:
        print(f"\nText: {text}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run live ASL detection.")
    parser.add_argument("--model", type=int, choices=[1, 2, 3, 4], help="Model choice (1: Landmark MLP, 2: YOLO, 3: CNN Kaggle, 4: FastCNN)")
    args = parser.parse_args()
    
    if args.model:
        choice = args.model
        print(f"\n>>> Selected model {choice} via command-line argument.")
    else:
        choice = select_model()
    run(choice)
