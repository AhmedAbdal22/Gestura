"""
Train landmark-based MLP classifier on collected webcam data.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import sys
import time

sys.path.insert(0, str(Path(__file__).parent.parent))
import config


class LandmarkMLP(nn.Module):
    """MLP for 63-feature landmark classification."""
    
    def __init__(self, num_classes=24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(63, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )
        self.classes = None
    
    def forward(self, x):
        return self.net(x)


def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load data
    csv_path = config.LANDMARKS_DIR / "collected_landmarks.csv"
    print(f"Loading: {csv_path}")
    df = pd.read_csv(csv_path)
    
    print(f"Samples: {len(df)}")
    print(f"Classes: {df['label'].nunique()}")
    print(f"Per class:\n{df['label'].value_counts().to_string()}")
    
    # Prepare data
    X = df.drop('label', axis=1).values.astype(np.float32)
    le = LabelEncoder()
    y = le.fit_transform(df['label'].values)
    classes = list(le.classes_)
    
    X_tensor = torch.FloatTensor(X)
    y_tensor = torch.LongTensor(y)
    
    dataset = TensorDataset(X_tensor, y_tensor)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=32)
    
    print(f"\nTrain: {train_size}, Val: {val_size}")
    
    # Model
    model = LandmarkMLP(len(classes)).to(device)
    model.classes = classes
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    
    print(f"\n{'='*50}")
    print("TRAINING LANDMARK MODEL")
    print(f"{'='*50}")
    
    best_acc = 0
    start = time.time()
    
    for epoch in range(1, 101):
        model.train()
        train_loss, correct, total = 0, 0, 0
        
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            out = model(X_batch)
            loss = criterion(out, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * y_batch.size(0)
            _, pred = out.max(1)
            total += y_batch.size(0)
            correct += pred.eq(y_batch).sum().item()
        
        scheduler.step()
        train_acc = 100 * correct / total
        
        # Validate
        model.eval()
        val_correct, val_total = 0, 0
        all_preds, all_labels = [], []
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                out = model(X_batch)
                _, pred = out.max(1)
                val_total += y_batch.size(0)
                val_correct += pred.eq(y_batch).sum().item()
                all_preds.extend(pred.cpu().numpy())
                all_labels.extend(y_batch.cpu().numpy())
        
        val_acc = 100 * val_correct / val_total
        
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch}: Train {train_acc:.1f}%, Val {val_acc:.1f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            save_path = config.MODELS_DIR / "asl_landmark.pth"
            torch.save({
                'state_dict': model.state_dict(),
                'classes': classes
            }, save_path)
    
    print(f"\n{'='*50}")
    print(f"DONE! Best Val Accuracy: {best_acc:.1f}%")
    print(f"Time: {(time.time()-start):.1f}s")
    print(f"Model saved: {config.MODELS_DIR / 'asl_landmark.pth'}")
    print(f"\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=classes, digits=2))


if __name__ == "__main__":
    train()
