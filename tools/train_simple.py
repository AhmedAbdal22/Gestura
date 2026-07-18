"""
Simple fast training - train only, validate with split
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler, random_split
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from pathlib import Path
from collections import Counter
import sys
from tqdm import tqdm
import time
import os

os.environ['OMP_NUM_THREADS'] = '8'
torch.set_num_threads(8)

sys.path.insert(0, str(Path(__file__).parent.parent))
import config


class ASLDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        self.samples = []
        for class_name in self.classes:
            class_dir = self.root_dir / class_name
            for ext in ['*.jpg', '*.png', '*.jpeg']:
                for img_path in class_dir.glob(ext):
                    self.samples.append((str(img_path), self.class_to_idx[class_name]))
        
        print(f"Loaded {len(self.samples)} samples, {len(self.classes)} classes: {self.classes}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label
    
    def get_sample_weights(self):
        labels = [s[1] for s in self.samples]
        counts = Counter(labels)
        total = len(labels)
        weights = {c: total/n for c, n in counts.items()}
        return torch.DoubleTensor([weights[l] for l in labels])
    
    def get_class_weights(self):
        labels = [s[1] for s in self.samples]
        counts = Counter(labels)
        total = len(labels)
        return torch.FloatTensor([total/(len(self.classes)*counts.get(i,1)) for i in range(len(self.classes))])


class FastCNN(nn.Module):
    def __init__(self, num_classes=29, input_size=64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
            
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
            
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
            
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1),
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(True), nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        self.classes = None
    
    def forward(self, x):
        return self.classifier(self.features(x))


def train(data_dir, epochs=30, batch_size=64, img_size=64):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("\n" + "="*60)
    print("TRAINING ON NEW ASL DATASET")
    print("="*60)
    print(f"Device: {device}")
    print(f"Image size: {img_size}x{img_size}")
    print(f"Batch size: {batch_size}")
    print(f"Epochs: {epochs}")
    
    # Transforms
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomRotation(15),
        transforms.RandomAffine(0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(0.2, 0.2, 0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Load dataset
    full_dataset = ASLDataset(data_dir, train_transform)
    classes = full_dataset.classes
    num_classes = len(classes)
    
    # Split 90/10
    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    val_dataset.dataset.transform = val_transform
    
    print(f"Train: {train_size}, Val: {val_size}")
    
    # Weighted sampler
    train_indices = train_dataset.indices
    all_weights = full_dataset.get_sample_weights()
    train_weights = torch.DoubleTensor([all_weights[i] for i in train_indices])
    sampler = WeightedRandomSampler(train_weights, len(train_weights), replacement=True)
    
    # Loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=4, pin_memory=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=4, pin_memory=False)
    
    # Model
    model = FastCNN(num_classes, img_size).to(device)
    model.classes = classes
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training
    criterion = nn.CrossEntropyLoss(weight=full_dataset.get_class_weights().to(device))
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.01, epochs=epochs, steps_per_epoch=len(train_loader))
    
    print("\n" + "="*60)
    print("TRAINING")
    print("="*60)
    
    best_acc = 0
    start = time.time()
    
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, correct, total = 0, 0, 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", ncols=100)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            train_loss += loss.item() * labels.size(0)
            _, pred = outputs.max(1)
            total += labels.size(0)
            correct += pred.eq(labels).sum().item()
            
            pbar.set_postfix(loss=f"{train_loss/total:.3f}", acc=f"{100*correct/total:.1f}%")
        
        # Validate
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, pred = outputs.max(1)
                val_total += labels.size(0)
                val_correct += pred.eq(labels).sum().item()
        
        val_acc = 100 * val_correct / val_total
        train_acc = 100 * correct / total
        print(f"Epoch {epoch}: Train {train_acc:.1f}%, Val {val_acc:.1f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({'state_dict': model.state_dict(), 'classes': classes, 'img_size': img_size},
                      config.MODELS_DIR / "asl_cnn.pth")
            print(f"  * New best: {best_acc:.1f}%")
        
        # Checkpoints
        if epoch in [1, 5, 10, 15, 20, 25, 30]:
            torch.save({'state_dict': model.state_dict(), 'classes': classes, 'img_size': img_size},
                      config.MODELS_DIR / f"asl_cnn_epoch{epoch}.pth")
            print(f"  Checkpoint saved: epoch {epoch}")
    
    print(f"\nDone! Best: {best_acc:.1f}%, Time: {(time.time()-start)/60:.1f} min")
    print(f"Model: {config.MODELS_DIR / 'asl_cnn.pth'}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--img-size', type=int, default=64)
    args = p.parse_args()
    train(args.data, args.epochs, args.batch_size, args.img_size)
