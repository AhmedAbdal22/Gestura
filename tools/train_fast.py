"""
Fast CNN Training with Maximum Performance
Uses GPU, mixed precision, large batches, and parallel data loading.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.cuda.amp import autocast, GradScaler
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from pathlib import Path
from sklearn.metrics import classification_report
from collections import Counter
import sys
from tqdm import tqdm
import time
import os

# Maximum performance settings
os.environ['OMP_NUM_THREADS'] = '8'
os.environ['MKL_NUM_THREADS'] = '8'
torch.set_num_threads(8)

sys.path.insert(0, str(Path(__file__).parent.parent))

import config


class ASLImageDataset(Dataset):
    """Fast dataset for ASL images."""
    
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        
        self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        self.samples = []
        for class_name in self.classes:
            class_dir = self.root_dir / class_name
            for img_path in class_dir.glob("*.jpg"):
                self.samples.append((str(img_path), self.class_to_idx[class_name]))
            for img_path in class_dir.glob("*.png"):
                self.samples.append((str(img_path), self.class_to_idx[class_name]))
        
        print(f"Loaded {len(self.samples)} samples from {len(self.classes)} classes")
    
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
        class_counts = Counter(labels)
        total = len(labels)
        class_weights = {cls: total / count for cls, count in class_counts.items()}
        return torch.DoubleTensor([class_weights[label] for label in labels])
    
    def get_class_weights(self):
        labels = [s[1] for s in self.samples]
        class_counts = Counter(labels)
        total = len(labels)
        weights = [total / (len(self.classes) * class_counts.get(i, 1)) for i in range(len(self.classes))]
        return torch.FloatTensor(weights)


class FastASLCNN(nn.Module):
    """Optimized CNN for fast training."""
    
    def __init__(self, num_classes=24):
        super().__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(2, 2), nn.Dropout2d(0.25),
            
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d(2, 2), nn.Dropout2d(0.25),
            
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.MaxPool2d(2, 2), nn.Dropout2d(0.25),
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 3 * 3, 512), nn.BatchNorm1d(512), nn.ReLU(True), nn.Dropout(0.5),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(True), nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
        self.classes = None
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        return self.classifier(self.features(x))


def get_transforms(train=True):
    if train:
        return transforms.Compose([
            transforms.Resize((28, 28)),
            transforms.RandomRotation(20),
            transforms.RandomAffine(0, translate=(0.15, 0.15), scale=(0.85, 1.15)),
            transforms.ColorJitter(0.3, 0.3, 0.2),
            transforms.RandomHorizontalFlip(p=0.3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    return transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


def train(train_dir, test_dir, epochs=100, batch_size=256, lr=0.002):
    """Train with maximum performance."""
    
    # Force GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = device.type == 'cuda'
    
    print("\n" + "="*60)
    print("FAST TRAINING - MAXIMUM PERFORMANCE")
    print("="*60)
    print(f"Device: {device}")
    print(f"Mixed Precision: {use_amp}")
    print(f"Batch Size: {batch_size}")
    print(f"Workers: 4")
    print(f"Epochs: {epochs}")
    
    # Load data
    train_dataset = ASLImageDataset(train_dir, get_transforms(True))
    test_dataset = ASLImageDataset(test_dir, get_transforms(False))
    
    classes = train_dataset.classes
    num_classes = len(classes)
    
    # Weighted sampler
    sampler = WeightedRandomSampler(
        train_dataset.get_sample_weights(),
        len(train_dataset),
        replacement=True
    )
    
    # Fast data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, sampler=sampler,
        num_workers=4, pin_memory=True, persistent_workers=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size,
        num_workers=4, pin_memory=True, persistent_workers=True
    )
    
    print(f"Train: {len(train_dataset)}, Test: {len(test_dataset)}")
    print(f"Classes: {num_classes}")
    
    # Model
    model = FastASLCNN(num_classes).to(device)
    model.classes = classes
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training setup
    criterion = nn.CrossEntropyLoss(weight=train_dataset.get_class_weights().to(device))
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr*10, epochs=epochs, steps_per_epoch=len(train_loader)
    )
    scaler = GradScaler() if use_amp else None
    
    print("\n" + "="*60)
    print("TRAINING")
    print("="*60)
    
    best_acc = 0
    start = time.time()
    
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", ncols=100)
        for images, labels in pbar:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)
            
            if use_amp:
                with autocast():
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            
            scheduler.step()
            
            train_loss += loss.item() * labels.size(0)
            _, pred = outputs.max(1)
            train_total += labels.size(0)
            train_correct += pred.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f"{train_loss/train_total:.3f}",
                'acc': f"{100*train_correct/train_total:.1f}%"
            })
        
        # Test
        model.eval()
        test_correct, test_total = 0, 0
        all_preds, all_labels = [], []
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                if use_amp:
                    with autocast():
                        outputs = model(images)
                else:
                    outputs = model(images)
                _, pred = outputs.max(1)
                test_total += labels.size(0)
                test_correct += pred.eq(labels).sum().item()
                all_preds.extend(pred.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        test_acc = 100 * test_correct / test_total
        train_acc = 100 * train_correct / train_total
        
        print(f"Epoch {epoch}: Train {train_acc:.1f}%, Test {test_acc:.1f}%")
        
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({'state_dict': model.state_dict(), 'classes': classes},
                      config.MODELS_DIR / "asl_cnn.pth")
            print(f"  * New best: {best_acc:.1f}%")
        
        # Checkpoints
        if epoch in [1, 5, 10, 20, 30, 50, 75, 100]:
            torch.save({'state_dict': model.state_dict(), 'classes': classes},
                      config.MODELS_DIR / f"asl_cnn_epoch{epoch}.pth")
            print(f"\n{'='*40}")
            print(f"CHECKPOINT EPOCH {epoch} - Test Acc: {test_acc:.1f}%")
            print(f"Time: {(time.time()-start)/60:.1f} min")
            print(classification_report(all_labels, all_preds, target_names=classes, digits=2))
            print(f"{'='*40}\n")
    
    print(f"\nDone! Best accuracy: {best_acc:.1f}%")
    print(f"Total time: {(time.time()-start)/60:.1f} minutes")
    print(f"Model saved: {config.MODELS_DIR / 'asl_cnn.pth'}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', required=True)
    parser.add_argument('--test', required=True)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.002)
    args = parser.parse_args()
    
    train(args.train, args.test, args.epochs, args.batch_size, args.lr)
