"""
CNN-based ASL Classifier
For 28x28 image datasets (like Sign Language MNIST).
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import classification_report
from collections import Counter
import sys
from tqdm import tqdm
import time

sys.path.insert(0, str(Path(__file__).parent.parent))

import config


class ASLImageDataset(Dataset):
    """Dataset for ASL images organized in class folders."""
    
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        
        # Get all class directories
        self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        # Collect all image paths
        self.samples = []
        for class_name in self.classes:
            class_dir = self.root_dir / class_name
            for img_path in class_dir.glob("*.jpg"):
                self.samples.append((img_path, self.class_to_idx[class_name]))
            for img_path in class_dir.glob("*.png"):
                self.samples.append((img_path, self.class_to_idx[class_name]))
        
        print(f"Loaded {len(self.samples)} samples from {len(self.classes)} classes")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_weights(self):
        """Calculate class weights for imbalanced data."""
        labels = [s[1] for s in self.samples]
        class_counts = Counter(labels)
        total = len(labels)
        
        weights = []
        for i in range(len(self.classes)):
            count = class_counts.get(i, 1)
            weights.append(total / (len(self.classes) * count))
        
        return torch.FloatTensor(weights)
    
    def get_sample_weights(self):
        """Calculate per-sample weights for WeightedRandomSampler."""
        labels = [s[1] for s in self.samples]
        class_counts = Counter(labels)
        total = len(labels)
        
        class_weights = {cls: total / count for cls, count in class_counts.items()}
        sample_weights = [class_weights[label] for label in labels]
        
        return torch.DoubleTensor(sample_weights)


class ASLCNN(nn.Module):
    """
    CNN model for 28x28 ASL image classification.
    Architecture optimized for small images.
    """
    
    def __init__(self, num_classes=24, dropout=0.3):
        super(ASLCNN, self).__init__()
        
        self.features = nn.Sequential(
            # Block 1: 28x28 -> 14x14
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout),
            
            # Block 2: 14x14 -> 7x7
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout),
            
            # Block 3: 7x7 -> 3x3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout),
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
        
        self.classes = None  # Set after training
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
    
    def predict(self, image_tensor):
        """Predict class for a single image tensor."""
        self.eval()
        with torch.no_grad():
            if image_tensor.dim() == 3:
                image_tensor = image_tensor.unsqueeze(0)
            
            logits = self.forward(image_tensor)
            probs = torch.softmax(logits, dim=1)
            confidence, predicted_idx = torch.max(probs, dim=1)
            
            if self.classes:
                predicted_class = self.classes[predicted_idx.item()]
            else:
                predicted_class = str(predicted_idx.item())
            
            return predicted_class, confidence.item()
    
    def save(self, path):
        """Save model with class information."""
        torch.save({
            'state_dict': self.state_dict(),
            'classes': self.classes
        }, path)
        print(f"Model saved: {path}")
    
    @classmethod
    def load(cls, path, num_classes=24, device='cpu'):
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=device)
        model = cls(num_classes=num_classes)
        model.load_state_dict(checkpoint['state_dict'])
        model.classes = checkpoint.get('classes')
        model.eval()
        print(f"Model loaded: {path}")
        return model


def get_transforms(train=True):
    """Get data augmentation transforms."""
    if train:
        return transforms.Compose([
            transforms.Resize((28, 28)),
            transforms.RandomRotation(15),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def train_model(train_dir, test_dir=None, epochs=50, checkpoint_epochs=[1, 10, 50], lr=0.001, batch_size=64):
    """
    Train the CNN model.
    
    Args:
        train_dir: Directory with training images
        test_dir: Directory with test images (optional, will split train if None)
        epochs: Number of training epochs
        checkpoint_epochs: Epochs to evaluate and save checkpoints
        lr: Learning rate
        batch_size: Batch size
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("\n" + "="*60)
    print("CNN TRAINING CONFIGURATION")
    print("="*60)
    print(f"Device: {device}")
    print(f"Epochs: {epochs}")
    print(f"Learning rate: {lr}")
    print(f"Batch size: {batch_size}")
    print(f"Checkpoints: {checkpoint_epochs}")
    
    # Create datasets
    train_dataset = ASLImageDataset(train_dir, transform=get_transforms(train=True))
    
    if test_dir:
        test_dataset = ASLImageDataset(test_dir, transform=get_transforms(train=False))
    else:
        # Split training data
        from torch.utils.data import random_split
        train_size = int(0.8 * len(train_dataset))
        test_size = len(train_dataset) - train_size
        train_dataset, test_dataset = random_split(train_dataset, [train_size, test_size])
        # test_dataset needs its own transform
        test_dataset.dataset.transform = get_transforms(train=False)
    
    print(f"\nTraining samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # Get class info from original dataset
    if hasattr(train_dataset, 'classes'):
        classes = train_dataset.classes
        class_weights = train_dataset.get_class_weights()
        sample_weights = train_dataset.get_sample_weights()
    else:
        classes = train_dataset.dataset.classes
        class_weights = train_dataset.dataset.get_class_weights()
        # Need to recalculate sample weights for subset
        sample_weights = torch.DoubleTensor([train_dataset.dataset.get_sample_weights()[i] for i in train_dataset.indices])
    
    print(f"Classes: {classes}")
    num_classes = len(classes)
    
    # Weighted sampler for class balance
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Create model
    model = ASLCNN(num_classes=num_classes, dropout=0.3)
    model.classes = classes
    model = model.to(device)
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss with class weights
    class_weights = class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Optimizer and scheduler
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # Training loop
    print("\n" + "="*60)
    print("TRAINING STARTED")
    print("="*60)
    
    best_acc = 0
    best_state = None
    start_time = time.time()
    
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", ncols=100)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item() * labels.size(0)
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f"{train_loss/train_total:.4f}",
                'acc': f"{100*train_correct/train_total:.1f}%"
            })
        
        scheduler.step()
        train_acc = 100 * train_correct / train_total
        
        # Evaluate
        model.eval()
        test_correct = 0
        test_total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = outputs.max(1)
                test_total += labels.size(0)
                test_correct += predicted.eq(labels).sum().item()
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        test_acc = 100 * test_correct / test_total
        
        print(f"Epoch {epoch}: Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%")
        
        # Save best
        if test_acc > best_acc:
            best_acc = test_acc
            best_state = model.state_dict().copy()
        
        # Checkpoint
        if epoch in checkpoint_epochs:
            print("\n" + "="*60)
            print(f"CHECKPOINT - EPOCH {epoch}")
            print("="*60)
            
            # Save checkpoint
            checkpoint_path = config.MODELS_DIR / f"asl_cnn_epoch{epoch}.pth"
            torch.save({
                'state_dict': model.state_dict(),
                'classes': classes
            }, checkpoint_path)
            print(f"Saved: {checkpoint_path}")
            
            # Classification report
            print("\nClassification Report:")
            print(classification_report(all_labels, all_preds, target_names=classes, digits=3))
            
            elapsed = time.time() - start_time
            print(f"Time elapsed: {elapsed/60:.1f} minutes")
            print("="*60 + "\n")
    
    # Save best model
    model.load_state_dict(best_state)
    final_path = config.MODELS_DIR / "asl_cnn.pth"
    model.save(final_path)
    
    print(f"\nBest test accuracy: {best_acc:.2f}%")
    print(f"Total time: {(time.time() - start_time)/60:.1f} minutes")
    
    return model


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train CNN ASL Classifier')
    parser.add_argument('--train', type=str, required=True, help='Training data directory')
    parser.add_argument('--test', type=str, default=None, help='Test data directory')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--checkpoints', type=str, default='1,10,50', help='Checkpoint epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
    
    args = parser.parse_args()
    
    checkpoint_epochs = [int(x) for x in args.checkpoints.split(',')]
    
    train_model(
        args.train,
        args.test,
        epochs=args.epochs,
        checkpoint_epochs=checkpoint_epochs,
        lr=args.lr,
        batch_size=args.batch_size
    )


if __name__ == "__main__":
    main()
