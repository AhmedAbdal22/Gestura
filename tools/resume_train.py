"""
Resume training from checkpoint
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

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from tools.train_simple import ASLDataset, FastCNN


def resume_train(data_dir, start_epoch=10, total_epochs=30, batch_size=64, img_size=64):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("\n" + "="*60)
    print("RESUMING TRAINING")
    print("="*60)
    print(f"Device: {device}")
    print(f"Starting from epoch: {start_epoch}")
    print(f"Total epochs: {total_epochs}")
    
    # Load checkpoint
    checkpoint_path = config.MODELS_DIR / "asl_cnn.pth"
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    classes = checkpoint['classes']
    img_size = checkpoint.get('img_size', 64)
    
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
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=4)
    
    # Load model
    model = FastCNN(len(classes), img_size).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.classes = classes
    print(f"Model loaded with {len(classes)} classes")
    
    # Training setup with lower LR for fine-tuning
    criterion = nn.CrossEntropyLoss(weight=full_dataset.get_class_weights().to(device))
    optimizer = optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs - start_epoch + 1)
    
    print("\n" + "="*60)
    print("TRAINING")
    print("="*60)
    
    best_acc = 0
    start = time.time()
    
    for epoch in range(start_epoch, total_epochs + 1):
        model.train()
        train_loss, correct, total = 0, 0, 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{total_epochs}", ncols=100)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item() * labels.size(0)
            _, pred = outputs.max(1)
            total += labels.size(0)
            correct += pred.eq(labels).sum().item()
            
            pbar.set_postfix(loss=f"{train_loss/total:.3f}", acc=f"{100*correct/total:.1f}%")
        
        scheduler.step()
        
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
        if epoch in [10, 15, 20, 25, 30]:
            torch.save({'state_dict': model.state_dict(), 'classes': classes, 'img_size': img_size},
                      config.MODELS_DIR / f"asl_cnn_epoch{epoch}.pth")
            print(f"  Checkpoint saved: epoch {epoch}")
    
    print(f"\nDone! Best: {best_acc:.1f}%, Time: {(time.time()-start)/60:.1f} min")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--start-epoch', type=int, default=10)
    p.add_argument('--total-epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=64)
    args = p.parse_args()
    resume_train(args.data, args.start_epoch, args.total_epochs, args.batch_size)
