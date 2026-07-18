"""
Robust ASL Classifier Training Script
Handles class imbalance, checkpointing, and comprehensive evaluation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import sys
import time
from tqdm import tqdm
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from src.asl_classifier import ASLClassifier


def load_data(train_path, test_path=None):
    """
    Load landmark data from CSV files.
    
    Args:
        train_path: Path to training CSV
        test_path: Path to test CSV (optional)
        
    Returns:
        tuple: (X_train, y_train, X_test, y_test, label_encoder)
    """
    print("\n" + "="*60)
    print("LOADING DATA")
    print("="*60)
    
    # Load training data
    train_df = pd.read_csv(train_path)
    print(f"Training data: {len(train_df)} samples")
    
    # Get feature columns
    feature_cols = [c for c in train_df.columns if c.startswith('lm_')]
    
    X_train = train_df[feature_cols].values.astype(np.float32)
    y_train_raw = train_df['label'].values
    
    # Create label encoder from training labels
    le = LabelEncoder()
    le.fit(y_train_raw)
    y_train = le.transform(y_train_raw)
    
    print(f"Classes: {list(le.classes_)}")
    print(f"Number of classes: {len(le.classes_)}")
    
    # Class distribution
    print("\nClass distribution (training):")
    class_counts = Counter(y_train_raw)
    for cls in sorted(class_counts.keys()):
        print(f"  {cls}: {class_counts[cls]}")
    
    # Load test data if provided
    if test_path and Path(test_path).exists():
        test_df = pd.read_csv(test_path)
        X_test = test_df[feature_cols].values.astype(np.float32)
        y_test_raw = test_df['label'].values
        y_test = le.transform(y_test_raw)
        print(f"\nTest data: {len(test_df)} samples")
    else:
        # Split training data
        X_train, X_test, y_train, y_test = train_test_split(
            X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
        )
        print(f"\nSplit training data: {len(X_train)} train, {len(X_test)} val")
    
    return X_train, y_train, X_test, y_test, le


def create_weighted_sampler(y_train):
    """
    Create a weighted sampler to handle class imbalance.
    
    Args:
        y_train: Training labels
        
    Returns:
        WeightedRandomSampler
    """
    class_counts = Counter(y_train)
    num_samples = len(y_train)
    
    # Calculate weights (inverse frequency)
    class_weights = {cls: num_samples / count for cls, count in class_counts.items()}
    
    # Sample weights
    sample_weights = [class_weights[label] for label in y_train]
    sample_weights = torch.DoubleTensor(sample_weights)
    
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    print("\nClass balancing enabled:")
    print(f"  Min class weight: {min(class_weights.values()):.2f}")
    print(f"  Max class weight: {max(class_weights.values()):.2f}")
    
    return sampler


def create_class_weights(y_train, num_classes, device):
    """
    Create class weights for loss function.
    
    Args:
        y_train: Training labels
        num_classes: Number of classes
        device: torch device
        
    Returns:
        Tensor of class weights
    """
    class_counts = Counter(y_train)
    total = len(y_train)
    
    weights = []
    for i in range(num_classes):
        count = class_counts.get(i, 1)
        # Inverse frequency with smoothing
        weight = total / (num_classes * count)
        weights.append(weight)
    
    weights = torch.FloatTensor(weights).to(device)
    
    # Normalize
    weights = weights / weights.sum() * num_classes
    
    return weights


def evaluate_model(model, data_loader, criterion, device, label_encoder=None, detailed=False):
    """
    Evaluate model on a dataset.
    
    Args:
        model: The model to evaluate
        data_loader: DataLoader for evaluation
        criterion: Loss function
        device: torch device
        label_encoder: LabelEncoder for class names
        detailed: If True, print detailed report
        
    Returns:
        dict with loss, accuracy, predictions
    """
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            
            total_loss += loss.item() * y_batch.size(0)
            _, predicted = outputs.max(1)
            total += y_batch.size(0)
            correct += predicted.eq(y_batch).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())
    
    accuracy = 100 * correct / total
    avg_loss = total_loss / total
    
    result = {
        'loss': avg_loss,
        'accuracy': accuracy,
        'predictions': np.array(all_preds),
        'labels': np.array(all_labels)
    }
    
    if detailed and label_encoder is not None:
        print("\n" + "="*60)
        print("CLASSIFICATION REPORT")
        print("="*60)
        print(classification_report(
            all_labels, all_preds,
            target_names=label_encoder.classes_,
            digits=3
        ))
    
    return result


def train_model(X_train, y_train, X_test, y_test, label_encoder,
                epochs=50, checkpoint_epochs=[1, 10, 50], lr=0.001):
    """
    Train the ASL classifier with checkpointing.
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test/validation data
        label_encoder: LabelEncoder for classes
        epochs: Total epochs
        checkpoint_epochs: Epochs to save and evaluate
        lr: Learning rate
        
    Returns:
        Trained model
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_classes = len(label_encoder.classes_)
    
    print("\n" + "="*60)
    print("TRAINING CONFIGURATION")
    print("="*60)
    print(f"Device: {device}")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Classes: {num_classes}")
    print(f"Epochs: {epochs}")
    print(f"Checkpoints: {checkpoint_epochs}")
    print(f"Learning rate: {lr}")
    
    # Create data loaders with weighted sampling for class balance
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.LongTensor(y_train)
    )
    test_dataset = TensorDataset(
        torch.FloatTensor(X_test),
        torch.LongTensor(y_test)
    )
    
    # Weighted sampler for class imbalance
    sampler = create_weighted_sampler(y_train)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.BATCH_SIZE,
        sampler=sampler
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE
    )
    
    # Initialize model
    model = ASLClassifier(num_classes=num_classes)
    model.classes = list(label_encoder.classes_)
    model = model.to(device)
    
    # Class weights for loss
    class_weights = create_class_weights(y_train, num_classes, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    print("\n" + "="*60)
    print("TRAINING STARTED")
    print("="*60)
    
    best_acc = 0
    start_time = time.time()
    
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", ncols=100)
        for X_batch, y_batch in pbar:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item() * y_batch.size(0)
            _, predicted = outputs.max(1)
            train_total += y_batch.size(0)
            train_correct += predicted.eq(y_batch).sum().item()
            
            pbar.set_postfix({
                'loss': f"{train_loss/train_total:.4f}",
                'acc': f"{100*train_correct/train_total:.1f}%"
            })
        
        scheduler.step()
        train_acc = 100 * train_correct / train_total
        
        # Evaluate on test set
        test_result = evaluate_model(model, test_loader, criterion, device)
        test_acc = test_result['accuracy']
        
        print(f"Epoch {epoch}: Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%, LR: {scheduler.get_last_lr()[0]:.6f}")
        
        # Save best model
        if test_acc > best_acc:
            best_acc = test_acc
            best_state = model.state_dict().copy()
        
        # Checkpoint evaluation
        if epoch in checkpoint_epochs:
            print("\n" + "="*60)
            print(f"CHECKPOINT - EPOCH {epoch}")
            print("="*60)
            
            # Save checkpoint
            checkpoint_path = config.MODELS_DIR / f"asl_classifier_epoch{epoch}.pth"
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Model saved: {checkpoint_path}")
            
            # Detailed evaluation
            evaluate_model(model, test_loader, criterion, device, 
                          label_encoder, detailed=True)
            
            elapsed = time.time() - start_time
            print(f"Time elapsed: {elapsed/60:.1f} minutes")
            print("="*60 + "\n")
    
    # Save final best model
    model.load_state_dict(best_state)
    final_path = config.MODELS_DIR / "asl_classifier.pth"
    torch.save(model.state_dict(), final_path)
    print(f"\nBest model saved: {final_path}")
    print(f"Best test accuracy: {best_acc:.2f}%")
    
    # Final evaluation
    print("\n" + "="*60)
    print("FINAL EVALUATION")
    print("="*60)
    evaluate_model(model, test_loader, criterion, device, label_encoder, detailed=True)
    
    total_time = time.time() - start_time
    print(f"\nTotal training time: {total_time/60:.1f} minutes")
    
    return model


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train ASL Classifier')
    parser.add_argument('--train', type=str, required=True,
                       help='Path to training landmarks CSV')
    parser.add_argument('--test', type=str, default=None,
                       help='Path to test landmarks CSV')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--checkpoints', type=str, default='1,10,50',
                       help='Comma-separated epochs for checkpoints')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    
    args = parser.parse_args()
    
    checkpoint_epochs = [int(x) for x in args.checkpoints.split(',')]
    
    # Load data
    X_train, y_train, X_test, y_test, le = load_data(args.train, args.test)
    
    # Update config with actual classes
    config.ASL_CLASSES = list(le.classes_)
    config.NUM_CLASSES = len(le.classes_)
    
    # Train
    model = train_model(
        X_train, y_train, X_test, y_test, le,
        epochs=args.epochs,
        checkpoint_epochs=checkpoint_epochs,
        lr=args.lr
    )
    
    print("\nTraining complete!")


if __name__ == "__main__":
    main()
