"""
Model Training Script
Train the ASL classifier on collected landmark data.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import sys
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from src.asl_classifier import ASLClassifier


def load_data(data_path=None):
    """
    Load landmark data from CSV file(s).
    
    Args:
        data_path: Path to CSV or directory containing CSVs
        
    Returns:
        tuple: (X, y) numpy arrays
    """
    if data_path is None:
        data_path = config.LANDMARKS_DIR
    
    data_path = Path(data_path)
    
    # Load single file or all CSVs in directory
    if data_path.is_file():
        df = pd.read_csv(data_path)
    else:
        csv_files = list(data_path.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {data_path}")
        
        dfs = [pd.read_csv(f) for f in csv_files]
        df = pd.concat(dfs, ignore_index=True)
        print(f"Loaded {len(csv_files)} CSV files")
    
    # Extract features and labels
    feature_cols = [c for c in df.columns if c.startswith('lm_')]
    X = df[feature_cols].values.astype(np.float32)
    y = df['label'].values
    
    print(f"Data loaded: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Classes: {np.unique(y)}")
    
    return X, y


def prepare_data(X, y, test_size=None):
    """
    Prepare data for training.
    
    Args:
        X: Feature array
        y: Label array
        test_size: Fraction for validation (default from config)
        
    Returns:
        tuple: (train_loader, val_loader, label_encoder)
    """
    test_size = test_size or (1 - config.TRAIN_SPLIT)
    
    # Encode labels
    le = LabelEncoder()
    le.classes_ = np.array(config.ASL_CLASSES)
    y_encoded = le.transform(y)
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_encoded, test_size=test_size, stratify=y_encoded, random_state=42
    )
    
    print(f"Train: {len(X_train)}, Validation: {len(X_val)}")
    
    # Create DataLoaders
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train), 
        torch.LongTensor(y_train)
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val), 
        torch.LongTensor(y_val)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE)
    
    return train_loader, val_loader, le


def train_model(train_loader, val_loader, epochs=None, lr=None, device=None):
    """
    Train the ASL classifier.
    
    Args:
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        epochs: Number of training epochs
        lr: Learning rate
        device: torch device
        
    Returns:
        trained model
    """
    epochs = epochs or config.EPOCHS
    lr = lr or config.LEARNING_RATE
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\nTraining on: {device}")
    
    # Initialize model
    model = ASLClassifier()
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    best_val_acc = 0
    best_model_state = None
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for X_batch, y_batch in pbar:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += y_batch.size(0)
            train_correct += predicted.eq(y_batch).sum().item()
            
            pbar.set_postfix({
                'loss': f"{train_loss/train_total:.4f}",
                'acc': f"{100*train_correct/train_total:.1f}%"
            })
        
        train_acc = 100 * train_correct / train_total
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += y_batch.size(0)
                val_correct += predicted.eq(y_batch).sum().item()
        
        val_acc = 100 * val_correct / val_total
        scheduler.step(val_loss)
        
        print(f"Epoch {epoch+1}: Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            print(f"  New best model! Val Acc: {val_acc:.2f}%")
    
    # Load best model
    model.load_state_dict(best_model_state)
    model.save()
    
    print(f"\nTraining complete! Best Val Acc: {best_val_acc:.2f}%")
    
    return model


def main():
    """Main training script."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train ASL Classifier')
    parser.add_argument('--data', type=str, default=None,
                       help='Path to data CSV or directory')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=None,
                       help='Learning rate')
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("ASL Classifier Training")
    print("=" * 50)
    
    # Load data
    X, y = load_data(args.data)
    
    # Prepare data
    train_loader, val_loader, le = prepare_data(X, y)
    
    # Train
    model = train_model(train_loader, val_loader, args.epochs, args.lr)
    
    print("\nDone!")


if __name__ == "__main__":
    main()
