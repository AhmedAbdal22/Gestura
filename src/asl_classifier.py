"""
ASL Classifier Module
MLP neural network for classifying hand landmarks into ASL letters.
"""

import torch
import torch.nn as nn
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import config


class ASLClassifier(nn.Module):
    """
    Multi-layer perceptron for ASL letter classification.
    Input: 63 features (21 landmarks × 3 coords)
    Output: 29 classes (A-Z + space, del, nothing)
    """
    
    def __init__(self, input_size=None, hidden_layers=None, num_classes=None, dropout=None):
        super(ASLClassifier, self).__init__()
        
        input_size = input_size or config.NUM_FEATURES
        hidden_layers = hidden_layers or config.HIDDEN_LAYERS
        num_classes = num_classes or config.NUM_CLASSES
        dropout = dropout or config.DROPOUT_RATE
        
        # Build layers dynamically
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_layers:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, num_classes))
        
        self.network = nn.Sequential(*layers)
        self.classes = config.ASL_CLASSES
        
        print(f"ASLClassifier initialized: {input_size} -> {hidden_layers} -> {num_classes}")
    
    def forward(self, x):
        """Forward pass through the network."""
        return self.network(x)
    
    def predict(self, landmarks):
        """
        Predict ASL letter from landmarks.
        
        Args:
            landmarks: numpy array of shape (63,) or (batch, 63)
            
        Returns:
            tuple: (predicted_letter, confidence, all_probabilities)
        """
        self.eval()
        
        # Ensure correct shape
        if isinstance(landmarks, np.ndarray):
            landmarks = torch.FloatTensor(landmarks)
        
        if landmarks.dim() == 1:
            landmarks = landmarks.unsqueeze(0)
        
        with torch.no_grad():
            logits = self.forward(landmarks)
            probs = torch.softmax(logits, dim=1)
            confidence, predicted_idx = torch.max(probs, dim=1)
            
            predicted_letter = self.classes[predicted_idx.item()]
            
        return predicted_letter, confidence.item(), probs.numpy().squeeze()
    
    def predict_top_k(self, landmarks, k=3):
        """
        Get top-k predictions with confidences.
        
        Args:
            landmarks: numpy array of shape (63,)
            k: number of top predictions
            
        Returns:
            list of tuples: [(letter, confidence), ...]
        """
        self.eval()
        
        if isinstance(landmarks, np.ndarray):
            landmarks = torch.FloatTensor(landmarks)
        
        if landmarks.dim() == 1:
            landmarks = landmarks.unsqueeze(0)
        
        with torch.no_grad():
            logits = self.forward(landmarks)
            probs = torch.softmax(logits, dim=1)
            top_probs, top_indices = torch.topk(probs, k, dim=1)
            
            results = []
            for prob, idx in zip(top_probs[0], top_indices[0]):
                results.append((self.classes[idx.item()], prob.item()))
            
        return results
    
    def save(self, path=None):
        """Save model weights."""
        path = path or config.MODEL_PATH
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)
        print(f"Model saved to: {path}")
    
    @classmethod
    def load(cls, path=None):
        """Load model from weights file."""
        path = path or config.MODEL_PATH
        model = cls()
        model.load_state_dict(torch.load(path, map_location='cpu'))
        model.eval()
        print(f"Model loaded from: {path}")
        return model


class ASLPredictor:
    """
    High-level predictor class for real-time ASL recognition.
    Includes prediction smoothing and confidence thresholding.
    """
    
    def __init__(self, model_path=None, confidence_threshold=None, smoothing_window=None):
        """
        Initialize the predictor.
        
        Args:
            model_path: Path to trained model weights
            confidence_threshold: Minimum confidence to accept prediction
            smoothing_window: Number of frames to average predictions over
        """
        self.model = ASLClassifier.load(model_path or config.MODEL_PATH)
        self.confidence_threshold = confidence_threshold or config.CONFIDENCE_THRESHOLD
        self.smoothing_window = smoothing_window or config.PREDICTION_SMOOTHING
        
        # Prediction history for smoothing
        self.prediction_history = []
    
    def predict(self, landmarks):
        """
        Predict ASL letter with smoothing and thresholding.
        
        Args:
            landmarks: numpy array of 63 features
            
        Returns:
            tuple: (letter, confidence) or (None, 0) if below threshold
        """
        if landmarks is None:
            self.prediction_history.clear()
            return None, 0.0
        
        letter, confidence, probs = self.model.predict(landmarks)
        
        # Add to history
        self.prediction_history.append((letter, confidence))
        
        # Keep only recent predictions
        if len(self.prediction_history) > self.smoothing_window:
            self.prediction_history.pop(0)
        
        # Smooth predictions (majority vote)
        if len(self.prediction_history) >= self.smoothing_window:
            letters = [p[0] for p in self.prediction_history]
            most_common = max(set(letters), key=letters.count)
            avg_confidence = np.mean([p[1] for p in self.prediction_history if p[0] == most_common])
            
            if avg_confidence >= self.confidence_threshold:
                return most_common, avg_confidence
        
        # Not enough confidence or history
        if confidence >= self.confidence_threshold:
            return letter, confidence
        
        return None, confidence
    
    def reset(self):
        """Clear prediction history."""
        self.prediction_history.clear()


def test_classifier():
    """Test the classifier with random input."""
    print("Testing ASLClassifier...")
    
    model = ASLClassifier()
    print(f"\nModel architecture:\n{model}")
    
    # Test with random input
    random_landmarks = np.random.randn(63).astype(np.float32)
    letter, confidence, probs = model.predict(random_landmarks)
    
    print(f"\nRandom input prediction:")
    print(f"  Letter: {letter}")
    print(f"  Confidence: {confidence:.4f}")
    
    # Top-3 predictions
    top3 = model.predict_top_k(random_landmarks, k=3)
    print(f"\nTop 3 predictions:")
    for letter, conf in top3:
        print(f"  {letter}: {conf:.4f}")
    
    print("\nClassifier test complete!")


if __name__ == "__main__":
    test_classifier()
