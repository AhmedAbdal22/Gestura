"""
ASL Recognition - LSTM with Attention Model
============================================
Bidirectional LSTM with Self-Attention for temporal sign classification.

Architecture:
    Input (batch, seq_len, 177)
    → BiLSTM (256 hidden, 2 layers)
    → Self-Attention
    → FC (512) → ReLU → Dropout
    → FC (num_classes)

Author: ASL Recognition System
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class SelfAttention(nn.Module):
    """
    Self-Attention mechanism for sequence data.
    """
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, lstm_output: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply self-attention.
        
        Args:
            lstm_output: (batch, seq_len, hidden_dim)
            
        Returns:
            Tuple of (context_vector, attention_weights)
        """
        # attention_scores: (batch, seq_len, 1)
        attention_scores = self.attention(lstm_output)
        
        # attention_weights: (batch, seq_len, 1)
        attention_weights = F.softmax(attention_scores, dim=1)
        
        # context_vector: (batch, hidden_dim)
        context_vector = torch.sum(attention_weights * lstm_output, dim=1)
        
        return context_vector, attention_weights.squeeze(-1)


class LSTMAttention(nn.Module):
    """
    Bidirectional LSTM with Self-Attention for sequence classification.
    """
    
    def __init__(
        self,
        input_dim: int = 177,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 24,
        dropout: float = 0.3,
        bidirectional: bool = True
    ):
        """
        Initialize model.
        
        Args:
            input_dim: Feature dimension per timestep
            hidden_dim: LSTM hidden dimension
            num_layers: Number of LSTM layers
            num_classes: Number of output classes
            dropout: Dropout rate
            bidirectional: Use bidirectional LSTM
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        
        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Self-Attention
        lstm_output_dim = hidden_dim * self.num_directions
        self.attention = SelfAttention(lstm_output_dim)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(lstm_output_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights."""
        for name, param in self.named_parameters():
            if 'weight' in name:
                if 'lstm' in name:
                    nn.init.orthogonal_(param)
                elif len(param.shape) >= 2:
                    nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, seq_len, input_dim)
            
        Returns:
            Logits of shape (batch, num_classes)
        """
        batch_size = x.size(0)
        
        # Input projection
        x = self.input_proj(x)  # (batch, seq_len, hidden_dim)
        
        # LSTM
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden_dim * num_directions)
        
        # Self-Attention
        context, attention_weights = self.attention(lstm_out)  # (batch, hidden_dim * num_directions)
        
        # Classification
        logits = self.classifier(context)  # (batch, num_classes)
        
        return logits
    
    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Get attention weights for visualization."""
        x = self.input_proj(x)
        lstm_out, _ = self.lstm(x)
        _, attention_weights = self.attention(lstm_out)
        return attention_weights


def create_model(
    input_dim: int = 177,
    num_classes: int = 24,
    hidden_dim: int = 256,
    num_layers: int = 2,
    dropout: float = 0.3
) -> LSTMAttention:
    """
    Factory function to create LSTM model.
    """
    return LSTMAttention(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_classes=num_classes,
        dropout=dropout
    )


if __name__ == "__main__":
    # Test model
    model = create_model()
    print(model)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Test forward pass
    batch_size = 32
    seq_len = 30
    input_dim = 177
    
    x = torch.randn(batch_size, seq_len, input_dim)
    output = model(x)
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {output.shape}")
