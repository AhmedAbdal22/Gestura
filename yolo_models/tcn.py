"""
ASL Recognition - Temporal Convolutional Network (TCN)
======================================================
TCN with dilated causal convolutions for temporal sign classification.

Architecture:
    Input (batch, seq_len, 177)
    → Temporal Blocks (dilations: 1, 2, 4, 8, 16)
    → Global Average Pooling
    → FC (256) → ReLU → Dropout
    → FC (num_classes)

Author: ASL Recognition System
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class CausalConv1d(nn.Module):
    """
    Causal convolution with proper padding.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1
    ):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=self.padding,
            dilation=dilation
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, channels, seq_len)
        """
        out = self.conv(x)
        # Remove extra padding
        if self.padding > 0:
            out = out[:, :, :-self.padding]
        return out


class TemporalBlock(nn.Module):
    """
    Single temporal block with residual connection.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.2
    ):
        super().__init__()
        
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation)
        
        self.norm1 = nn.BatchNorm1d(out_channels)
        self.norm2 = nn.BatchNorm1d(out_channels)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
        # Residual connection
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        
        self.relu = nn.ReLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, channels, seq_len)
        """
        residual = self.residual(x)
        
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.relu(out)
        out = self.dropout1(out)
        
        out = self.conv2(out)
        out = self.norm2(out)
        out = self.relu(out)
        out = self.dropout2(out)
        
        return self.relu(out + residual)


class TCN(nn.Module):
    """
    Temporal Convolutional Network for sequence classification.
    """
    
    def __init__(
        self,
        input_dim: int = 177,
        hidden_channels: int = 128,
        kernel_size: int = 3,
        num_layers: int = 5,
        num_classes: int = 24,
        dropout: float = 0.2
    ):
        """
        Initialize TCN.
        
        Args:
            input_dim: Feature dimension per timestep
            hidden_channels: Number of channels in TCN blocks
            kernel_size: Convolution kernel size
            num_layers: Number of temporal blocks
            num_classes: Number of output classes
            dropout: Dropout rate
        """
        super().__init__()
        
        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Temporal blocks with exponentially increasing dilation
        layers = []
        for i in range(num_layers):
            dilation = 2 ** i
            in_ch = hidden_channels
            out_ch = hidden_channels
            layers.append(
                TemporalBlock(in_ch, out_ch, kernel_size, dilation, dropout)
            )
        
        self.temporal_layers = nn.Sequential(*layers)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, seq_len, input_dim)
            
        Returns:
            Logits of shape (batch, num_classes)
        """
        # Project input
        x = self.input_proj(x)  # (batch, seq_len, hidden_channels)
        
        # Transpose for conv1d: (batch, channels, seq_len)
        x = x.transpose(1, 2)
        
        # Temporal convolutions
        x = self.temporal_layers(x)  # (batch, hidden_channels, seq_len)
        
        # Global average pooling
        x = x.mean(dim=2)  # (batch, hidden_channels)
        
        # Classification
        logits = self.classifier(x)  # (batch, num_classes)
        
        return logits


def create_model(
    input_dim: int = 177,
    num_classes: int = 24,
    hidden_channels: int = 128,
    kernel_size: int = 3,
    num_layers: int = 5,
    dropout: float = 0.2
) -> TCN:
    """
    Factory function to create TCN model.
    """
    return TCN(
        input_dim=input_dim,
        hidden_channels=hidden_channels,
        kernel_size=kernel_size,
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
