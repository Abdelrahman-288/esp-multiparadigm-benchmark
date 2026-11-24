"""1D Convolutional Neural Network for Representation B (Vibration FFT Spectra)."""
from typing import Optional
import torch
import torch.nn as nn

from src.continual.models.heads import LinearHead, CosineHead, NCMHead


class Conv1DNet(nn.Module):
    """Standard 1D-CNN for raw or band-reduced vibration frequency spectra."""

    def __init__(
        self,
        in_channels: int = 1,
        input_length: int = 256,
        latent_dim: int = 128,
        num_classes: int = 5,
        dropout: float = 0.1,
        head_type: str = "linear"
    ):
        super().__init__()
        self.in_channels = in_channels
        self.input_length = input_length
        self.latent_dim = latent_dim
        self.head_type = head_type

        self.features = nn.Sequential(
            # Block 1
            nn.Conv1d(in_channels, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            # Block 2
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            # Block 3
            nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1)
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.ReLU(inplace=True)
        )

        if head_type == "linear":
            self.head = LinearHead(latent_dim, num_classes)
        elif head_type == "cosine":
            self.head = CosineHead(latent_dim, num_classes)
        elif head_type == "ncm":
            self.head = NCMHead(latent_dim, num_classes)
        else:
            raise ValueError(f"Unknown head_type: {head_type}")

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure shape (batch_size, 1, input_length)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        feat_map = self.features(x)
        return self.fc(feat_map)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.extract_features(x)
        logits = self.head(features)
        if return_features:
            return logits, features
        return logits
