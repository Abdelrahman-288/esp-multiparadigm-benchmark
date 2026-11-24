"""Multilayer Perceptron (MLP) for Representation A (7 Tabular Vibration Indicators)."""
from typing import Optional
import torch
import torch.nn as nn

from src.continual.models.heads import LinearHead, CosineHead, NCMHead


class TabularMLP(nn.Module):
    """Standard 3-layer MLP for tabular vibration indicators."""

    def __init__(
        self,
        in_features: int = 7,
        hidden_dim: int = 64,
        latent_dim: int = 64,
        num_classes: int = 5,
        dropout: float = 0.1,
        head_type: str = "linear"
    ):
        super().__init__()
        self.in_features = in_features
        self.latent_dim = latent_dim
        self.head_type = head_type

        self.backbone = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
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
        """Extracts latent representation before classifier head."""
        return self.backbone(x)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.extract_features(x)
        logits = self.head(features)
        if return_features:
            return logits, features
        return logits
