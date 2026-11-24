"""Classifier heads: Linear, Cosine-Similarity, and Nearest Class Mean (NCM)."""
import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearHead(nn.Module):
    """Standard Linear Classifier Head."""

    def __init__(self, in_features: int, num_classes: int = 5, bias: bool = True):
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class CosineHead(nn.Module):
    """Cosine Similarity Head with learnable temperature scaling (LUCIR / Cosine CL).

    Normalizes both feature representations and class weight vectors to unit spheres,
    eliminating class imbalance bias driven by weight norm divergence.
    """

    def __init__(self, in_features: int, num_classes: int = 5, scale: float = 16.0):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.weight = nn.Parameter(torch.Tensor(num_classes, in_features))
        self.scale = scale
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # L2 normalize feature representations
        x_norm = F.normalize(x, p=2, dim=-1)
        # L2 normalize prototype weights
        w_norm = F.normalize(self.weight, p=2, dim=-1)
        # Scaled cosine logits
        logits = self.scale * F.linear(x_norm, w_norm)
        return logits


class NCMHead(nn.Module):
    """Nearest Class Mean (NCM) classifier head based on Euclidean distance to prototypes."""

    def __init__(self, in_features: int, num_classes: int = 5):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.register_buffer("class_means", torch.zeros(num_classes, in_features))
        self.register_buffer("class_counts", torch.zeros(num_classes, dtype=torch.long))

    def update_means(self, features: torch.Tensor, labels: torch.Tensor):
        """Updates stored class prototypes with new features."""
        for c in range(self.num_classes):
            mask = labels == c
            if mask.sum() > 0:
                c_feats = features[mask]
                current_count = self.class_counts[c].item()
                new_count = current_count + len(c_feats)
                # Running average update
                if current_count == 0:
                    self.class_means[c] = c_feats.mean(dim=0)
                else:
                    self.class_means[c] = (
                        self.class_means[c] * current_count + c_feats.sum(dim=0)
                    ) / new_count
                self.class_counts[c] = new_count

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute negative Euclidean distances to prototypes as logits
        # Shape: (batch_size, num_classes)
        # dist^2 = ||x - m||^2 = ||x||^2 - 2 x m^T + ||m||^2
        dist_sq = torch.cdist(x, self.class_means, p=2) ** 2
        return -dist_sq
