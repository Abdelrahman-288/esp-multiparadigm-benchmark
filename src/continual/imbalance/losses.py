"""Cost-sensitive and margin-aware loss functions for extreme class imbalance.

Strict rule: Class frequency weights n_c are recomputed stage-wise strictly from
training data available in the current stage without future look-ahead.
"""
from typing import Dict, List, Optional, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_class_weights(
    labels: np.ndarray,
    num_classes: int = 5,
    weight_type: str = "inverse",
    beta: float = 0.999
) -> torch.Tensor:
    """Computes stage-wise class weights without future look-ahead."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    weights = np.ones(num_classes, dtype=np.float32)

    present_mask = counts > 0
    if weight_type == "inverse":
        total_samples = counts.sum()
        num_present = present_mask.sum()
        weights[present_mask] = total_samples / (num_present * counts[present_mask])
    elif weight_type == "effective_number":
        # Cui et al., CVPR 2019: (1 - beta) / (1 - beta^n)
        eff_num = 1.0 - np.power(beta, counts[present_mask])
        weights[present_mask] = (1.0 - beta) / np.maximum(eff_num, 1e-8)
        # Normalize weights so mean is 1.0
        weights[present_mask] = weights[present_mask] / weights[present_mask].mean()
    elif weight_type == "none":
        weights.fill(1.0)
    else:
        raise ValueError(f"Unknown weight_type: {weight_type}")

    return torch.from_numpy(weights).float()


class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance [Lin et al., ICCV 2017]."""

    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)  # probability of true class
        focal_weight = (1.0 - pt) ** self.gamma

        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device)[targets]
            focal_weight = alpha_t * focal_weight

        return (focal_weight * ce_loss).mean()


class LDAMLoss(nn.Module):
    """Label-Distribution-Aware Margin (LDAM) Loss [Cao et al., NeurIPS 2019]."""

    def __init__(self, cls_num_list: List[int], max_m: float = 0.5, s: float = 30.0, weight: Optional[torch.Tensor] = None):
        super().__init__()
        cls_num = np.array(cls_num_list, dtype=np.float64)
        cls_num = np.maximum(cls_num, 1.0)
        m_list = 1.0 / np.sqrt(np.sqrt(cls_num))
        m_list = m_list * (max_m / np.max(m_list))
        self.m_list = torch.from_numpy(m_list).float()
        self.s = s
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        m_list = self.m_list.to(logits.device)
        batch_m = m_list[targets]

        # Subtract margin from true class logit
        index = torch.zeros_like(logits, dtype=torch.bool)
        index.scatter_(1, targets.unsqueeze(1), 1)

        logits_m = torch.where(index, logits - batch_m.unsqueeze(1), logits)
        w = self.weight.to(logits.device) if self.weight is not None else None
        return F.cross_entropy(self.s * logits_m, targets, weight=w)


class BalancedSoftmaxLoss(nn.Module):
    """Balanced Softmax / Logit Adjustment Loss [Ren et al., NeurIPS 2020]."""

    def __init__(self, cls_num_list: List[int]):
        super().__init__()
        cls_num = np.array(cls_num_list, dtype=np.float64)
        cls_num = np.maximum(cls_num, 1.0)
        prior = cls_num / cls_num.sum()
        self.log_prior = torch.from_numpy(np.log(prior)).float()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_prior = self.log_prior.to(logits.device)
        adjusted_logits = logits + log_prior.unsqueeze(0)
        return F.cross_entropy(adjusted_logits, targets)
