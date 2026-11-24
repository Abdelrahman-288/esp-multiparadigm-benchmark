"""Post-hoc calibration, threshold adjustment, and temperature scaling."""
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling on validation logits to minimize ECE."""

    def __init__(self, init_temp: float = 1.0):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * init_temp)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature


def adjust_logits_by_prior(
    logits: np.ndarray,
    class_priors: np.ndarray,
    tau: float = 1.0
) -> np.ndarray:
    """Adjusts logits post-hoc using class prior distribution [Menon et al., ICLR 2021].

    logit_adjusted = logit - tau * log(prior)
    """
    priors = np.maximum(class_priors, 1e-8)
    priors = priors / priors.sum()
    log_priors = np.log(priors)
    return logits - tau * log_priors
