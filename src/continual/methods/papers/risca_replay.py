"""Continual Learning for Rotating Machinery Fault Diagnosis with Cross-Domain Variations [Risca et al., arXiv 2504.10151].

Paper URL: https://arxiv.org/abs/2504.10151
Fidelity Label: INSPIRED-BY (PDF audit 2026-12-06: only replay is shared with the paper)
Adaptation: Implements experience replay with cross-domain MMD (Maximum Mean Discrepancy)
feature alignment between incoming streams and stored replay memory.
"""
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.continual.methods.base import BaseCLStrategy
from src.continual.scenarios.class_incremental import StageData
from src.continual.methods.replay.buffers import ClassBalancedBuffer


def compute_rbf_mmd(x: torch.Tensor, y: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """Computes Maximum Mean Discrepancy (MMD) with Gaussian RBF kernel."""
    x_size = x.size(0)
    y_size = y.size(0)
    dim = x.size(1)

    xx = torch.cdist(x, x, p=2) ** 2
    yy = torch.cdist(y, y, p=2) ** 2
    xy = torch.cdist(x, y, p=2) ** 2

    gamma = 1.0 / (2.0 * (sigma ** 2) * dim + 1e-8)
    k_xx = torch.exp(-gamma * xx).mean()
    k_yy = torch.exp(-gamma * yy).mean()
    k_xy = torch.exp(-gamma * xy).mean()

    return k_xx + k_yy - 2.0 * k_xy


class RiscaReplayStrategy(BaseCLStrategy):
    """Risca et al. Replay with Domain Alignment (MMD)."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        buffer_size: int = 50,
        beta_mmd: float = 0.5,
        criterion: nn.Module = nn.CrossEntropyLoss(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        seed: int = 42
    ):
        super().__init__(model, optimizer, criterion, device=device, fidelity_label="INSPIRED-BY")
        self.buffer_size = buffer_size
        self.beta_mmd = beta_mmd
        self.buffer = ClassBalancedBuffer(max_size=buffer_size, seed=seed)

    def train_stage(
        self,
        stage: StageData,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 30
    ) -> Dict[str, Any]:
        self.model.train()
        self.seen_classes = stage.cumulative_classes
        self.current_stage = stage.stage_id

        history = {"loss": []}

        for epoch in range(epochs):
            epoch_loss = 0.0
            total_batches = 0

            for batch in train_loader:
                x_curr = batch["x"].to(self.device)
                y_curr = batch["y"].to(self.device)

                self.optimizer.zero_grad()
                logits_curr, feats_curr = self.model(x_curr, return_features=True)
                loss = self.criterion(logits_curr, y_curr)

                if len(self.buffer) > 0:
                    bx, by = self.buffer.sample(len(y_curr))
                    bx, by = bx.to(self.device), by.to(self.device)
                    logits_buf, feats_buf = self.model(bx, return_features=True)
                    loss_buf = self.criterion(logits_buf, by)
                    loss += loss_buf

                    # Cross-domain MMD alignment between current pump batch and buffer exemplars
                    loss_mmd = compute_rbf_mmd(feats_curr, feats_buf)
                    loss += self.beta_mmd * loss_mmd

                loss.backward()
                self.optimizer.step()

                self.buffer.add_batch(x_curr, y_curr)
                epoch_loss += loss.item()
                total_batches += 1

            avg_loss = epoch_loss / max(1, total_batches)
            history["loss"].append(avg_loss)

        return history
