"""SCIL: Streaming Class-Incremental Learning under Drift, Imbalance and Unlabeled Data [Li et al., arXiv 2602.09681].

Paper URL: https://arxiv.org/pdf/2602.09681
Fidelity Label: INSPIRED-BY (PDF audit 2026-12-06: only replay is shared with the paper)
Adaptation: Adapts streaming concept drift detection via predictive entropy monitoring
and adaptive novelty buffer allocation for industrial ESP vibration streams.
"""
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.continual.methods.base import BaseCLStrategy
from src.continual.scenarios.class_incremental import StageData
from src.continual.methods.replay.buffers import ClassBalancedBuffer


class SCILStrategy(BaseCLStrategy):
    """SCIL Streaming Class-Incremental Strategy with drift & novelty tracking."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        buffer_size: int = 50,
        entropy_thresh: float = 1.2,
        criterion: nn.Module = nn.CrossEntropyLoss(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        seed: int = 42
    ):
        super().__init__(model, optimizer, criterion, device=device, fidelity_label="INSPIRED-BY")
        self.buffer_size = buffer_size
        self.entropy_thresh = entropy_thresh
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
                logits_curr = self.model(x_curr)

                # Predictive entropy monitoring: H(p) = - sum p log p
                probs = F.softmax(logits_curr, dim=-1)
                log_probs = F.log_softmax(logits_curr, dim=-1)
                entropy = -(probs * log_probs).sum(dim=-1)

                # Flag novel/drifted instances based on uncertainty threshold
                high_drift_mask = entropy > self.entropy_thresh

                loss = self.criterion(logits_curr, y_curr)

                # Interleave replay buffer
                if len(self.buffer) > 0:
                    bx, by = self.buffer.sample(len(y_curr))
                    bx, by = bx.to(self.device), by.to(self.device)
                    logits_buf = self.model(bx)
                    loss += self.criterion(logits_buf, by)

                loss.backward()
                self.optimizer.step()

                # Prioritize adding high-drift / novel samples to buffer
                if high_drift_mask.sum() > 0:
                    self.buffer.add_batch(x_curr[high_drift_mask], y_curr[high_drift_mask])
                else:
                    self.buffer.add_batch(x_curr, y_curr)

                epoch_loss += loss.item()
                total_batches += 1

            avg_loss = epoch_loss / max(1, total_batches)
            history["loss"].append(avg_loss)

        return history
