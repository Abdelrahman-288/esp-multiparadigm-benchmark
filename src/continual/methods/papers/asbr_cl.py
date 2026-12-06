"""ASBR-CL: Stage-Aware Balanced Replay for Memory-Limited Continual Fault Diagnosis [Li & Zhu, preprints.org 202606.1071, 2026].

Paper URL: https://www.preprints.org/manuscript/202606.1071 (preprint, not peer-reviewed)
Fidelity Label: ADAPTED (PDF audit 2026-12-06, docs/papers/pdf_audit_2026-12-06.md)
Matches the paper's A2 path (class-incremental, no validation checkpoint): per-class memory quota and a 0.5 old/new
balance at stage 1. Differs: old/new balance uses a loss weight lambda_k = k / (k + 1) (not in the paper, which uses a
fixed 0.5 sampling ratio and no extra loss term), and exemplars are random per class, not random-boundary-diversity.
"""
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.continual.methods.base import BaseCLStrategy
from src.continual.scenarios.class_incremental import StageData
from src.continual.methods.replay.buffers import ClassBalancedBuffer


class ASBRCLStrategy(BaseCLStrategy):
    """Stage-Aware Balanced Replay (ASBR-CL) Strategy."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        buffer_size: int = 50,
        criterion: nn.Module = nn.CrossEntropyLoss(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        seed: int = 42
    ):
        super().__init__(model, optimizer, criterion, device=device, fidelity_label="ADAPTED")
        self.buffer_size = buffer_size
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

        # Stage-aware loss weighting lambda_k: increases as more tasks accumulate
        # lambda_k in [0, 1): stage 0 -> 0.0, stage 1 -> 0.5, stage 2 -> 0.67
        k = stage.stage_id
        lambda_k = k / (k + 1.0) if k > 0 else 0.0

        history = {"loss": []}

        for epoch in range(epochs):
            epoch_loss = 0.0
            total_batches = 0

            for batch in train_loader:
                x_curr = batch["x"].to(self.device)
                y_curr = batch["y"].to(self.device)

                self.optimizer.zero_grad()
                logits_curr = self.model(x_curr)
                loss_curr = self.criterion(logits_curr, y_curr)

                if len(self.buffer) > 0 and lambda_k > 0:
                    bx, by = self.buffer.sample(len(y_curr))
                    bx, by = bx.to(self.device), by.to(self.device)
                    logits_buf = self.model(bx)
                    loss_buf = self.criterion(logits_buf, by)

                    # Stage-aware balanced combination
                    loss = (1.0 - lambda_k) * loss_curr + lambda_k * loss_buf
                else:
                    loss = loss_curr

                loss.backward()
                self.optimizer.step()

                # Add to diversity-managed buffer
                self.buffer.add_batch(x_curr, y_curr)

                epoch_loss += loss.item()
                total_batches += 1

            avg_loss = epoch_loss / max(1, total_batches)
            history["loss"].append(avg_loss)

        return history
