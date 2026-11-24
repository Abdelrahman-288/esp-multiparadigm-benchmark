"""Averaged Gradient Episodic Memory (A-GEM) [Chaudhry et al., ICLR 2019].

Projects gradients to prevent increasing loss on past task memory.
"""
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.continual.methods.base import BaseCLStrategy
from src.continual.scenarios.class_incremental import StageData
from src.continual.methods.replay.buffers import ReservoirBuffer


class AGEMStrategy(BaseCLStrategy):
    """Averaged Gradient Episodic Memory."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        buffer_size: int = 50,
        criterion: nn.Module = nn.CrossEntropyLoss(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        seed: int = 42
    ):
        super().__init__(model, optimizer, criterion, device=device, fidelity_label="FAITHFUL")
        self.buffer = ReservoirBuffer(max_size=buffer_size, seed=seed)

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

                # Compute reference gradient on buffer if available
                ref_grad = None
                if len(self.buffer) > 0:
                    self.optimizer.zero_grad()
                    bx, by = self.buffer.sample(len(y_curr))
                    bx, by = bx.to(self.device), by.to(self.device)
                    ref_logits = self.model(bx)
                    ref_loss = self.criterion(ref_logits, by)
                    ref_loss.backward()

                    ref_grad = [
                        p.grad.clone().detach() if p.grad is not None else torch.zeros_like(p)
                        for p in self.model.parameters()
                    ]

                # Compute current batch gradient
                self.optimizer.zero_grad()
                logits = self.model(x_curr)
                loss = self.criterion(logits, y_curr)
                loss.backward()

                # Gradient projection if angle is negative
                if ref_grad is not None:
                    curr_grad = [
                        p.grad if p.grad is not None else torch.zeros_like(p)
                        for p in self.model.parameters()
                    ]
                    # Flatten inner products
                    dot_product = sum(torch.sum(cg * rg) for cg, rg in zip(curr_grad, ref_grad))
                    ref_norm_sq = sum(torch.sum(rg * rg) for rg in ref_grad) + 1e-12

                    if dot_product < 0:
                        proj_factor = dot_product / ref_norm_sq
                        for p, rg in zip(self.model.parameters(), ref_grad):
                            if p.grad is not None:
                                p.grad.sub_(proj_factor * rg)

                self.optimizer.step()
                self.buffer.add_batch(x_curr, y_curr)

                epoch_loss += loss.item()
                total_batches += 1

            avg_loss = epoch_loss / max(1, total_batches)
            history["loss"].append(avg_loss)

        return history
