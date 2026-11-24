"""Class-Balanced Experience Replay (Balanced-ER).

Allocates equal memory buffer slots per seen class, preventing majority class starvation.
"""
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.continual.methods.base import BaseCLStrategy
from src.continual.scenarios.class_incremental import StageData
from src.continual.methods.replay.buffers import ClassBalancedBuffer


class ClassBalancedERStrategy(BaseCLStrategy):
    """Experience Replay with class-balanced memory quota enforcement."""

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

        history = {"loss": []}

        for epoch in range(epochs):
            epoch_loss = 0.0
            total_batches = 0

            for batch in train_loader:
                x_curr = batch["x"].to(self.device)
                y_curr = batch["y"].to(self.device)

                if len(self.buffer) > 0:
                    x_buf, y_buf = self.buffer.sample(len(y_curr))
                    x_buf = x_buf.to(self.device)
                    y_buf = y_buf.to(self.device)

                    x_comb = torch.cat([x_curr, x_buf], dim=0)
                    y_comb = torch.cat([y_curr, y_buf], dim=0)
                else:
                    x_comb = x_curr
                    y_comb = y_curr

                self.optimizer.zero_grad()
                logits = self.model(x_comb)
                loss = self.criterion(logits, y_comb)
                loss.backward()
                self.optimizer.step()

                # Add to class-balanced buffer
                self.buffer.add_batch(x_curr, y_curr)

                epoch_loss += loss.item()
                total_batches += 1

            avg_loss = epoch_loss / max(1, total_batches)
            history["loss"].append(avg_loss)

        return history
