"""Reference Experience Replay (ER) Strategy (M=50).

Serves as the canonical continual learning replay baseline.
Interleaves incoming stream mini-batches with exemplars sampled from a memory buffer.
"""
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.continual.methods.base import BaseCLStrategy
from src.continual.scenarios.class_incremental import StageData
from src.continual.methods.replay.buffers import ReservoirBuffer, ClassBalancedBuffer


class ExperienceReplayStrategy(BaseCLStrategy):
    """Canonical Experience Replay (ER) with reservoir buffer."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        buffer_size: int = 50,
        buffer_type: str = "reservoir",
        criterion: nn.Module = nn.CrossEntropyLoss(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        seed: int = 42
    ):
        super().__init__(model, optimizer, criterion, device=device, fidelity_label="FAITHFUL")
        self.buffer_size = buffer_size
        self.buffer_type = buffer_type

        if buffer_type == "reservoir":
            self.buffer = ReservoirBuffer(max_size=buffer_size, seed=seed)
        elif buffer_type == "class_balanced":
            self.buffer = ClassBalancedBuffer(max_size=buffer_size, seed=seed)
        else:
            raise ValueError(f"Unknown buffer_type: {buffer_type}")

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

                # If buffer has samples, interleave replay batch
                if len(self.buffer) > 0:
                    x_buf, y_buf = self.buffer.sample(len(y_curr))
                    x_buf = x_buf.to(self.device)
                    y_buf = y_buf.to(self.device)

                    x_combined = torch.cat([x_curr, x_buf], dim=0)
                    y_combined = torch.cat([y_curr, y_buf], dim=0)
                else:
                    x_combined = x_curr
                    y_combined = y_curr

                self.optimizer.zero_grad()
                logits = self.model(x_combined)
                loss = self.criterion(logits, y_combined)
                loss.backward()
                self.optimizer.step()

                # Add current samples to buffer
                self.buffer.add_batch(x_curr, y_curr)

                epoch_loss += loss.item()
                total_batches += 1

            avg_loss = epoch_loss / max(1, total_batches)
            history["loss"].append(avg_loss)

        return history
