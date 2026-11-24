"""Joint Training Strategy (Offline Upper Bound).

Trains on all classes across all stages simultaneously in one unified offline training process.
Serves as the empirical upper bound of achievable performance.
"""
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.continual.methods.base import BaseCLStrategy
from src.continual.scenarios.class_incremental import StageData


class JointStrategy(BaseCLStrategy):
    """Offline upper bound trained with all tasks available simultaneously."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module = nn.CrossEntropyLoss(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__(model, optimizer, criterion, device=device, fidelity_label="FAITHFUL")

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
                x = batch["x"].to(self.device)
                y = batch["y"].to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(x)
                loss = self.criterion(logits, y)
                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()
                total_batches += 1

            avg_loss = epoch_loss / max(1, total_batches)
            history["loss"].append(avg_loss)

        return history
