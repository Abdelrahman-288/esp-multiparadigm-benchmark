"""GDumb: A Greedy Dumb Baseline for Continual Learning [Prabhu et al., ECCV 2020].

Maintains a class-balanced buffer and trains from scratch on the buffer at evaluation time.
"""
from typing import Dict, Any, Optional
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.continual.methods.base import BaseCLStrategy
from src.continual.scenarios.class_incremental import StageData
from src.continual.methods.replay.buffers import ClassBalancedBuffer


class GDumbStrategy(BaseCLStrategy):
    """GDumb baseline with class-balanced buffer and reset training."""

    def __init__(
        self,
        model: nn.Module,
        optimizer_cls: Any,
        optimizer_kwargs: Dict[str, Any],
        buffer_size: int = 50,
        criterion: nn.Module = nn.CrossEntropyLoss(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        seed: int = 42
    ):
        # Store model blueprint for resetting
        self.initial_state = copy.deepcopy(model.state_dict())
        self.optimizer_cls = optimizer_cls
        self.optimizer_kwargs = optimizer_kwargs
        optimizer = optimizer_cls(model.parameters(), **optimizer_kwargs)
        super().__init__(model, optimizer, criterion, device=device, fidelity_label="FAITHFUL")
        self.buffer = ClassBalancedBuffer(max_size=buffer_size, seed=seed)

    def train_stage(
        self,
        stage: StageData,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 30
    ) -> Dict[str, Any]:
        self.seen_classes = stage.cumulative_classes
        self.current_stage = stage.stage_id

        # 1. Populate class-balanced buffer with current stage samples
        for batch in train_loader:
            self.buffer.add_batch(batch["x"], batch["y"])

        # 2. Reset model parameters to clean initialization
        self.model.load_state_dict(copy.deepcopy(self.initial_state))
        self.optimizer = self.optimizer_cls(self.model.parameters(), **self.optimizer_kwargs)

        # 3. Train from scratch exclusively on the buffer
        bx, by = self.buffer.sample(len(self.buffer))
        buf_dataset = TensorDataset(bx, by)
        buf_loader = DataLoader(buf_dataset, batch_size=min(32, len(bx)), shuffle=True)

        self.model.train()
        history = {"loss": []}

        for epoch in range(epochs):
            epoch_loss = 0.0
            total_batches = 0
            for x_b, y_b in buf_loader:
                x_b = x_b.to(self.device)
                y_b = y_b.to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(x_b)
                loss = self.criterion(logits, y_b)
                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()
                total_batches += 1

            avg_loss = epoch_loss / max(1, total_batches)
            history["loss"].append(avg_loss)

        return history
