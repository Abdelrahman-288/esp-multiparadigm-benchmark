"""Dark Experience Replay (DER & DER++) [Buzzega et al., NeurIPS 2020].

Replays soft logit outputs alongside exemplars to preserve function space trajectories.
DER++ combines MSE logit matching with replay Cross-Entropy loss.
"""
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.continual.methods.base import BaseCLStrategy
from src.continual.scenarios.class_incremental import StageData


class DERBuffer:
    """Reservoir buffer storing inputs x, targets y, and model logits z."""

    def __init__(self, max_size: int = 50, seed: int = 42):
        self.max_size = max_size
        self.rng = np.random.RandomState(seed)
        self.num_seen = 0

        self.buffer_x: List[torch.Tensor] = []
        self.buffer_y: List[torch.Tensor] = []
        self.buffer_z: List[torch.Tensor] = []

    def __len__(self) -> int:
        return len(self.buffer_y)

    def add_sample(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor):
        x_c = x.detach().cpu()
        y_c = y.detach().cpu()
        z_c = z.detach().cpu()

        if len(self.buffer_y) < self.max_size:
            self.buffer_x.append(x_c)
            self.buffer_y.append(y_c)
            self.buffer_z.append(z_c)
        else:
            idx = self.rng.randint(0, self.num_seen + 1)
            if idx < self.max_size:
                self.buffer_x[idx] = x_c
                self.buffer_y[idx] = y_c
                self.buffer_z[idx] = z_c
        self.num_seen += 1

    def add_batch(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor):
        for i in range(len(y)):
            self.add_sample(x[i], y[i], z[i])

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = len(self.buffer_y)
        if n == 0:
            raise RuntimeError("Buffer is empty.")
        k = min(batch_size, n)
        indices = self.rng.choice(n, size=k, replace=False)

        bx = torch.stack([self.buffer_x[i] for i in indices])
        by = torch.stack([self.buffer_y[i] for i in indices])
        bz = torch.stack([self.buffer_z[i] for i in indices])
        return bx, by, bz


class DERStrategy(BaseCLStrategy):
    """Dark Experience Replay (DER and DER++)."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        buffer_size: int = 50,
        alpha: float = 0.5,
        beta: float = 0.5,
        is_der_plus: bool = True,
        criterion: nn.Module = nn.CrossEntropyLoss(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        seed: int = 42
    ):
        super().__init__(model, optimizer, criterion, device=device, fidelity_label="FAITHFUL")
        self.buffer_size = buffer_size
        self.alpha = alpha
        self.beta = beta
        self.is_der_plus = is_der_plus
        self.buffer = DERBuffer(max_size=buffer_size, seed=seed)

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
                loss = self.criterion(logits_curr, y_curr)

                if len(self.buffer) > 0:
                    bx, by, bz = self.buffer.sample(len(y_curr))
                    bx = bx.to(self.device)
                    by = by.to(self.device)
                    bz = bz.to(self.device)

                    logits_buf = self.model(bx)
                    # Distillation MSE loss on logits
                    loss_distill = F.mse_loss(logits_buf, bz)
                    loss += self.alpha * loss_distill

                    if self.is_der_plus:
                        # Label Cross-Entropy loss on replay buffer
                        loss_ce_buf = self.criterion(logits_buf, by)
                        loss += self.beta * loss_ce_buf

                loss.backward()
                self.optimizer.step()

                # Add current batch and its produced logits to buffer
                self.buffer.add_batch(x_curr, y_curr, logits_curr.detach())

                epoch_loss += loss.item()
                total_batches += 1

            avg_loss = epoch_loss / max(1, total_batches)
            history["loss"].append(avg_loss)

        return history
