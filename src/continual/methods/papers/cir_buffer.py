"""Class-Incremental Learning with Repetition (CIR Buffer Policy) [arXiv:2301.11396].

Paper URL: https://arxiv.org/abs/2301.11396
Fidelity Label: ADAPTED
Adaptation: Frequency-aware buffer eviction policy adapted to extreme 68.6:1 class imbalance
to protect rare fault classes from eviction by majority baseline classes.
"""
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.continual.methods.base import BaseCLStrategy
from src.continual.scenarios.class_incremental import StageData


class FrequencyAwareBuffer:
    """Buffer policy with frequency-inverse retention and frequency-proportional eviction."""

    def __init__(self, max_size: int = 50, seed: int = 42):
        self.max_size = max_size
        self.rng = np.random.RandomState(seed)
        self.class_frequencies: Dict[int, int] = {}

        self.buffer_x: List[torch.Tensor] = []
        self.buffer_y: List[torch.Tensor] = []

    def __len__(self) -> int:
        return len(self.buffer_y)

    def add_batch(self, x: torch.Tensor, y: torch.Tensor):
        x_c = x.detach().cpu()
        y_c = y.detach().cpu()

        for i in range(len(y_c)):
            c = int(y_c[i].item())
            self.class_frequencies[c] = self.class_frequencies.get(c, 0) + 1

            if len(self.buffer_y) < self.max_size:
                self.buffer_x.append(x_c[i])
                self.buffer_y.append(y_c[i])
            else:
                # Eviction probability proportional to cumulative class frequency
                buffer_classes = [int(by.item()) for by in self.buffer_y]
                freqs = np.array([self.class_frequencies.get(bc, 1) for bc in buffer_classes], dtype=np.float64)
                probs = freqs / freqs.sum()

                # Choose index to evict (frequent classes are prioritized for eviction)
                evict_idx = self.rng.choice(len(self.buffer_y), p=probs)
                self.buffer_x[evict_idx] = x_c[i]
                self.buffer_y[evict_idx] = y_c[i]

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        n = len(self.buffer_y)
        if n == 0:
            raise RuntimeError("Buffer is empty.")
        k = min(batch_size, n)
        indices = self.rng.choice(n, size=k, replace=False)
        bx = torch.stack([self.buffer_x[i] for i in indices])
        by = torch.stack([self.buffer_y[i] for i in indices])
        return bx, by


class CIRStrategy(BaseCLStrategy):
    """Class-Incremental Learning with Frequency-Aware Repetition Buffer (CIR)."""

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
        self.buffer = FrequencyAwareBuffer(max_size=buffer_size, seed=seed)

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
                    bx, by = self.buffer.sample(len(y_curr))
                    bx, by = bx.to(self.device), by.to(self.device)
                    x_comb = torch.cat([x_curr, bx], dim=0)
                    y_comb = torch.cat([y_curr, by], dim=0)
                else:
                    x_comb = x_curr
                    y_comb = y_curr

                self.optimizer.zero_grad()
                logits = self.model(x_comb)
                loss = self.criterion(logits, y_comb)
                loss.backward()
                self.optimizer.step()

                self.buffer.add_batch(x_curr, y_curr)
                epoch_loss += loss.item()
                total_batches += 1

            avg_loss = epoch_loss / max(1, total_batches)
            history["loss"].append(avg_loss)

        return history
