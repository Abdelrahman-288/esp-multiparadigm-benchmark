"""Learning without Forgetting (LwF) [Li & Hoiem, TPAMI 2017].

Exemplar-free distillation from frozen previous-stage snapshot on current incoming data.
"""
from typing import Dict, Any, Optional
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.continual.methods.base import BaseCLStrategy
from src.continual.scenarios.class_incremental import StageData


class LwFStrategy(BaseCLStrategy):
    """Learning without Forgetting via output logit distillation."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        temp: float = 2.0,
        lamb: float = 1.0,
        criterion: nn.Module = nn.CrossEntropyLoss(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__(model, optimizer, criterion, device=device, fidelity_label="FAITHFUL")
        self.temp = temp
        self.lamb = lamb
        self.old_model: Optional[nn.Module] = None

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

                # Distillation loss from previous stage model
                if self.old_model is not None:
                    with torch.no_grad():
                        old_logits = self.old_model(x)

                    # Soft target cross entropy / KL divergence
                    p_s = F.log_softmax(logits[:, : old_logits.shape[-1]] / self.temp, dim=-1)
                    p_t = F.softmax(old_logits / self.temp, dim=-1)
                    loss_distill = F.kl_div(p_s, p_t, reduction="batchmean") * (self.temp ** 2)
                    loss += self.lamb * loss_distill

                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()
                total_batches += 1

            avg_loss = epoch_loss / max(1, total_batches)
            history["loss"].append(avg_loss)

        # Snapshot current model as old_model for next stage
        self.old_model = copy.deepcopy(self.model)
        self.old_model.eval()

        return history
