"""Memory Aware Synapses (MAS) [Aljundi et al., ECCV 2018].

Computes parameter sensitivity based on the gradient of output representation magnitudes.
"""
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.continual.methods.base import BaseCLStrategy
from src.continual.scenarios.class_incremental import StageData


class MASStrategy(BaseCLStrategy):
    """Memory Aware Synapses with unsupervised sensitivity estimation."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        mas_lambda: float = 1.0,
        criterion: nn.Module = nn.CrossEntropyLoss(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__(model, optimizer, criterion, device=device, fidelity_label="FAITHFUL")
        self.mas_lambda = mas_lambda

        self.omega: Optional[Dict[str, torch.Tensor]] = None
        self.theta_star: Optional[Dict[str, torch.Tensor]] = None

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

                if self.omega is not None and self.theta_star is not None:
                    penalty = 0.0
                    for name, p in self.model.named_parameters():
                        if name in self.omega:
                            penalty += (self.omega[name] * ((p - self.theta_star[name]) ** 2)).sum()
                    loss += self.mas_lambda * penalty

                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()
                total_batches += 1

            avg_loss = epoch_loss / max(1, total_batches)
            history["loss"].append(avg_loss)

        self._update_omega(train_loader)
        return history

    def _update_omega(self, train_loader: DataLoader):
        self.model.eval()
        new_omega = {name: torch.zeros_like(p) for name, p in self.model.named_parameters() if p.requires_grad}
        num_samples = 0

        for batch in train_loader:
            x = batch["x"].to(self.device)

            self.model.zero_grad()
            logits = self.model(x)
            # L2 norm of output representations
            out_norm = 0.5 * (logits ** 2).sum(dim=-1).mean()
            out_norm.backward()

            for name, p in self.model.named_parameters():
                if p.grad is not None:
                    new_omega[name] += p.grad.detach().abs() * len(x)
            num_samples += len(x)

        for name in new_omega:
            new_omega[name] /= max(1, num_samples)

        if self.omega is None:
            self.omega = new_omega
        else:
            for name in self.omega:
                self.omega[name] += new_omega[name]

        self.theta_star = {
            name: p.detach().clone() for name, p in self.model.named_parameters() if p.requires_grad
        }
