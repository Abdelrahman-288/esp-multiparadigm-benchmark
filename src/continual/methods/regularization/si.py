"""Synaptic Intelligence (SI) [Zenke et al., ICML 2017].

Tracks online parameter trajectory importance along optimization paths.
"""
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.continual.methods.base import BaseCLStrategy
from src.continual.scenarios.class_incremental import StageData


class SynapticIntelligenceStrategy(BaseCLStrategy):
    """Synaptic Intelligence with path integral importance estimation."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        c_param: float = 1.0,
        xi: float = 0.1,
        criterion: nn.Module = nn.CrossEntropyLoss(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__(model, optimizer, criterion, device=device, fidelity_label="FAITHFUL")
        self.c_param = c_param
        self.xi = xi

        # Cumulative importance matrix Omega and reference parameters theta_star
        self.omega: Dict[str, torch.Tensor] = {
            name: torch.zeros_like(p) for name, p in self.model.named_parameters() if p.requires_grad
        }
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

        # Track trajectory parameter changes within this stage
        w = {name: torch.zeros_like(p) for name, p in self.model.named_parameters() if p.requires_grad}
        stage_init_params = {
            name: p.detach().clone() for name, p in self.model.named_parameters() if p.requires_grad
        }

        history = {"loss": []}

        for epoch in range(epochs):
            epoch_loss = 0.0
            total_batches = 0

            for batch in train_loader:
                x = batch["x"].to(self.device)
                y = batch["y"].to(self.device)

                # Store parameter state before step
                old_params = {
                    name: p.detach().clone() for name, p in self.model.named_parameters() if p.requires_grad
                }

                self.optimizer.zero_grad()
                logits = self.model(x)
                loss = self.criterion(logits, y)

                # SI penalty from past stages
                if self.theta_star is not None:
                    si_penalty = 0.0
                    for name, p in self.model.named_parameters():
                        if name in self.omega:
                            si_penalty += (self.omega[name] * ((p - self.theta_star[name]) ** 2)).sum()
                    loss += self.c_param * si_penalty

                loss.backward()
                self.optimizer.step()

                # Accumulate path integral: w_k += - g_k * Delta_theta_k
                for name, p in self.model.named_parameters():
                    if p.grad is not None and name in w:
                        delta = p.detach() - old_params[name]
                        w[name] -= p.grad.detach() * delta

                epoch_loss += loss.item()
                total_batches += 1

            avg_loss = epoch_loss / max(1, total_batches)
            history["loss"].append(avg_loss)

        # Update cumulative importance Omega at stage end
        for name, p in self.model.named_parameters():
            if name in self.omega:
                delta_total = p.detach() - stage_init_params[name]
                self.omega[name] += w[name] / ((delta_total ** 2) + self.xi)

        self.theta_star = {
            name: p.detach().clone() for name, p in self.model.named_parameters() if p.requires_grad
        }

        return history
