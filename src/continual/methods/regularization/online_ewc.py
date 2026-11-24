"""Online Elastic Weight Consolidation (Online EWC) [Schwarz et al., ICML 2018].

Accumulates a single running Fisher matrix with decay factor gamma to bound memory growth.
"""
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.continual.methods.base import BaseCLStrategy
from src.continual.scenarios.class_incremental import StageData


class OnlineEWCStrategy(BaseCLStrategy):
    """Online EWC with moving average Fisher accumulation."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        ewc_lambda: float = 400.0,
        gamma: float = 0.9,
        criterion: nn.Module = nn.CrossEntropyLoss(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__(model, optimizer, criterion, device=device, fidelity_label="FAITHFUL")
        self.ewc_lambda = ewc_lambda
        self.gamma = gamma

        self.running_fisher: Optional[Dict[str, torch.Tensor]] = None
        self.optimal_params: Optional[Dict[str, torch.Tensor]] = None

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

                if self.running_fisher is not None and self.optimal_params is not None:
                    penalty = 0.0
                    for name, param in self.model.named_parameters():
                        if name in self.running_fisher:
                            diff = param - self.optimal_params[name]
                            penalty += (self.running_fisher[name] * (diff ** 2)).sum()
                    loss += (self.ewc_lambda / 2.0) * penalty

                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()
                total_batches += 1

            avg_loss = epoch_loss / max(1, total_batches)
            history["loss"].append(avg_loss)

        self._update_running_fisher(train_loader)
        return history

    def _update_running_fisher(self, train_loader: DataLoader):
        self.model.eval()
        new_fisher = {name: torch.zeros_like(p) for name, p in self.model.named_parameters() if p.requires_grad}
        num_samples = 0

        for batch in train_loader:
            x = batch["x"].to(self.device)
            y = batch["y"].to(self.device)

            self.model.zero_grad()
            logits = self.model(x)
            loss = self.criterion(logits, y)
            loss.backward()

            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    new_fisher[name] += (param.grad.detach() ** 2) * len(y)
            num_samples += len(y)

        for name in new_fisher:
            new_fisher[name] /= max(1, num_samples)

        if self.running_fisher is None:
            self.running_fisher = new_fisher
        else:
            for name in self.running_fisher:
                self.running_fisher[name] = self.gamma * self.running_fisher[name] + new_fisher[name]

        self.optimal_params = {
            name: param.detach().clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }
