"""Elastic Weight Consolidation (EWC) [Kirkpatrick et al., PNAS 2017].

Regularizes network parameters using empirical Fisher Information Matrix diagonals.
"""
from typing import Dict, Any, Optional, List
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.continual.methods.base import BaseCLStrategy
from src.continual.scenarios.class_incremental import StageData


class EWCStrategy(BaseCLStrategy):
    """Elastic Weight Consolidation with quadratic parameter penalty."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        ewc_lambda: float = 400.0,
        criterion: nn.Module = nn.CrossEntropyLoss(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__(model, optimizer, criterion, device=device, fidelity_label="FAITHFUL")
        self.ewc_lambda = ewc_lambda

        # Historical optimal parameters and diagonal Fisher matrices
        self.optimal_params: List[Dict[str, torch.Tensor]] = []
        self.fisher_diagonals: List[Dict[str, torch.Tensor]] = []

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

                # Add EWC quadratic penalty across past stages
                ewc_penalty = 0.0
                for opt_p, fisher in zip(self.optimal_params, self.fisher_diagonals):
                    for name, param in self.model.named_parameters():
                        if name in fisher:
                            ewc_penalty += (fisher[name] * (param - opt_p[name]) ** 2).sum()

                total_loss = loss + (self.ewc_lambda / 2.0) * ewc_penalty
                total_loss.backward()
                self.optimizer.step()

                epoch_loss += total_loss.item()
                total_batches += 1

            avg_loss = epoch_loss / max(1, total_batches)
            history["loss"].append(avg_loss)

        # Compute Fisher information on completed stage
        self._compute_fisher(train_loader)

        return history

    def _compute_fisher(self, train_loader: DataLoader):
        """Computes empirical diagonal Fisher information matrix."""
        self.model.eval()
        fisher = {name: torch.zeros_like(param) for name, param in self.model.named_parameters() if param.requires_grad}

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
                    fisher[name] += (param.grad.detach() ** 2) * len(y)
            num_samples += len(y)

        for name in fisher:
            fisher[name] /= max(1, num_samples)

        # Store optimal parameter values and Fisher diagonal
        current_opt = {
            name: param.detach().clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }
        self.optimal_params.append(current_opt)
        self.fisher_diagonals.append(fisher)
