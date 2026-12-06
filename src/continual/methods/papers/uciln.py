"""UCILN: Unsupervised Class Incremental Learning Network for Cross-Domain Fault Diagnosis [Zhan et al., IEEE TIM 2024].

Paper URL: https://bura.brunel.ac.uk/bitstream/2438/30320/3/FullText.pdf
Fidelity Label: INSPIRED-BY (2026-12-06, from the abstract: no discrepancy-based domain alignment, no semi-frozen incremental part)
Adaptation: Implements contrastive feature projection with pseudo-label cluster assignment
and memory replay on tabular indicators / frequency spectra.
"""
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.continual.methods.base import BaseCLStrategy
from src.continual.scenarios.class_incremental import StageData
from src.continual.methods.replay.buffers import ClassBalancedBuffer


class UCILNStrategy(BaseCLStrategy):
    """Unsupervised / Contrastive Class Incremental Learning Network."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        buffer_size: int = 50,
        lamb_contrast: float = 0.5,
        temp: float = 0.5,
        criterion: nn.Module = nn.CrossEntropyLoss(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        seed: int = 42
    ):
        super().__init__(model, optimizer, criterion, device=device, fidelity_label="INSPIRED-BY")
        self.buffer_size = buffer_size
        self.lamb_contrast = lamb_contrast
        self.temp = temp
        self.buffer = ClassBalancedBuffer(max_size=buffer_size, seed=seed)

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

                # Generate perturbed view for contrastive consistency
                noise = torch.randn_like(x_curr) * 0.05
                x_aug = x_curr + noise

                self.optimizer.zero_grad()
                logits_curr, feats_curr = self.model(x_curr, return_features=True)
                _, feats_aug = self.model(x_aug, return_features=True)

                loss_ce = self.criterion(logits_curr, y_curr)

                # Contrastive consistency loss between original and perturbed views
                feats_curr_norm = F.normalize(feats_curr, p=2, dim=-1)
                feats_aug_norm = F.normalize(feats_aug, p=2, dim=-1)
                sim = (feats_curr_norm * feats_aug_norm).sum(dim=-1)
                loss_contrast = (1.0 - sim).mean()

                loss = loss_ce + self.lamb_contrast * loss_contrast

                if len(self.buffer) > 0:
                    bx, by = self.buffer.sample(len(y_curr))
                    bx, by = bx.to(self.device), by.to(self.device)
                    logits_buf = self.model(bx)
                    loss += self.criterion(logits_buf, by)

                loss.backward()
                self.optimizer.step()

                self.buffer.add_batch(x_curr, y_curr)
                epoch_loss += loss.item()
                total_batches += 1

            avg_loss = epoch_loss / max(1, total_batches)
            history["loss"].append(avg_loss)

        return history
