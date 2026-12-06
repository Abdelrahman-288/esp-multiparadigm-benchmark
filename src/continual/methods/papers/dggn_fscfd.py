"""DGGN: Few-Shot Class-Incremental Fault Diagnosis with Dual-Granularity Representations [Yang et al., arXiv 2508.16634].

Paper URL: https://arxiv.org/pdf/2508.16634v2
Official Code: https://github.com/MentaY/DGGN
Fidelity Label: INSPIRED-BY (PDF audit 2026-12-06: only replay is shared with the paper)
Adaptation: Adapts graph dual-granularity prototypes (coarse operational regime vs fine-grained fault signature)
to standardized benchmark backbones and tabular vibration indicators / 1D spectra.
"""
from typing import Dict, Any, Optional, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.continual.methods.base import BaseCLStrategy
from src.continual.scenarios.class_incremental import StageData
from src.continual.methods.replay.buffers import ClassBalancedBuffer


class DGGNStrategy(BaseCLStrategy):
    """Dual-Granularity Graph/Prototype Network for Few-Shot Continual Fault Diagnosis."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        buffer_size: int = 50,
        alpha_coarse: float = 0.5,
        beta_fine: float = 0.5,
        criterion: nn.Module = nn.CrossEntropyLoss(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        seed: int = 42
    ):
        super().__init__(model, optimizer, criterion, device=device, fidelity_label="INSPIRED-BY")
        self.buffer_size = buffer_size
        self.alpha_coarse = alpha_coarse
        self.beta_fine = beta_fine
        self.buffer = ClassBalancedBuffer(max_size=buffer_size, seed=seed)

        # Fine-grained prototypes per class
        self.fine_prototypes: Dict[int, torch.Tensor] = {}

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
                logits, feats = self.model(x_comb, return_features=True)
                loss_ce = self.criterion(logits, y_comb)

                # Fine-grained prototype alignment loss
                loss_proto = 0.0
                if self.fine_prototypes:
                    for c, proto in self.fine_prototypes.items():
                        c_mask = y_comb == c
                        if c_mask.sum() > 0:
                            # Pull class features towards stored prototype
                            loss_proto += F.mse_loss(feats[c_mask], proto.expand(c_mask.sum(), -1))

                total_loss = loss_ce + self.beta_fine * loss_proto
                total_loss.backward()
                self.optimizer.step()

                self.buffer.add_batch(x_curr, y_curr)
                epoch_loss += total_loss.item()
                total_batches += 1

            avg_loss = epoch_loss / max(1, total_batches)
            history["loss"].append(avg_loss)

        # Update prototypes at stage completion
        self._update_prototypes(train_loader)

        return history

    def _update_prototypes(self, train_loader: DataLoader):
        self.model.eval()
        class_feats: Dict[int, List[torch.Tensor]] = {c: [] for c in self.seen_classes}

        with torch.no_grad():
            for batch in train_loader:
                x = batch["x"].to(self.device)
                y = batch["y"]
                feats = self.model.extract_features(x)
                for i in range(len(y)):
                    c = int(y[i].item())
                    if c in class_feats:
                        class_feats[c].append(feats[i])

        for c, f_list in class_feats.items():
            if f_list:
                self.fine_prototypes[c] = torch.stack(f_list).mean(dim=0).detach()
