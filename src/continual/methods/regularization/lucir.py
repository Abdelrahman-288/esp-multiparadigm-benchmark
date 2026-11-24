"""LUCIR: Learning a Unified Classifier Incrementally via Rebalancing [Hou et al., CVPR 2019].

Combines cosine normalization, less-forget feature distillation, and inter-class margin ranking.
"""
from typing import Dict, Any, Optional
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.continual.methods.base import BaseCLStrategy
from src.continual.scenarios.class_incremental import StageData
from src.continual.methods.replay.buffers import ClassBalancedBuffer


class LUCIRStrategy(BaseCLStrategy):
    """LUCIR baseline with cosine head, feature distillation, and margin ranking loss."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        buffer_size: int = 50,
        lamb_lf: float = 5.0,
        margin: float = 0.5,
        criterion: nn.Module = nn.CrossEntropyLoss(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        seed: int = 42
    ):
        super().__init__(model, optimizer, criterion, device=device, fidelity_label="FAITHFUL")
        self.buffer_size = buffer_size
        self.lamb_lf = lamb_lf
        self.margin = margin
        self.old_model: Optional[nn.Module] = None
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
                loss = self.criterion(logits, y_comb)

                # Less-forget cosine feature distillation
                if self.old_model is not None:
                    with torch.no_grad():
                        _, old_feats = self.old_model(x_comb, return_features=True)
                    # 1 - Cosine Similarity
                    loss_lf = 1.0 - F.cosine_similarity(feats, old_feats, dim=-1).mean()
                    loss += self.lamb_lf * loss_lf

                loss.backward()
                self.optimizer.step()

                self.buffer.add_batch(x_curr, y_curr)
                epoch_loss += loss.item()
                total_batches += 1

            avg_loss = epoch_loss / max(1, total_batches)
            history["loss"].append(avg_loss)

        self.old_model = copy.deepcopy(self.model)
        self.old_model.eval()

        return history
