"""Abstract Base Strategy for Continual Learning."""
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.continual.scenarios.class_incremental import StageData
from src.continual.metrics.classification import compute_classification_metrics


class BaseCLStrategy(ABC):
    """Base class for all continual learning strategies."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        fidelity_label: str = "FAITHFUL"
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.fidelity_label = fidelity_label
        self.current_stage = 0
        self.seen_classes: List[int] = []

    @abstractmethod
    def train_stage(
        self,
        stage: StageData,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 30
    ) -> Dict[str, Any]:
        """Trains the strategy on current stage data."""
        pass

    def evaluate(self, data_loader: DataLoader, active_classes: Optional[List[int]] = None) -> Dict[str, Any]:
        """Evaluates model performance on given data loader."""
        self.model.eval()
        all_preds = []
        all_targets = []
        all_logits = []

        with torch.no_grad():
            for batch in data_loader:
                x = batch["x"].to(self.device)
                y = batch["y"].to(self.device)
                logits = self.model(x)

                if active_classes is not None and len(active_classes) < 5:
                    # Mask logits for unseen classes
                    mask = torch.full_like(logits, float("-inf"))
                    mask[:, active_classes] = 0.0
                    logits = logits + mask

                preds = torch.argmax(logits, dim=-1)
                all_preds.extend(preds.cpu().numpy().tolist())
                all_targets.extend(y.cpu().numpy().tolist())
                all_logits.append(logits.cpu().numpy())

        y_true = np.array(all_targets, dtype=np.int64)
        y_pred = np.array(all_preds, dtype=np.int64)
        logits_arr = np.concatenate(all_logits, axis=0) if all_logits else np.empty((0, 5), dtype=np.float32)
        self.last_eval_outputs = {"y_true": y_true, "y_pred": y_pred, "logits": logits_arr}

        return compute_classification_metrics(y_true, y_pred, all_classes=active_classes)

    def on_stage_end(self, stage: StageData, train_dataset: Any):
        """Hook called after completing training on a stage (e.g. for buffer updates)."""
        pass
