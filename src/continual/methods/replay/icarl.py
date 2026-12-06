"""iCaRL: Incremental Classifier and Representation Learning [Rebuffi et al., CVPR 2017].

Combines exemplar herding, distillation loss on past task logits, and NCM inference.
"""
from typing import Dict, Any, Optional, List, Tuple
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.continual.methods.base import BaseCLStrategy
from src.continual.scenarios.class_incremental import StageData
from src.continual.metrics.classification import compute_classification_metrics


class iCaRLStrategy(BaseCLStrategy):
    """iCaRL baseline with feature distillation and Nearest-Class-Mean (NCM) inference."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        buffer_size: int = 50,
        temp: float = 2.0,
        criterion: nn.Module = nn.CrossEntropyLoss(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__(model, optimizer, criterion, device=device, fidelity_label="FAITHFUL")
        self.buffer_size = buffer_size
        self.temp = temp
        self.old_model: Optional[nn.Module] = None

        # Exemplar storage: dict of class_id -> List[Tensor]
        self.exemplars: Dict[int, List[torch.Tensor]] = {}
        # Class mean feature vectors for NCM inference
        self.class_means: Dict[int, torch.Tensor] = {}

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

        # Exemplar loader for current stage
        exemplar_x, exemplar_y = self._get_all_exemplars()
        has_exemplars = len(exemplar_y) > 0

        history = {"loss": []}

        for epoch in range(epochs):
            epoch_loss = 0.0
            total_batches = 0

            for batch in train_loader:
                x_curr = batch["x"].to(self.device)
                y_curr = batch["y"].to(self.device)

                if has_exemplars:
                    idx = torch.randint(0, len(exemplar_y), (len(y_curr),))
                    x_ex = exemplar_x[idx].to(self.device)
                    y_ex = exemplar_y[idx].to(self.device)
                    x_comb = torch.cat([x_curr, x_ex], dim=0)
                    y_comb = torch.cat([y_curr, y_ex], dim=0)
                else:
                    x_comb = x_curr
                    y_comb = y_curr

                self.optimizer.zero_grad()
                logits = self.model(x_comb)
                loss = self.criterion(logits, y_comb)

                # Distillation loss from previous model snapshot on past classes
                if self.old_model is not None:
                    with torch.no_grad():
                        old_logits = self.old_model(x_comb)
                    # KL divergence / softened cross entropy
                    p_s = F.log_softmax(logits[:, : old_logits.shape[-1]] / self.temp, dim=1)
                    p_t = F.softmax(old_logits / self.temp, dim=1)
                    loss_distill = F.kl_div(p_s, p_t, reduction="batchmean") * (self.temp ** 2)
                    loss += loss_distill

                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()
                total_batches += 1

            avg_loss = epoch_loss / max(1, total_batches)
            history["loss"].append(avg_loss)

        # Update exemplar sets and compute prototypes
        self._construct_exemplars(train_loader, stage.stage_classes)
        self._compute_class_means()

        # Snapshot current model as old_model for next stage
        self.old_model = copy.deepcopy(self.model)
        self.old_model.eval()

        return history

    def _construct_exemplars(self, train_loader: DataLoader, new_classes: List[int]):
        """Selects exemplars via herding (iterative distance minimization to class mean)."""
        self.model.eval()
        m_per_class = max(1, self.buffer_size // len(self.seen_classes))

        # Reduce existing exemplars to quota
        for c in list(self.exemplars.keys()):
            self.exemplars[c] = self.exemplars[c][:m_per_class]

        # Collect features for new classes
        class_samples: Dict[int, List[torch.Tensor]] = {c: [] for c in new_classes}
        for batch in train_loader:
            x = batch["x"]
            y = batch["y"]
            for i in range(len(y)):
                c = int(y[i].item())
                if c in class_samples:
                    class_samples[c].append(x[i])

        # Herding per class
        for c, samples in class_samples.items():
            if not samples:
                continue
            x_stack = torch.stack(samples).to(self.device)
            with torch.no_grad():
                feats = self.model.extract_features(x_stack)
                feats = F.normalize(feats, p=2, dim=-1)

            mean_feat = feats.mean(dim=0)
            selected = []
            current_sum = torch.zeros_like(mean_feat)

            num_select = min(m_per_class, len(samples))
            for k in range(num_select):
                # Candidate index minimizing || mean_feat - (current_sum + feat)/(k+1) ||
                candidates = (current_sum + feats) / (k + 1)
                dists = torch.norm(mean_feat - candidates, dim=-1)
                best_idx = int(torch.argmin(dists).item())
                selected.append(samples[best_idx])
                current_sum += feats[best_idx]
                feats[best_idx] = float("inf")  # Disqualify already chosen

            self.exemplars[c] = selected

    def _compute_class_means(self):
        """Computes mean feature vector per class for NCM inference."""
        self.model.eval()
        self.class_means.clear()
        for c, samples in self.exemplars.items():
            if not samples:
                continue
            x_stack = torch.stack(samples).to(self.device)
            with torch.no_grad():
                feats = self.model.extract_features(x_stack)
                feats = F.normalize(feats, p=2, dim=-1)
                self.class_means[c] = feats.mean(dim=0)

    def _get_all_exemplars(self) -> Tuple[torch.Tensor, torch.Tensor]:
        all_x, all_y = [], []
        for c, samples in self.exemplars.items():
            for s in samples:
                all_x.append(s)
                all_y.append(torch.tensor(c, dtype=torch.long))
        if not all_y:
            return torch.empty(0), torch.empty(0, dtype=torch.long)
        return torch.stack(all_x), torch.stack(all_y)

    def adapt_few_shot(
        self,
        x: np.ndarray,
        y: np.ndarray,
        steps: int = 100,
        lr: float = 1e-3,
        anchor_x: Optional[np.ndarray] = None,
        anchor_y: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Protocol P7 for iCaRL: it predicts with class means, not the head, so fine-tuning the
        head would change nothing. Instead each class mean is recomputed from that class's
        exemplars plus its target-pump shots (each sample weighted equally). Backbone is frozen.
        The anchor is not needed here: means of classes absent from the shots are left as they
        are, so nothing teaches the model that those classes are missing on the target pump."""
        if not self.class_means or len(y) == 0:
            return super().adapt_few_shot(x, y, steps=steps, lr=lr, anchor_x=anchor_x, anchor_y=anchor_y)

        self.model.eval()
        x_t = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        y_arr = np.asarray(y)
        with torch.no_grad():
            shot_feats = F.normalize(self.model.extract_features(x_t), p=2, dim=-1)
            for c in np.unique(y_arr):
                c = int(c)
                feats = shot_feats[torch.as_tensor(y_arr == c, device=self.device)]
                if self.exemplars.get(c):
                    ex = torch.stack(self.exemplars[c]).to(self.device)
                    ex_feats = F.normalize(self.model.extract_features(ex), p=2, dim=-1)
                    feats = torch.cat([ex_feats, feats], dim=0)
                self.class_means[c] = feats.mean(dim=0)
                if c not in self.seen_classes:
                    self.seen_classes.append(c)
        return {"adapt_steps": 0, "adapt_ncm_classes": int(len(np.unique(y_arr)))}

    def evaluate(self, data_loader: DataLoader, active_classes: Optional[List[int]] = None) -> Dict[str, Any]:
        """Inference using Nearest-Class-Mean (NCM) classifier."""
        self.model.eval()
        all_preds = []
        all_targets = []

        if not self.class_means:
            # Fall back to standard forward logits if class means are not yet initialized
            return super().evaluate(data_loader, active_classes=active_classes)

        cand_classes = [c for c in self.seen_classes if c in self.class_means]
        means_matrix = torch.stack([self.class_means[c] for c in cand_classes]).to(self.device)
        all_scores = []

        with torch.no_grad():
            for batch in data_loader:
                x = batch["x"].to(self.device)
                y = batch["y"].to(self.device)
                feats = self.model.extract_features(x)
                feats = F.normalize(feats, p=2, dim=-1)

                # Negative Euclidean distance
                dists = torch.cdist(feats, means_matrix, p=2)
                scores_full = torch.full((x.size(0), 5), -1e9, device=self.device)
                for idx_c, c_id in enumerate(cand_classes):
                    scores_full[:, c_id] = -dists[:, idx_c]

                pred_indices = torch.argmin(dists, dim=-1).cpu().numpy()
                preds = [cand_classes[i] for i in pred_indices]

                all_preds.extend(preds)
                all_targets.extend(y.cpu().numpy().tolist())
                all_scores.append(scores_full.cpu().numpy())

        y_true = np.array(all_targets, dtype=np.int64)
        y_pred = np.array(all_preds, dtype=np.int64)
        logits_arr = np.concatenate(all_scores, axis=0) if all_scores else np.empty((0, 5), dtype=np.float32)
        self.last_eval_outputs = {"y_true": y_true, "y_pred": y_pred, "logits": logits_arr}
        return compute_classification_metrics(y_true, y_pred, all_classes=active_classes)
