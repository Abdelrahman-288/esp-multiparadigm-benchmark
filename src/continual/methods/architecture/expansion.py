"""Architecture-based CL: grow the network at every stage, freeze what was learnt before.

Two class-incremental methods that need no task ID at test time (PNN / PackNet / HAT do, so they are
not used in this class-incremental benchmark):

- dyn_expand: Dynamically Expandable Representation [Yan et al., CVPR 2021, "DER"; renamed here because
  `der` is Dark Experience Replay]. Each stage adds a new full feature extractor; old extractors are
  frozen; one classifier reads the concatenated features; an auxiliary head (new classes + 1 "old"
  class) on the new extractor pushes it to learn features that tell new classes apart from old ones.
  Exemplar memory: reservoir buffer, same M as the replay methods.
- memo: MEMO [Zhou et al., ICLR 2023]. Same, but only the deep (specialised) layers are expanded; the
  shallow (general) layers are shared, trained on stage 0 and then frozen.

- foster: FOSTER [Wang et al., ECCV 2022], see FosterStrategy (expand, then compress to one branch).

ADAPTED, not FAITHFUL: DER's mask-based pruning and both papers' class-balanced classifier fine-tuning
are left out, so every method uses the same M=50 buffer and training loop as the replay methods.
"""
import copy
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.continual.methods.base import BaseCLStrategy
from src.continual.methods.replay.buffers import ReservoirBuffer
from src.continual.models.heads import LinearHead
from src.continual.scenarios.class_incremental import StageData


def _reset(module: nn.Module) -> nn.Module:
    for m in module.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    return module


class ExpandableNet(nn.Module):
    """shared stem -> K parallel branches (one per stage) -> concat -> linear head."""

    def __init__(self, base: nn.Module, shared_prefix: int, num_classes: int = 5):
        super().__init__()
        layers = list(base.backbone.children())
        self.shared = nn.Sequential(*layers[:shared_prefix])
        self.branches = nn.ModuleList([nn.Sequential(*layers[shared_prefix:])])
        self._template = [copy.deepcopy(self.branches[0])]  # a list, so it is not registered as a submodule
        self.latent_dim = base.latent_dim
        self.num_classes = num_classes
        self.head = LinearHead(self.latent_dim, num_classes)
        self.n_frozen = 0          # branches[:n_frozen] are frozen
        self.shared_frozen = False

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.shared(x)
        return torch.cat([b(h) for b in self.branches], dim=1)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        f = self.extract_features(x)
        logits = self.head(f)
        return (logits, f) if return_features else logits

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:  # frozen parts keep their BatchNorm statistics and no dropout
            for b in self.branches[: self.n_frozen]:
                b.eval()
            if self.shared_frozen:
                self.shared.eval()
        return self

    def expand(self):
        """Freeze everything learnt so far, add a fresh branch and a wider head."""
        dev = self.head.fc.weight.device
        for p in self.branches.parameters():
            p.requires_grad_(False)
        self.n_frozen = len(self.branches)
        if len(self.shared) > 0:
            for p in self.shared.parameters():
                p.requires_grad_(False)
            self.shared_frozen = True
        self.branches.append(_reset(copy.deepcopy(self._template[0])).to(dev))

        old = self.head.fc
        new = LinearHead(self.latent_dim * len(self.branches), self.num_classes).to(dev)
        with torch.no_grad():  # keep the old classifier weights for the old features
            new.fc.weight[:, : old.in_features] = old.weight
            new.fc.bias.copy_(old.bias)
        self.head = new


def first_block_end(backbone: nn.Sequential) -> int:
    """Index just after the first Dropout (end of the first Linear-BN-ReLU-Dropout block)."""
    for i, m in enumerate(backbone.children()):
        if isinstance(m, nn.Dropout):
            return i + 1
    return len(backbone) // 2


class ExpansionStrategy(BaseCLStrategy):
    def __init__(
        self,
        model: nn.Module,
        optimizer_cls: Any,
        optimizer_kwargs: Dict[str, Any],
        buffer_size: int = 50,
        shared_prefix: int = 0,
        aux_weight: float = 1.0,
        criterion: nn.Module = nn.CrossEntropyLoss(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        seed: int = 42,
    ):
        net = ExpandableNet(model, shared_prefix=shared_prefix)
        super().__init__(net, None, criterion, device=device, fidelity_label="ADAPTED")
        self.optimizer_cls = optimizer_cls
        self.optimizer_kwargs = optimizer_kwargs
        self.aux_weight = aux_weight
        self.buffer = ReservoirBuffer(max_size=buffer_size, seed=seed)
        self.n_trained = 0

    def train_stage(
        self,
        stage: StageData,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 30,
    ) -> Dict[str, Any]:
        net: ExpandableNet = self.model
        aux_head = None
        if self.n_trained > 0:
            net.expand()
            new_classes = [c for c in stage.stage_classes if c not in self.seen_classes] or list(stage.stage_classes)
            aux_map = torch.zeros(net.num_classes, dtype=torch.long, device=self.device)  # 0 = "old class"
            for i, c in enumerate(new_classes):
                aux_map[c] = i + 1
            aux_head = nn.Linear(net.latent_dim, len(new_classes) + 1).to(self.device)

        params: List[nn.Parameter] = [p for p in net.parameters() if p.requires_grad]
        if aux_head is not None:
            params += list(aux_head.parameters())
        self.optimizer = self.optimizer_cls(params, **self.optimizer_kwargs)

        self.current_stage = stage.stage_id
        self.seen_classes = sorted(set(self.seen_classes) | set(stage.cumulative_classes))
        net.train()
        history = {"loss": []}
        for _ in range(epochs):
            tot, nb = 0.0, 0
            for batch in train_loader:
                x_cur = batch["x"].to(self.device)
                y_cur = batch["y"].to(self.device)
                x, y = x_cur, y_cur
                if len(self.buffer) > 0:
                    xb, yb = self.buffer.sample(len(y_cur))
                    x = torch.cat([x_cur, xb.to(self.device)])
                    y = torch.cat([y_cur, yb.to(self.device)])

                self.optimizer.zero_grad()
                logits, feats = net(x, return_features=True)
                loss = self.criterion(logits, y)
                if aux_head is not None:
                    loss = loss + self.aux_weight * nn.functional.cross_entropy(
                        aux_head(feats[:, -net.latent_dim:]), aux_map[y])
                loss = loss + self._extra_loss(x, logits)
                loss.backward()
                self.optimizer.step()
                self.buffer.add_batch(x_cur, y_cur)
                tot += loss.item()
                nb += 1
            history["loss"].append(tot / max(1, nb))
        self.n_trained += 1
        return history

    def _extra_loss(self, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        return logits.new_zeros(())


def _kd(student_logits: torch.Tensor, teacher_logits: torch.Tensor, T: float) -> torch.Tensor:
    return nn.functional.kl_div(nn.functional.log_softmax(student_logits / T, dim=1),
                                nn.functional.softmax(teacher_logits / T, dim=1), reduction="batchmean") * T * T


class FosterStrategy(ExpansionStrategy):
    """FOSTER [Wang et al., ECCV 2022]: grow, then compress back to one branch.

    Boosting: like dyn_expand (new branch, old one frozen, new-vs-old auxiliary head) plus distillation
    of the previous model's logits on the old classes. Compression: a fresh single-branch student is
    distilled from the 2-branch teacher on the stage data + memory, so the model never keeps growing.
    ADAPTED: FOSTER's logit adjustment and class-balanced distillation weights are left out.
    """

    def __init__(self, *args, kd_weight: float = 1.0, T: float = 2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.kd_weight, self.T = kd_weight, T
        self._fresh = copy.deepcopy(self.model)  # untrained single-branch net: template for students
        self._old_net, self._old_classes = None, []

    def _extra_loss(self, x, logits):
        if self._old_net is None or not self._old_classes:
            return logits.new_zeros(())
        with torch.no_grad():
            t = self._old_net(x)[:, self._old_classes]
        return self.kd_weight * _kd(logits[:, self._old_classes], t, self.T)

    def train_stage(self, stage, train_loader, val_loader=None, epochs=30):
        if self.n_trained == 0:
            return super().train_stage(stage, train_loader, val_loader, epochs)
        self._old_net = copy.deepcopy(self.model).eval()
        self._old_classes = list(self.seen_classes)
        history = super().train_stage(stage, train_loader, val_loader, epochs)  # boosting
        self._old_net = None

        teacher = self.model.eval()
        student = _reset(copy.deepcopy(self._fresh)).to(self.device)
        opt = self.optimizer_cls(student.parameters(), **self.optimizer_kwargs)
        seen = list(self.seen_classes)
        student.train()
        history["compress_loss"] = []
        for _ in range(epochs):
            tot, nb = 0.0, 0
            for batch in train_loader:
                x = batch["x"].to(self.device)
                if len(self.buffer) > 0:
                    xb, _ = self.buffer.sample(len(x))
                    x = torch.cat([x, xb.to(self.device)])
                with torch.no_grad():
                    t = teacher(x)[:, seen]
                opt.zero_grad()
                loss = _kd(student(x)[:, seen], t, self.T)
                loss.backward()
                opt.step()
                tot += loss.item()
                nb += 1
            history["compress_loss"].append(tot / max(1, nb))
        self.model = student
        self.optimizer = opt
        return history
