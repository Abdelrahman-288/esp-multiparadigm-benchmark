"""Expert Gate [Aljundi et al., CVPR 2017]: one expert network per stage plus a gate that picks the expert.

Per stage: a small undercomplete autoencoder is trained on that stage's inputs, and an expert classifier
is trained on that stage's data, starting from the most related earlier expert (the one whose autoencoder
reconstructs the new data best), as in the paper. At test time each sample goes to the expert whose
autoencoder reconstructs it best; the expert predicts among its own stage's classes. No task ID is needed.
Routing uses the raw reconstruction error, as in the paper. (Dividing each gate's error by its own mean
training error was tried on 2026-12-05 and sent 84% of Normal validation samples to the Misalignment gate.)
A stage with a single class (S1 stages 1 and 2) has a trivial expert: the gate's choice is the prediction.

ADAPTED: the autoencoder works on sigmoid(scaled inputs) instead of sigmoid(pretrained CNN features), and routing is a
hard argmin of reconstruction error. No replay memory: Expert Gate is a pure architecture method.
The P7 head-only recipe does not apply (there is no single head), so Expert Gate is not run on P7.
"""
import copy
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.continual.methods.architecture.expansion import _reset
from src.continual.methods.base import BaseCLStrategy
from src.continual.scenarios.class_incremental import StageData

_OFF = -1e4  # logit for classes outside the chosen expert (finite, so softmax stays defined)


class ExpertGateNet(nn.Module):
    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.experts = nn.ModuleList()
        self.gates = nn.ModuleList()
        self.classes: List[List[int]] = []
        self.num_classes = num_classes

    def gate_errors(self, x: torch.Tensor) -> torch.Tensor:
        f = torch.sigmoid(x.flatten(1))
        return torch.stack([((g(f) - f) ** 2).mean(1) for g in self.gates], dim=1)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        choice = self.gate_errors(x).argmin(1)
        out = x.new_full((len(x), self.num_classes), _OFF)
        for k, (expert, cls) in enumerate(zip(self.experts, self.classes)):
            m = choice == k
            if not m.any():
                continue
            rows = x.new_full((int(m.sum()), self.num_classes), _OFF)
            if len(cls) == 1:
                rows[:, cls[0]] = 0.0
            else:
                rows[:, cls] = expert(x[m])[:, cls]
            out[m] = rows
        return out


class ExpertGateStrategy(BaseCLStrategy):
    def __init__(
        self,
        model: nn.Module,
        optimizer_cls: Any,
        optimizer_kwargs: Dict[str, Any],
        criterion: nn.Module = nn.CrossEntropyLoss(),
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        super().__init__(ExpertGateNet(), None, criterion, device=device, fidelity_label="ADAPTED")
        self._fresh = copy.deepcopy(model)  # untrained template for the first expert
        self.optimizer_cls = optimizer_cls
        self.optimizer_kwargs = optimizer_kwargs

    def _fit(self, module: nn.Module, loader: DataLoader, epochs: int, loss_fn) -> List[float]:
        opt = self.optimizer_cls(module.parameters(), **self.optimizer_kwargs)
        module.train()
        hist = []
        for _ in range(epochs):
            tot, nb = 0.0, 0
            for batch in loader:
                x, y = batch["x"].to(self.device), batch["y"].to(self.device)
                opt.zero_grad()
                loss = loss_fn(module, x, y)
                loss.backward()
                opt.step()
                tot += loss.item()
                nb += 1
            hist.append(tot / max(1, nb))
        module.eval()
        return hist

    def train_stage(
        self,
        stage: StageData,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 30,
    ) -> Dict[str, Any]:
        net: ExpertGateNet = self.model
        xs, ys = zip(*[(b["x"], b["y"]) for b in train_loader])
        x_all, y_all = torch.cat(xs).to(self.device), torch.cat(ys)
        classes = sorted(set(y_all.tolist()))
        d = x_all[0].numel()

        # Expert starts from the most related earlier expert (lowest reconstruction error on the new data).
        net.eval()
        if len(net.experts) > 0:
            with torch.no_grad():
                related = int(net.gate_errors(x_all).mean(0).argmin())
            expert = copy.deepcopy(net.experts[related])
        else:
            expert = _reset(copy.deepcopy(self._fresh)).to(self.device)

        h = max(2, d // 2)
        # As in the paper: sigmoid on the input and the output, so the gate cannot rebuild far-away data
        # by linear extrapolation.
        gate = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, d), nn.Sigmoid()).to(self.device)
        sq = lambda g, x: ((g(torch.sigmoid(x.flatten(1))) - torch.sigmoid(x.flatten(1))) ** 2)
        history = {"gate_loss": self._fit(gate, train_loader, epochs, lambda g, x, y: sq(g, x).mean())}
        if len(classes) > 1:
            history["loss"] = self._fit(expert, train_loader, epochs, lambda e, x, y: self.criterion(e(x), y))

        net.gates.append(gate)
        net.experts.append(expert)
        net.classes.append(classes)
        self.current_stage = stage.stage_id
        self.seen_classes = sorted(set(self.seen_classes) | set(classes))
        return history
