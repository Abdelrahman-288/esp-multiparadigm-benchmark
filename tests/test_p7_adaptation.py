"""Unit tests for protocol P7 (few-shot adaptation on the unseen target pump)."""
import copy

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.continual.data.espset import ESPset
from src.continual.methods import build_strategy
from src.continual.models.mlp import TabularMLP
from src.continual.persistence.run_registry import build_experiment_config, compute_run_id
from src.continual.scenarios.class_incremental import StageData
from src.continual.splits.pump_adaptation import generate_p7_splits


def _trained_strategy(method_name):
    torch.manual_seed(0)
    x = torch.randn(40, 7)
    y = torch.randint(0, 3, (40,))
    loader = DataLoader([{"x": x[i], "y": y[i]} for i in range(40)], batch_size=8, shuffle=True)
    stage = StageData(
        stage_id=0, stage_classes=[0, 1, 2], cumulative_classes=[0, 1, 2],
        train_indices=np.arange(40), val_indices=np.arange(5),
        task_test_indices=np.arange(5), test_eval_indices=np.arange(5),
    )
    model = TabularMLP(in_features=7, latent_dim=32, num_classes=5)
    strategy = build_strategy(name=method_name, model=model, buffer_size=12, device="cpu", seed=42)
    strategy.train_stage(stage, loader, epochs=1)
    return strategy


def _shots():
    rng = np.random.RandomState(1)
    # int32 on purpose: numpy's default int on Windows; adapt_few_shot must cope with it
    return rng.randn(15, 7).astype(np.float32), np.repeat([0, 1, 2], 5).astype(np.int32)


@pytest.mark.parametrize("method_name", ["finetune", "er", "der_plus", "lwf"])
def test_head_only_adaptation_freezes_backbone(method_name):
    strategy = _trained_strategy(method_name)
    backbone_before = copy.deepcopy(strategy.model.backbone.state_dict())  # incl. BatchNorm stats
    head_before = copy.deepcopy(strategy.model.head.state_dict())
    x, y = _shots()

    def shot_loss():
        strategy.model.eval()
        with torch.no_grad():
            logits = strategy.model(torch.as_tensor(x))
            return nn.functional.cross_entropy(logits, torch.as_tensor(y, dtype=torch.long)).item()

    loss_before = shot_loss()
    info = strategy.adapt_few_shot(x, y, steps=50, lr=1e-2)

    assert info["adapt_steps"] == 50
    for k, v in strategy.model.backbone.state_dict().items():
        assert torch.equal(v, backbone_before[k]), f"backbone changed: {k}"
    assert any(not torch.equal(v, head_before[k]) for k, v in strategy.model.head.state_dict().items())
    assert shot_loss() < loss_before


def test_icarl_adaptation_updates_class_means_only():
    strategy = _trained_strategy("icarl")
    assert strategy.class_means, "iCaRL should have class means after a stage"
    means_before = {c: m.clone() for c, m in strategy.class_means.items()}
    backbone_before = copy.deepcopy(strategy.model.backbone.state_dict())
    x, y = _shots()

    info = strategy.adapt_few_shot(x, y)

    assert info["adapt_ncm_classes"] == 3
    for c in [0, 1, 2]:
        assert not torch.allclose(strategy.class_means[c], means_before[c])
    for k, v in strategy.model.backbone.state_dict().items():
        assert torch.equal(v, backbone_before[k])


def test_adaptation_with_no_shots_is_a_noop():
    strategy = _trained_strategy("finetune")
    head_before = copy.deepcopy(strategy.model.head.state_dict())
    info = strategy.adapt_few_shot(np.empty((0, 7), np.float32), np.empty(0, np.int64))
    assert info["adapt_steps"] == 0
    for k, v in strategy.model.head.state_dict().items():
        assert torch.equal(v, head_before[k])


def test_p7_splits_shots_come_from_target_pump_only():
    espset = ESPset(load_spectrum=False)
    labels, esp_ids = espset.labels, espset.esp_ids
    folds = generate_p7_splits(labels, esp_ids, shots_per_class=5, seed=42)
    assert len(folds) == 11
    for fold in folds:
        train_p = set(esp_ids[fold.train_indices].tolist())
        test_p = set(esp_ids[fold.test_indices].tolist())
        shot_p = set(esp_ids[fold.val_indices].tolist())
        assert len(test_p) == 1
        assert not train_p & test_p
        assert shot_p == test_p
        assert len(np.intersect1d(fold.val_indices, fold.test_indices)) == 0
        assert len(np.intersect1d(fold.val_indices, fold.train_indices)) == 0


def _five_class_data(n_per_class, seed):
    rng = np.random.RandomState(seed)
    centers = rng.randn(5, 7) * 3.0
    y = np.repeat(np.arange(5), n_per_class)
    x = (centers[y] + rng.randn(len(y), 7)).astype(np.float32)
    return x, y, centers


def test_anchor_keeps_classes_absent_from_shots():
    """Shots only from classes 0 and 1 (like the fold-0 target pump). Without an anchor the head
    drifts away from classes 2-4; with the anchor it keeps recognising them."""
    x_tr, y_tr, centers = _five_class_data(40, seed=0)
    loader = DataLoader([{"x": torch.as_tensor(x_tr[i]), "y": torch.as_tensor(int(y_tr[i]))}
                         for i in range(len(y_tr))], batch_size=16, shuffle=True)
    stage = StageData(stage_id=0, stage_classes=list(range(5)), cumulative_classes=list(range(5)),
                      train_indices=np.arange(len(y_tr)), val_indices=np.arange(5),
                      task_test_indices=np.arange(5), test_eval_indices=np.arange(5))
    rng = np.random.RandomState(1)
    shot_y = np.repeat([0, 1], 5)
    shot_x = (centers[shot_y] + rng.randn(10, 7)).astype(np.float32)
    anchor_y = np.repeat(np.arange(5), 5)
    anchor_x = (centers[anchor_y] + rng.randn(25, 7)).astype(np.float32)
    test_y = np.repeat([2, 3, 4], 30)
    test_x = (centers[test_y] + rng.randn(90, 7)).astype(np.float32)

    def recall_absent(use_anchor):
        torch.manual_seed(0)
        model = TabularMLP(in_features=7, latent_dim=32, num_classes=5)
        strategy = build_strategy(name="finetune", model=model, device="cpu", seed=42)
        strategy.train_stage(stage, loader, epochs=5)
        kwargs = {"anchor_x": anchor_x, "anchor_y": anchor_y} if use_anchor else {}
        strategy.adapt_few_shot(shot_x, shot_y, steps=300, lr=1e-2, **kwargs)
        strategy.model.eval()
        with torch.no_grad():
            pred = strategy.model(torch.as_tensor(test_x)).argmax(dim=-1).numpy()
        return float((pred == test_y).mean())

    without, with_anchor = recall_absent(False), recall_absent(True)
    # measured 2026-11-30: 0.66 without, 1.00 with
    assert without < 0.9, f"expected some collapse without anchor, got {without:.2f}"
    assert with_anchor > without + 0.25, f"anchor did not help: {without:.2f} -> {with_anchor:.2f}"


def test_adaptation_only_changes_p7_run_ids():
    base = dict(method_name="er", protocol="P3", fold_id=0, seed=42, tuned=True, lr=1e-3)
    assert build_experiment_config(**base) == build_experiment_config(**base, adaptation=None)
    p7 = build_experiment_config(**{**base, "protocol": "P7_5shot"}, adaptation={"steps": 100, "lr": 1e-3})
    assert p7["adaptation"] == {"steps": 100, "lr": 1e-3}
    p7_other = build_experiment_config(**{**base, "protocol": "P7_5shot"}, adaptation={"steps": 10, "lr": 1e-3})
    assert compute_run_id(p7) != compute_run_id(p7_other)
