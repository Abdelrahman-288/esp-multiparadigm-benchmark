"""Unit tests for Phase 2b Continual Learning Baselines."""
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.continual.models.mlp import TabularMLP
from src.continual.scenarios.class_incremental import StageData
from src.continual.methods import build_strategy


@pytest.fixture
def synthetic_stage_data():
    x = torch.randn(20, 7)
    y = torch.randint(0, 3, (20,))
    ds = TensorDataset(x, y)
    loader = DataLoader(
        [{"x": x[i], "y": y[i]} for i in range(len(y))],
        batch_size=4,
        shuffle=True
    )
    stage = StageData(
        stage_id=0,
        stage_classes=[0, 1, 2],
        cumulative_classes=[0, 1, 2],
        train_indices=torch.arange(20).numpy(),
        val_indices=torch.arange(5).numpy(),
        task_test_indices=torch.arange(5).numpy(),
        test_eval_indices=torch.arange(5).numpy()
    )
    return stage, loader


@pytest.mark.parametrize("method_name", [
    "er",
    "balanced_er",
    "der_plus",
    "gdumb",
    "agem",
    "icarl",
    "ewc",
    "online_ewc",
    "si",
    "mas",
    "lwf",
    "lucir"
])
def test_baseline_strategies_train_and_eval(method_name, synthetic_stage_data):
    """Verifies that all 12 baseline CL strategies train and evaluate without exceptions."""
    stage, loader = synthetic_stage_data
    head_type = "cosine" if method_name == "lucir" else "linear"
    model = TabularMLP(in_features=7, latent_dim=32, num_classes=5, head_type=head_type)

    strategy = build_strategy(
        name=method_name,
        model=model,
        buffer_size=10,
        device="cpu",
        seed=42
    )

    # Train 1 epoch on synthetic data
    history = strategy.train_stage(stage, loader, epochs=1)
    assert "loss" in history
    assert len(history["loss"]) == 1

    # Evaluate
    metrics = strategy.evaluate(loader, active_classes=[0, 1, 2])
    assert "macro_f1" in metrics
    assert "balanced_accuracy" in metrics
