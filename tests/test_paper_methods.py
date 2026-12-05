"""Unit tests for the 6 published continual learning paper reproduction methods."""
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.continual.models.mlp import TabularMLP
from src.continual.persistence.run_registry import get_method_fidelity
from src.continual.scenarios.class_incremental import StageData
from src.continual.methods import build_strategy


@pytest.fixture
def synthetic_cl_batch():
    x = torch.randn(20, 7)
    y = torch.randint(0, 3, (20,))
    loader = DataLoader(
        [{"x": x[i], "y": y[i]} for i in range(len(y))],
        batch_size=4,
        shuffle=True
    )
    stage = StageData(
        stage_id=1,
        stage_classes=[3],
        cumulative_classes=[0, 1, 2, 3],
        train_indices=torch.arange(20).numpy(),
        val_indices=torch.arange(5).numpy(),
        task_test_indices=torch.arange(5).numpy(),
        test_eval_indices=torch.arange(5).numpy()
    )
    return stage, loader


@pytest.mark.parametrize("paper_method", [
    "asbr_cl",
    "dggn_fscfd",
    "risca_replay",
    "scil",
    "uciln",
    "cir_buffer"
])
def test_paper_methods_execution(paper_method, synthetic_cl_batch):
    """Verifies that each reproduced paper method executes train_stage and evaluate cleanly."""
    stage, loader = synthetic_cl_batch
    model = TabularMLP(in_features=7, latent_dim=32, num_classes=5)

    strategy = build_strategy(
        name=paper_method,
        model=model,
        buffer_size=10,
        device="cpu",
        seed=42
    )

    assert strategy.fidelity_label == get_method_fidelity(paper_method)

    # Train 1 epoch
    history = strategy.train_stage(stage, loader, epochs=1)
    assert "loss" in history
    assert len(history["loss"]) == 1

    # Evaluate
    metrics = strategy.evaluate(loader, active_classes=[0, 1, 2, 3])
    assert "macro_f1" in metrics
    assert "balanced_accuracy" in metrics
