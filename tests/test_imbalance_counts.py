"""Step 5B fix: for ER, class counts for loss weights include the replay memory."""
import numpy as np
import torch

from src.continual.imbalance.losses import compute_class_weights
from src.continual.methods.replay.buffers import ClassBalancedBuffer, ReservoirBuffer, memory_labels
from src.continual.persistence.run_registry import build_experiment_config, compute_run_id


def test_memory_labels_both_buffer_types():
    for buf in (ReservoirBuffer(max_size=10, seed=0), ClassBalancedBuffer(max_size=10, seed=0)):
        buf.add_batch(torch.randn(6, 7), torch.tensor([0, 0, 0, 1, 1, 2]))
        assert sorted(memory_labels(buf).tolist()) == sorted(int(y) for y in memory_labels(buf))
        assert set(memory_labels(buf).tolist()) == {0, 1, 2}


def test_single_class_stage_weights_need_memory():
    stage = np.full(18, 4)  # S1 stage 2: Misalignment only
    assert torch.allclose(compute_class_weights(stage), torch.ones(5))  # the bug: plain CE
    w = compute_class_weights(np.concatenate([stage, np.array([0] * 30 + [3] * 2)]))
    assert w[3] > w[4] > w[0]  # with memory: rare Rubbing up-weighted, big Normal down-weighted


def test_run_id_changes_only_for_er_count_based():
    base = dict(protocol="P3", fold_id=0, seed=42, tuned=True, lr=1e-3)
    er_ce = build_experiment_config("er", imbalance_strategy="balanced_ce", **base)
    assert er_ce["imbalance_counts"] == "stage+memory"
    for m, s in [("er", "none"), ("er", "focal"), ("er", "balanced_sampler"), ("gdumb", "balanced_ce"),
                 ("cumulative", "ldam")]:
        assert "imbalance_counts" not in build_experiment_config(m, imbalance_strategy=s, **base)
    cfg = build_experiment_config("er", imbalance_strategy="balanced_ce", **base)
    cfg.pop("imbalance_counts")
    assert compute_run_id(cfg) != compute_run_id(er_ce)
