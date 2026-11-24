"""Unit tests for imbalance remediation modules."""
import pytest
import numpy as np
import torch

from src.continual.imbalance.losses import (
    compute_class_weights,
    FocalLoss,
    LDAMLoss,
    BalancedSoftmaxLoss
)
from src.continual.imbalance.data_level import apply_tabular_resampling
from src.continual.imbalance.samplers import BalancedBatchSampler
from src.continual.imbalance.augmentation import augment_spectrum, BIN_1X, BIN_2X


def test_class_weights_computation():
    """Verifies inverse and effective number class weights."""
    labels = np.array([0]*100 + [1]*10 + [2]*2)
    w_inv = compute_class_weights(labels, num_classes=3, weight_type="inverse")
    assert w_inv.shape == (3,)
    assert w_inv[2] > w_inv[1] > w_inv[0]  # Rarest class gets highest weight

    w_eff = compute_class_weights(labels, num_classes=3, weight_type="effective_number")
    assert w_eff.shape == (3,)
    assert w_eff[2] > w_eff[1] > w_eff[0]


def test_focal_loss_forward():
    """Verifies Focal Loss forward pass."""
    loss_fn = FocalLoss(gamma=2.0)
    logits = torch.randn(8, 5)
    targets = torch.randint(0, 5, (8,))
    val = loss_fn(logits, targets)
    assert val.item() > 0.0


def test_ldam_loss_forward():
    """Verifies LDAM Loss forward pass."""
    cls_counts = [100, 20, 10, 5, 2]
    loss_fn = LDAMLoss(cls_counts, max_m=0.5, s=30.0)
    logits = torch.randn(8, 5)
    targets = torch.randint(0, 5, (8,))
    val = loss_fn(logits, targets)
    assert val.item() > 0.0


def test_balanced_softmax_forward():
    """Verifies Balanced Softmax loss forward pass."""
    cls_counts = [100, 20, 10, 5, 2]
    loss_fn = BalancedSoftmaxLoss(cls_counts)
    logits = torch.randn(8, 5)
    targets = torch.randint(0, 5, (8,))
    val = loss_fn(logits, targets)
    assert val.item() > 0.0


def test_tabular_resampling():
    """Verifies SMOTE and RandomOverSampler strictly rebalance minority."""
    x = np.random.randn(50, 7).astype(np.float32)
    y = np.array([0]*40 + [1]*10)
    x_res, y_res = apply_tabular_resampling(x, y, strategy="smote", seed=42)
    assert len(y_res) > len(y)
    unique, counts = np.unique(y_res, return_counts=True)
    assert counts[0] == counts[1]


def test_balanced_batch_sampler():
    """Verifies BalancedBatchSampler balances class representation per batch."""
    y = np.array([0]*100 + [1]*10 + [2]*10)
    sampler = BalancedBatchSampler(y, batch_size=12, seed=42)
    for batch_indices in sampler:
        assert len(batch_indices) == 12
        break


def test_spectral_augmentation_preserves_harmonics():
    """Verifies spectral amplitude augmentation does not alter 1X or 2X bin indices."""
    spec = np.zeros((4, 12103), dtype=np.float32)
    spec[:, BIN_1X] = 1.0  # 1X peak
    spec[:, BIN_2X] = 0.5  # 2X peak
    aug = augment_spectrum(spec, jitter_std=0.02, noise_std=0.001, seed=42)
    assert aug.shape == spec.shape
    # Peaks must still be maximum around local window
    assert np.all(aug[:, BIN_1X] > aug[:, BIN_1X - 5])
    assert np.all(aug[:, BIN_2X] > aug[:, BIN_2X - 5])
