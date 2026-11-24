"""Unit tests for ESPset data loading, memory mapping, and transforms."""
import pytest
import numpy as np
import torch
from pathlib import Path

from src.continual.utils.paths import get_data_dir
from src.continual.data.espset import (
    ESPset,
    ESPsetDataset,
    get_espset_dataloader,
    CLASS_NAMES,
    BIN_1X,
    BIN_2X
)
from src.continual.data.transforms import StageWiseScaler, compute_spectral_patch


def test_espset_tabular_loading():
    """Verifies features.csv loads with expected shape and without NaNs."""
    espset = ESPset(load_spectrum=False)
    assert len(espset) == 6032
    assert espset.features.shape == (6032, 7)
    assert espset.labels.shape == (6032,)
    assert espset.esp_ids.shape == (6032,)
    assert np.isnan(espset.features).sum() == 0
    assert len(np.unique(espset.esp_ids)) == 11
    assert len(np.unique(espset.labels)) == 5


def test_espset_spectrum_mmap():
    """Verifies spectrum.npy memory-maps correctly with expected float32 shape."""
    data_dir = get_data_dir()
    if not (data_dir / "spectrum.npy").exists():
        pytest.skip("spectrum.npy not found")

    espset = ESPset(load_spectrum=True)
    assert espset.spectrum.shape == (6032, 12103)
    assert espset.spectrum.dtype == np.float32

    # Test band-reduced extraction around 1X and 2X
    sample_indices = np.array([0, 1, 2])
    bands = espset.extract_band_reduced_spectrum(indices=sample_indices, window_half_width=64)
    assert bands.shape == (3, 256)

    # Test harmonic patches extraction (5 patches)
    patches = espset.extract_harmonic_patches(indices=sample_indices, patch_width=128)
    assert patches.shape == (3, 5, 128)


def test_stage_wise_scaler_strict_isolation():
    """Verifies scaler does not leak or transform before fitting."""
    scaler = StageWiseScaler(scaler_type="standard")
    dummy_train = np.random.randn(100, 7).astype(np.float32) * 5.0 + 10.0
    dummy_test = np.random.randn(50, 7).astype(np.float32)

    with pytest.raises(RuntimeError):
        scaler.transform(dummy_test)

    scaler.fit(dummy_train)
    transformed_train = scaler.transform(dummy_train)
    assert np.allclose(transformed_train.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(transformed_train.std(axis=0), 1.0, atol=1e-5)


def test_espset_pytorch_dataset():
    """Verifies PyTorch Dataset and DataLoader integration."""
    x = np.random.randn(20, 7).astype(np.float32)
    y = np.random.randint(0, 5, size=(20,))
    ds = ESPsetDataset(x, y)
    assert len(ds) == 20
    item = ds[0]
    assert "x" in item and "y" in item
    assert isinstance(item["x"], torch.Tensor)
    assert isinstance(item["y"], torch.Tensor)

    loader = get_espset_dataloader(ds, batch_size=4, shuffle=False)
    batch = next(iter(loader))
    assert batch["x"].shape == (4, 7)
    assert batch["y"].shape == (4,)
