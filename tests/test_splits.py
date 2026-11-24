"""Unit tests for split protocols, pump isolation, and hash persistence."""
import pytest
import numpy as np

from src.continual.splits.base import Fold, audit_fold_leakage
from src.continual.splits.random_kfold import generate_p1_splits
from src.continual.splits.group_kfold import generate_p2_splits
from src.continual.splits.lopo import generate_p3_splits
from src.continual.splits.low_data import generate_p5_splits
from src.continual.data.espset import ESPset


@pytest.fixture(scope="module")
def espset_data():
    espset = ESPset(load_spectrum=False)
    return espset.labels, espset.esp_ids


def test_p1_leakage_detected(espset_data):
    """Verifies that P1 exhibits inter-pump leakage as expected (leakage baseline)."""
    labels, esp_ids = espset_data
    folds = generate_p1_splits(labels, esp_ids, n_splits=5, seed=42)
    assert len(folds) == 5

    for fold in folds:
        audit = audit_fold_leakage(fold, esp_ids)
        # In random k-fold, every pump appears in both train and test partitions
        assert audit["is_pump_leaked"] is True
        assert len(audit["leaked_pumps_train_test"]) > 0


def test_p2_strict_pump_isolation(espset_data):
    """Verifies that P2 is completely leak-free (zero pump overlap between train/val and test)."""
    labels, esp_ids = espset_data
    folds = generate_p2_splits(labels, esp_ids, seed=42)
    assert len(folds) == 4

    for fold in folds:
        audit = audit_fold_leakage(fold, esp_ids)
        assert audit["is_pump_leaked"] is False
        assert len(audit["leaked_pumps_train_test"]) == 0
        assert len(audit["leaked_pumps_val_test"]) == 0

        # No index overlap
        assert len(set(fold.train_indices).intersection(set(fold.test_indices))) == 0
        assert len(set(fold.val_indices).intersection(set(fold.test_indices))) == 0


def test_p3_lopo_structure(espset_data):
    """Verifies Leave-One-Pump-Out generates 11 isolated single-pump test folds."""
    labels, esp_ids = espset_data
    folds = generate_p3_splits(labels, esp_ids, seed=42)
    assert len(folds) == 11

    for fold in folds:
        assert len(fold.test_pumps) == 1
        assert fold.test_pumps[0] == fold.fold_id
        audit = audit_fold_leakage(fold, esp_ids)
        assert audit["is_pump_leaked"] is False


def test_p5_low_data_subsetting(espset_data):
    """Verifies P5 produces genuine subsamples of training indices."""
    labels, esp_ids = espset_data
    p2_folds = generate_p2_splits(labels, esp_ids, seed=42)
    p5_folds = generate_p5_splits(labels, esp_ids, fraction=0.25, seed=42)

    assert len(p2_folds) == len(p5_folds)
    for p2_f, p5_f in zip(p2_folds, p5_folds):
        assert len(p5_f.train_indices) < len(p2_f.train_indices)
        # All p5 train indices must be contained within p2 train indices
        assert set(p5_f.train_indices).issubset(set(p2_f.train_indices))
        # Test indices must be identical
        assert np.array_equal(p5_f.test_indices, p2_f.test_indices)


def test_fold_save_load_hash_integrity(tmp_path, espset_data):
    """Verifies .npz serialization preserves SHA-256 integrity."""
    labels, esp_ids = espset_data
    folds = generate_p2_splits(labels, esp_ids, seed=42)
    fold = folds[0]

    saved_file = fold.save(output_dir=tmp_path)
    loaded_fold = Fold.load(saved_file)

    assert loaded_fold.sha256_hash == fold.sha256_hash
    assert np.array_equal(loaded_fold.train_indices, fold.train_indices)
    assert np.array_equal(loaded_fold.test_indices, fold.test_indices)
