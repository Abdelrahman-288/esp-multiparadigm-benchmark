"""Unit tests for Class-Incremental scenarios (S1, S2) and stage boundaries."""
import pytest
import numpy as np

from src.continual.splits.group_kfold import generate_p2_splits
from src.continual.scenarios.class_incremental import (
    get_canonical_s1_scenario,
    get_s2_permutations
)
from src.continual.data.espset import ESPset


@pytest.fixture(scope="module")
def sample_fold_and_labels():
    espset = ESPset(load_spectrum=False)
    folds = generate_p2_splits(espset.labels, espset.esp_ids, seed=42)
    return folds[0], espset.labels


def test_s1_canonical_stages(sample_fold_and_labels):
    """Verifies S1 canonical: [Normal, Unbalance, Sensor] -> [Rubbing] -> [Misalignment]."""
    fold, labels = sample_fold_and_labels
    s1 = get_canonical_s1_scenario(fold, labels)

    assert len(s1) == 3
    # Stage 0
    st0 = s1[0]
    assert st0.stage_classes == [0, 1, 2]
    assert st0.cumulative_classes == [0, 1, 2]
    assert set(labels[st0.train_indices]).issubset({0, 1, 2})

    # Stage 1
    st1 = s1[1]
    assert st1.stage_classes == [3]
    assert st1.cumulative_classes == [0, 1, 2, 3]
    assert set(labels[st1.train_indices]).issubset({3})

    # Stage 2
    st2 = s1[2]
    assert st2.stage_classes == [4]
    assert st2.cumulative_classes == [0, 1, 2, 3, 4]
    assert set(labels[st2.train_indices]).issubset({4})

    # Cumulative evaluation test set expansion
    assert len(st0.test_eval_indices) <= len(st1.test_eval_indices) <= len(st2.test_eval_indices)


def test_s2_permutations_coverage(sample_fold_and_labels):
    """Verifies S2 produces expected class order configurations."""
    fold, labels = sample_fold_and_labels
    permutations = get_s2_permutations(fold, labels)

    assert "S2_misalignment_first" in permutations
    assert "S2_single_class_5stages" in permutations

    mis_first = permutations["S2_misalignment_first"]
    assert 4 in mis_first[0].stage_classes  # Misalignment in initial stage
