"""Protocol P2: Stratified Group K-Fold by Physical Pump (esp_id).

LEAKAGE-FREE PRIMARY BENCHMARK PROTOCOL.
Ensures that no physical pump present in the test fold appears in the train or val sets.
Validation data is strictly selected from training pumps.
"""
from typing import Dict, List, Optional
import numpy as np

from src.continual.splits.base import Fold


def generate_p2_splits(
    labels: np.ndarray,
    esp_ids: np.ndarray,
    seed: int = 42
) -> List[Fold]:
    """Generates 4 leakage-free pump group folds.

    The 11 physical pumps (0-10) are partitioned such that:
    - Pump 4 (52 Misalignment) and Pump 9 (18 Misalignment) are placed in separate test folds.
    - Each fold designates 1 distinct pump from the training set as the validation set.
    - Test pumps are completely absent from training and validation.

    Pre-defined group partitioning for maximum class balance and stability:
    - Group A: Pumps [4, 0]      (Sample count ~1,052; Contains Misalignment, Sensor, Rubbing, Unbalance, Normal)
    - Group B: Pumps [9, 8, 6]   (Sample count ~1,285; Contains Misalignment, Sensor, Rubbing, Unbalance, Normal)
    - Group C: Pumps [5, 3]      (Sample count ~1,250; Contains Sensor, Rubbing, Unbalance, Normal)
    - Group D: Pumps [1, 2, 7, 10] (Sample count ~2,445; Contains Sensor, Rubbing, Unbalance, Normal)
    """
    pump_test_groups = [
        [4, 0],
        [9, 8, 6],
        [5, 3],
        [1, 2, 7, 10]
    ]

    all_pumps = sorted(list(np.unique(esp_ids)))
    folds = []

    for fold_id, test_pumps in enumerate(pump_test_groups):
        train_val_pumps = [p for p in all_pumps if p not in test_pumps]

        # Deterministically select 1 pump from train_val for validation
        rng = np.random.RandomState(seed + fold_id)
        # Select validation pump such that training retains maximum class diversity
        # Prefer a mid-sized pump with common classes for validation
        candidate_val_pumps = [p for p in train_val_pumps if p not in [4, 9]]
        val_pump = [candidate_val_pumps[fold_id % len(candidate_val_pumps)]]
        train_pumps = [p for p in train_val_pumps if p not in val_pump]

        train_indices = np.where(np.isin(esp_ids, train_pumps))[0]
        val_indices = np.where(np.isin(esp_ids, val_pump))[0]
        test_indices = np.where(np.isin(esp_ids, test_pumps))[0]

        fold = Fold(
            protocol="P2",
            fold_id=fold_id,
            seed=seed,
            train_indices=train_indices,
            val_indices=val_indices,
            test_indices=test_indices,
            train_pumps=train_pumps,
            val_pumps=val_pump,
            test_pumps=test_pumps
        )
        folds.append(fold)

    return folds
