"""Protocol P3: Leave-One-Pump-Out (LOPO).

11 folds, each evaluating generalizability to exactly one unseen physical pump.
CRITICAL EVALUATION RULE:
In folds where the held-out pump lacks a fault class (e.g. pumps 0, 1, 2, 3, 5, 6, 7, 8, 10 lack Misalignment),
that class's recall is mathematically undefined (0/0) and MUST be recorded as NaN / masked, never 0 or 1.
"""
from typing import List
import numpy as np

from src.continual.splits.base import Fold


def generate_p3_splits(
    labels: np.ndarray,
    esp_ids: np.ndarray,
    seed: int = 42
) -> List[Fold]:
    """Generates 11 Leave-One-Pump-Out folds."""
    all_pumps = sorted(list(np.unique(esp_ids)))
    folds = []

    for test_pump in all_pumps:
        remaining_pumps = [p for p in all_pumps if p != test_pump]

        # Select validation pump deterministically from remaining pumps
        # Avoid picking pump 4 or 9 as val if only one of them is in remaining (keep Misalignment in train)
        candidate_val = [p for p in remaining_pumps if p not in [4, 9]]
        val_pump = [candidate_val[test_pump % len(candidate_val)]]
        train_pumps = [p for p in remaining_pumps if p not in val_pump]

        train_indices = np.where(np.isin(esp_ids, train_pumps))[0]
        val_indices = np.where(np.isin(esp_ids, val_pump))[0]
        test_indices = np.where(esp_ids == test_pump)[0]

        fold = Fold(
            protocol="P3",
            fold_id=test_pump,
            seed=seed,
            train_indices=train_indices,
            val_indices=val_indices,
            test_indices=test_indices,
            train_pumps=train_pumps,
            val_pumps=val_pump,
            test_pumps=[test_pump]
        )
        folds.append(fold)

    return folds
