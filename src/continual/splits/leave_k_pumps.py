"""Protocol P4: Leave-K-Pumps-Out Repeated."""
from typing import List
import numpy as np

from src.continual.splits.base import Fold


def generate_p4_splits(
    labels: np.ndarray,
    esp_ids: np.ndarray,
    k_pumps: int = 3,
    n_repeats: int = 5,
    seed: int = 42
) -> List[Fold]:
    """Generates repeated Leave-K-Pumps-Out holdout partitions."""
    all_pumps = np.array(sorted(list(np.unique(esp_ids))))
    rng = np.random.RandomState(seed)
    folds = []

    for fold_id in range(n_repeats):
        # Permute pumps
        permuted = rng.permutation(all_pumps)
        test_pumps = sorted(permuted[:k_pumps].tolist())
        remaining = permuted[k_pumps:]

        # One validation pump from remaining
        val_pump = [remaining[0]]
        train_pumps = sorted(remaining[1:].tolist())

        train_indices = np.where(np.isin(esp_ids, train_pumps))[0]
        val_indices = np.where(np.isin(esp_ids, val_pump))[0]
        test_indices = np.where(np.isin(esp_ids, test_pumps))[0]

        fold = Fold(
            protocol="P4",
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
