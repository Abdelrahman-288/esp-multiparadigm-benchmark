"""Protocol P1: Stratified Random 5-Fold.

WARNING: LEAKAGE-PRONE REFERENCE ONLY.
Mixes data from identical physical pumps across train and test partitions.
Included strictly to quantify the magnitude of performance inflation caused by inter-pump data leakage.
"""
from typing import List
import numpy as np
from sklearn.model_selection import StratifiedKFold

from src.continual.splits.base import Fold


def generate_p1_splits(
    labels: np.ndarray,
    esp_ids: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
    val_ratio: float = 0.15
) -> List[Fold]:
    """Generates P1 Stratified Random K-Fold splits."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []

    for fold_id, (train_val_idx, test_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        # Further split train_val into train and validation stratified
        rng = np.random.RandomState(seed + fold_id)
        train_val_labels = labels[train_val_idx]

        val_skf = StratifiedKFold(n_splits=int(1.0 / val_ratio), shuffle=True, random_state=seed + fold_id)
        tr_sub_idx, val_sub_idx = next(val_skf.split(train_val_idx, train_val_labels))

        actual_train_idx = train_val_idx[tr_sub_idx]
        actual_val_idx = train_val_idx[val_sub_idx]

        train_pumps = sorted(list(set(esp_ids[actual_train_idx])))
        val_pumps = sorted(list(set(esp_ids[actual_val_idx])))
        test_pumps = sorted(list(set(esp_ids[test_idx])))

        fold = Fold(
            protocol="P1",
            fold_id=fold_id,
            seed=seed,
            train_indices=actual_train_idx,
            val_indices=actual_val_idx,
            test_indices=test_idx,
            train_pumps=train_pumps,
            val_pumps=val_pumps,
            test_pumps=test_pumps
        )
        folds.append(fold)

    return folds
