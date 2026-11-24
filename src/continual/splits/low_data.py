"""Protocol P5: Low-Data Fractions.

Evaluates continual learning vulnerability under severe data scarcity by subsampling
training pump data to fractions in {10%, 25%, 50%}. Test sets remain unchanged.
"""
from typing import List
import numpy as np

from src.continual.splits.base import Fold
from src.continual.splits.group_kfold import generate_p2_splits


def generate_p5_splits(
    labels: np.ndarray,
    esp_ids: np.ndarray,
    fraction: float = 0.25,
    seed: int = 42
) -> List[Fold]:
    """Derives low-data folds from P2 by stratified subsampling of training indices."""
    base_folds = generate_p2_splits(labels, esp_ids, seed=seed)
    p5_folds = []

    for fold in base_folds:
        rng = np.random.RandomState(seed + fold.fold_id)
        train_labels = labels[fold.train_indices]

        # Stratified subsampling per class within training indices
        selected_train_indices = []
        for c in np.unique(train_labels):
            c_indices = fold.train_indices[train_labels == c]
            n_select = max(1, int(len(c_indices) * fraction))
            sampled = rng.choice(c_indices, size=n_select, replace=False)
            selected_train_indices.extend(sampled.tolist())

        p5_fold = Fold(
            protocol=f"P5_{int(fraction*100)}pct",
            fold_id=fold.fold_id,
            seed=seed,
            train_indices=np.array(selected_train_indices, dtype=np.int64),
            val_indices=fold.val_indices,
            test_indices=fold.test_indices,
            train_pumps=fold.train_pumps,
            val_pumps=fold.val_pumps,
            test_pumps=fold.test_pumps
        )
        p5_folds.append(p5_fold)

    return p5_folds
