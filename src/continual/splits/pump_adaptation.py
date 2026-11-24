"""Protocol P7: Per-Pump Few-Shot Calibration / Adaptation."""
from typing import List
import numpy as np

from src.continual.splits.base import Fold
from src.continual.splits.lopo import generate_p3_splits


def generate_p7_splits(
    labels: np.ndarray,
    esp_ids: np.ndarray,
    shots_per_class: int = 5,
    seed: int = 42
) -> List[Fold]:
    """Derives P7 adaptation folds from P3 LOPO.

    A few shots (e.g. 5 samples per class) from the unseen target pump are partitioned
    into a calibration/adaptation split, and remaining target pump instances serve as test.
    """
    base_lopo = generate_p3_splits(labels, esp_ids, seed=seed)
    p7_folds = []

    for fold in base_lopo:
        rng = np.random.RandomState(seed + fold.fold_id)
        test_labels = labels[fold.test_indices]

        adapt_indices = []
        eval_test_indices = []

        for c in np.unique(test_labels):
            c_indices = fold.test_indices[test_labels == c]
            if len(c_indices) > shots_per_class:
                perm = rng.permutation(c_indices)
                adapt_indices.extend(perm[:shots_per_class].tolist())
                eval_test_indices.extend(perm[shots_per_class:].tolist())
            else:
                # If class has fewer samples than shots, reserve at least 1 for evaluation
                n_adapt = max(1, len(c_indices) // 2)
                perm = rng.permutation(c_indices)
                adapt_indices.extend(perm[:n_adapt].tolist())
                eval_test_indices.extend(perm[n_adapt:].tolist())

        p7_fold = Fold(
            protocol=f"P7_{shots_per_class}shot",
            fold_id=fold.fold_id,
            seed=seed,
            train_indices=fold.train_indices,
            val_indices=np.array(adapt_indices, dtype=np.int64),  # Validation/Adaptation split
            test_indices=np.array(eval_test_indices, dtype=np.int64),
            train_pumps=fold.train_pumps,
            val_pumps=fold.test_pumps,  # Same target pump for calibration
            test_pumps=fold.test_pumps
        )
        p7_folds.append(p7_fold)

    return p7_folds
