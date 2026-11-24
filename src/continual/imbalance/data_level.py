"""Data-level resampling strategies for tabular vibration indicators.

STRICT ISOLATION & PROVENANCE RULES:
1. Resampling is applied strictly to the CURRENT stage training data inside the fold.
2. Synthetic samples (from SMOTE/ADASYN) STAY OUT of the episodic replay buffer.
   Only genuine recorded physical samples enter episodic memory.
"""
from typing import Tuple
import numpy as np
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler


def apply_tabular_resampling(
    x: np.ndarray,
    y: np.ndarray,
    strategy: str = "smote",
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Applies data-level balancing to tabular feature arrays.

    Args:
        x: Tabular features (N, 7)
        y: Labels (N,)
        strategy: 'none', 'smote', 'borderline_smote', 'adasyn', 'random_over', 'random_under'
        seed: Random seed for reproducibility

    Returns:
        (x_resampled, y_resampled)
    """
    if strategy in ["none", None]:
        return x, y

    unique_classes, counts = np.unique(y, return_counts=True)
    if len(unique_classes) <= 1:
        # Cannot oversample single-class stage
        return x, y

    min_samples = counts.min()
    # K-neighbors for SMOTE cannot exceed min_samples - 1
    k_neighbors = min(5, max(1, min_samples - 1))

    if strategy == "smote":
        resampler = SMOTE(k_neighbors=k_neighbors, random_state=seed)
    elif strategy == "borderline_smote":
        resampler = BorderlineSMOTE(k_neighbors=k_neighbors, random_state=seed)
    elif strategy == "adasyn":
        resampler = ADASYN(n_neighbors=k_neighbors, random_state=seed)
    elif strategy == "random_over":
        resampler = RandomOverSampler(random_state=seed)
    elif strategy == "random_under":
        resampler = RandomUnderSampler(random_state=seed)
    else:
        raise ValueError(f"Unknown resampling strategy: {strategy}")

    try:
        x_res, y_res = resampler.fit_resample(x, y)
        return x_res.astype(np.float32), y_res.astype(np.int64)
    except Exception as e:
        print(f"Resampling failed ({e}). Returning original data.")
        return x, y
