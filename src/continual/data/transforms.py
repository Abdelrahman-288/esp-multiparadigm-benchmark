"""Stage-wise data transformations and normalizers.

STRICT ISOLATION GUARANTEE:
Scalers and normalizers are fit ONLY on the current stage's training data.
They never touch validation/test sets or future stages during fitting.
"""
from typing import Optional, Tuple
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler


class StageWiseScaler:
    """Scaler fit strictly on current stage training fold."""

    def __init__(self, scaler_type: str = "standard"):
        self.scaler_type = scaler_type
        if scaler_type == "standard":
            self.scaler = StandardScaler()
        elif scaler_type == "robust":
            self.scaler = RobustScaler()
        elif scaler_type == "minmax":
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown scaler_type: {scaler_type}")
        self.is_fitted = False

    def fit(self, x: np.ndarray) -> "StageWiseScaler":
        self.scaler.fit(x)
        self.is_fitted = True
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Scaler must be fit on training data before transforming.")
        return self.scaler.transform(x).astype(np.float32)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


def compute_spectral_patch(
    spectrum: np.ndarray,
    center_bin: int,
    half_width: int = 64
) -> np.ndarray:
    """Extracts a local spectral window centered at specified harmonic bin with zero-padding if needed."""
    start = max(0, center_bin - half_width)
    end = min(spectrum.shape[-1], center_bin + half_width)
    patch = spectrum[..., start:end]

    # Handle boundary edge padding
    if patch.shape[-1] < (2 * half_width):
        pad_left = max(0, half_width - center_bin)
        pad_right = (2 * half_width) - patch.shape[-1] - pad_left
        patch = np.pad(patch, ((0, 0), (pad_left, pad_right)), mode="edge")
    return patch
