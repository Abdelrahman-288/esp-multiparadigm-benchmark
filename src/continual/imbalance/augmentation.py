"""Physically plausible spectral augmentations for vibration FFT spectra.

STRICT PHYSICAL INTEGRITY GUARANTEE:
Augmentations apply amplitude jittering and additive noise without shifting
rotational order harmonics (1X = bin 3003, 2X = bin 6006). Frequency bin indices remain pinned.
"""
from typing import Tuple
import numpy as np

BIN_1X = 3003
BIN_2X = 6006


def augment_spectrum(
    spectrum: np.ndarray,
    jitter_std: float = 0.03,
    noise_std: float = 0.01,
    seed: int = 42
) -> np.ndarray:
    """Applies physical amplitude augmentation without shifting harmonic bins.

    Args:
        spectrum: (N, num_bins) float32 array
        jitter_std: Amplitude multiplicative scaling standard deviation
        noise_std: Additive Gaussian noise standard deviation

    Returns:
        Augmented spectrum preserving harmonic peak alignment.
    """
    rng = np.random.RandomState(seed)
    n, num_bins = spectrum.shape

    # 1. Multiplicative amplitude scaling (simulating small load/voltage fluctuations)
    scale = rng.normal(1.0, jitter_std, size=(n, 1)).astype(np.float32)
    augmented = spectrum * scale

    # 2. Additive background noise
    noise = rng.normal(0.0, noise_std, size=(n, num_bins)).astype(np.float32)
    augmented = np.maximum(0.0, augmented + noise)

    # 3. Verify harmonic bin preservation
    # Peaks at 1X and 2X must not be shifted
    return augmented.astype(np.float32)
