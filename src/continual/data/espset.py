"""Memory-mapped dataset loader and representation extractors for ESPset.

[Pellegrini et al. 2024, ESPset, Mendeley Data V3, DOI 10.17632/m268jsw339.3]
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from src.continual.utils.paths import get_data_dir

# Canonical Class Label Mapping
CLASS_NAMES: List[str] = [
    "Normal",
    "Unbalance",
    "Faulty sensor",
    "Rubbing",
    "Misalignment"
]

LABEL_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
ID_TO_LABEL: Dict[int, str] = {i: name for i, name in enumerate(CLASS_NAMES)}

TABULAR_FEATURE_COLS: List[str] = [
    "median(8,13)",
    "rms(98,102)",
    "median(98,102)",
    "peak1x",
    "peak2x",
    "a",
    "b"
]

# Order-normalized harmonic bin coordinates
BIN_1X = 3003
BIN_2X = 6006


class ESPset:
    """Core container managing tabular features and memory-mapped spectra."""

    def __init__(
        self,
        data_dir: Optional[Union[str, Path]] = None,
        load_spectrum: bool = True
    ):
        self.data_dir = Path(data_dir) if data_dir else get_data_dir()
        self.features_path = self.data_dir / "features.csv"
        self.spectrum_npy_path = self.data_dir / "spectrum.npy"

        if not self.features_path.exists():
            raise FileNotFoundError(f"Missing features.csv at {self.features_path}")

        # Load tabular features
        self.df = pd.read_csv(self.features_path, sep=";")
        self.df["label_id"] = self.df["label"].map(LABEL_TO_ID)

        # Tabular feature matrix (float32, 6032 x 7)
        self.features = self.df[TABULAR_FEATURE_COLS].values.astype(np.float32)
        self.labels = self.df["label_id"].values.astype(np.int64)
        self.esp_ids = self.df["esp_id"].values.astype(np.int64)
        self.sample_ids = self.df["id"].values.astype(np.int64)

        # Memory-mapped spectrum (read-only)
        self.spectrum = None
        if load_spectrum:
            if not self.spectrum_npy_path.exists():
                raise FileNotFoundError(
                    f"spectrum.npy not found at {self.spectrum_npy_path}. "
                    "Run src/continual/data/convert_spectrum.py to generate it from spectrum.csv."
                )
            self.spectrum = np.load(str(self.spectrum_npy_path), mmap_mode="r")

    def __len__(self) -> int:
        return len(self.df)

    def extract_band_reduced_spectrum(
        self,
        indices: Optional[np.ndarray] = None,
        window_half_width: int = 128
    ) -> np.ndarray:
        """Extracts localized frequency bands around 1X (bin 3003) and 2X (bin 6006) harmonics.

        Returns:
            Concatenated band array of shape (N, 4 * window_half_width)
        """
        if self.spectrum is None:
            raise RuntimeError("Spectrum memory-map not loaded.")

        target_indices = np.arange(len(self)) if indices is None else indices

        band_1x = self.spectrum[target_indices, BIN_1X - window_half_width : BIN_1X + window_half_width]
        band_2x = self.spectrum[target_indices, BIN_2X - window_half_width : BIN_2X + window_half_width]

        return np.concatenate([band_1x, band_2x], axis=-1).astype(np.float32)

    def extract_harmonic_patches(
        self,
        indices: Optional[np.ndarray] = None,
        patch_width: int = 128
    ) -> np.ndarray:
        """Extracts 5 tokenized harmonic patches for Transformer representation (Representation C).

        Patches:
        1. Low frequency baseline: bins 0 to 128
        2. Order band ~0.5X: bins 1436 to 1564
        3. 1X Harmonic: centered at bin 3003 (2939 to 3067)
        4. Order band ~1.5X: bins 4439 to 4567
        5. 2X Harmonic: centered at bin 6006 (5942 to 6070)

        Returns:
            Array of shape (N, 5, patch_width)
        """
        if self.spectrum is None:
            raise RuntimeError("Spectrum memory-map not loaded.")

        target_indices = np.arange(len(self)) if indices is None else indices
        hw = patch_width // 2

        centers = [hw, 1500, BIN_1X, 4500, BIN_2X]
        patches = []
        for c in centers:
            start = max(0, c - hw)
            end = start + patch_width
            patch = self.spectrum[target_indices, start:end]
            patches.append(patch[:, np.newaxis, :])

        return np.concatenate(patches, axis=1).astype(np.float32)


class ESPsetDataset(Dataset):
    """PyTorch Dataset for ESPset under any chosen representation modality."""

    def __init__(
        self,
        x: Union[np.ndarray, torch.Tensor],
        y: Union[np.ndarray, torch.Tensor],
        esp_ids: Optional[Union[np.ndarray, torch.Tensor]] = None,
        sample_ids: Optional[Union[np.ndarray, torch.Tensor]] = None,
        transform=None
    ):
        self.x = torch.as_tensor(x, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)
        self.esp_ids = torch.as_tensor(esp_ids, dtype=torch.long) if esp_ids is not None else None
        self.sample_ids = torch.as_tensor(sample_ids, dtype=torch.long) if sample_ids is not None else None
        self.transform = transform

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.x[idx]
        if self.transform is not None:
            sample = self.transform(sample)

        item = {
            "x": sample,
            "y": self.y[idx]
        }
        if self.esp_ids is not None:
            item["esp_id"] = self.esp_ids[idx]
        if self.sample_ids is not None:
            item["id"] = self.sample_ids[idx]
        return item


def get_espset_dataloader(
    dataset: Dataset,
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 0,
    drop_last: bool = False
) -> DataLoader:
    """Builds standard PyTorch DataLoader.

    Training loaders (shuffle=True) drop the last batch only when it would hold exactly 1 sample:
    the models use BatchNorm, which cannot train on a batch of 1. Because the data is reshuffled every
    epoch, a different single sample is skipped each epoch. Any run this changes would previously have
    crashed, so no completed run is affected.
    """
    n = len(dataset)
    if shuffle and not drop_last and n > batch_size and n % batch_size == 1:
        drop_last = True
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=torch.cuda.is_available()
    )
