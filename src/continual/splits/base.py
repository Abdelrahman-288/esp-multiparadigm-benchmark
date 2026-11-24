"""Base classes and utilities for split generation and serialization."""
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from src.continual.utils.paths import get_results_dir


@dataclass
class Fold:
    """Encapsulates sample indices and metadata for a single evaluation fold."""
    protocol: str
    fold_id: int
    seed: int
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray
    train_pumps: List[int]
    val_pumps: List[int]
    test_pumps: List[int]
    sha256_hash: Optional[str] = None

    def __post_init__(self):
        # Convert all indices to sorted 1D numpy int64 arrays
        self.train_indices = np.sort(np.asarray(self.train_indices, dtype=np.int64))
        self.val_indices = np.sort(np.asarray(self.val_indices, dtype=np.int64))
        self.test_indices = np.sort(np.asarray(self.test_indices, dtype=np.int64))
        self.train_pumps = sorted(list(set(self.train_pumps)))
        self.val_pumps = sorted(list(set(self.val_pumps)))
        self.test_pumps = sorted(list(set(self.test_pumps)))

        # Verify no index overlap between train, val, test
        train_set = set(self.train_indices)
        val_set = set(self.val_indices)
        test_set = set(self.test_indices)

        overlap_tv = train_set.intersection(val_set)
        overlap_tt = train_set.intersection(test_set)
        overlap_vt = val_set.intersection(test_set)

        if overlap_tv or overlap_tt or overlap_vt:
            raise ValueError(
                f"Data leakage detected in Fold {self.fold_id}! Overlaps: "
                f"train-val: {len(overlap_tv)}, train-test: {len(overlap_tt)}, val-test: {len(overlap_vt)}"
            )

        # Compute SHA-256 hash of indices for provenance tracking
        if self.sha256_hash is None:
            self.sha256_hash = self.compute_hash()

    def compute_hash(self) -> str:
        """Computes deterministic SHA-256 hash of the fold partitions."""
        hasher = hashlib.sha256()
        hasher.update(self.protocol.encode("utf-8"))
        hasher.update(str(self.fold_id).encode("utf-8"))
        hasher.update(str(self.seed).encode("utf-8"))
        hasher.update(self.train_indices.tobytes())
        hasher.update(self.val_indices.tobytes())
        hasher.update(self.test_indices.tobytes())
        return hasher.hexdigest()

    def save(self, output_dir: Optional[Union[str, Path]] = None) -> Path:
        """Saves fold indices to an immutable .npz file."""
        base_dir = Path(output_dir) if output_dir else get_results_dir() / "splits" / self.protocol
        base_dir.mkdir(parents=True, exist_ok=True)
        file_path = base_dir / f"fold_{self.fold_id}_seed_{self.seed}.npz"

        np.savez_compressed(
            str(file_path),
            protocol=self.protocol,
            fold_id=self.fold_id,
            seed=self.seed,
            train_indices=self.train_indices,
            val_indices=self.val_indices,
            test_indices=self.test_indices,
            train_pumps=np.array(self.train_pumps, dtype=np.int64),
            val_pumps=np.array(self.val_pumps, dtype=np.int64),
            test_pumps=np.array(self.test_pumps, dtype=np.int64),
            sha256_hash=self.sha256_hash
        )
        return file_path

    @classmethod
    def load(cls, file_path: Union[str, Path]) -> "Fold":
        """Loads a saved Fold instance from .npz file."""
        data = np.load(str(file_path))
        fold = cls(
            protocol=str(data["protocol"]),
            fold_id=int(data["fold_id"]),
            seed=int(data["seed"]),
            train_indices=data["train_indices"],
            val_indices=data["val_indices"],
            test_indices=data["test_indices"],
            train_pumps=data["train_pumps"].tolist(),
            val_pumps=data["val_pumps"].tolist(),
            test_pumps=data["test_pumps"].tolist(),
            sha256_hash=str(data["sha256_hash"])
        )
        # Verify hash integrity
        recalculated_hash = fold.compute_hash()
        if recalculated_hash != fold.sha256_hash:
            raise ValueError(f"Hash mismatch in {file_path}! Saved: {fold.sha256_hash}, Recalculated: {recalculated_hash}")
        return fold


def audit_fold_leakage(fold: Fold, esp_ids: np.ndarray) -> Dict[str, Union[bool, int, List[int]]]:
    """Audits whether any physical pumps are leaked between train/val and test."""
    train_pump_set = set(esp_ids[fold.train_indices])
    val_pump_set = set(esp_ids[fold.val_indices])
    test_pump_set = set(esp_ids[fold.test_indices])

    leakage_train_test = sorted(list(train_pump_set.intersection(test_pump_set)))
    leakage_val_test = sorted(list(val_pump_set.intersection(test_pump_set)))

    is_pump_leaked = len(leakage_train_test) > 0 or len(leakage_val_test) > 0

    return {
        "is_pump_leaked": is_pump_leaked,
        "train_pumps": sorted(list(train_pump_set)),
        "val_pumps": sorted(list(val_pump_set)),
        "test_pumps": sorted(list(test_pump_set)),
        "leaked_pumps_train_test": leakage_train_test,
        "leaked_pumps_val_test": leakage_val_test
    }
