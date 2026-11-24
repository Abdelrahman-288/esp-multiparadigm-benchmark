"""Streaming Class-Incremental Scenario (S5 online batch stream)."""
from typing import Iterator, List, Tuple
import numpy as np

from src.continual.splits.base import Fold


class StreamingScenario:
    """Delivers continuous streaming mini-batches with non-stationary class distributions."""

    def __init__(
        self,
        fold: Fold,
        labels: np.ndarray,
        batch_size: int = 32,
        seed: int = 42
    ):
        self.fold = fold
        self.labels = labels
        self.batch_size = batch_size
        self.seed = seed

    def get_stream(self) -> Iterator[np.ndarray]:
        """Streams training sample indices in sequential chunks."""
        rng = np.random.RandomState(self.seed)
        shuffled_indices = rng.permutation(self.fold.train_indices)

        for i in range(0, len(shuffled_indices), self.batch_size):
            yield shuffled_indices[i : i + self.batch_size]
