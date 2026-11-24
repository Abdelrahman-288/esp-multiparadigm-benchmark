"""Class-balanced and cost-sensitive mini-batch samplers."""
from typing import Iterator, List, Optional
import numpy as np
import torch
from torch.utils.data import Sampler


class BalancedBatchSampler(Sampler[List[int]]):
    """Samples batches with uniform representation across all currently active classes."""

    def __init__(self, labels: np.ndarray, batch_size: int = 32, seed: int = 42):
        self.labels = np.asarray(labels)
        self.batch_size = batch_size
        self.rng = np.random.RandomState(seed)

        self.classes = np.unique(self.labels)
        self.num_classes = len(self.classes)
        self.samples_per_class = max(1, batch_size // self.num_classes)

        # Pre-group indices by class
        self.class_indices = {c: np.where(self.labels == c)[0] for c in self.classes}
        # Total batches determined by the total dataset size
        self.num_batches = len(self.labels) // batch_size

    def __len__(self) -> int:
        return max(1, self.num_batches)

    def __iter__(self) -> Iterator[List[int]]:
        for _ in range(self.num_batches):
            batch = []
            for c in self.classes:
                indices = self.class_indices[c]
                # Sample with replacement if class size is smaller than samples_per_class
                replace = len(indices) < self.samples_per_class
                sampled = self.rng.choice(indices, size=self.samples_per_class, replace=replace)
                batch.extend(sampled.tolist())

            self.rng.shuffle(batch)
            yield batch[: self.batch_size]
