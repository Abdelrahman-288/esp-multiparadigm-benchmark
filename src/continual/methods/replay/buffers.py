"""Replay Buffers: Reservoir Sampling, Class-Balanced, and Minority-Guaranteed."""
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch


class ReservoirBuffer:
    """Standard Reservoir Sampling Buffer (Experience Replay).

    Every incoming sample has equal probability of entering the buffer,
    leading to an unbiased sample of the history.
    NOTE: Under 68:1 class imbalance, reservoir sampling causes severe starvation of rare classes!
    """

    def __init__(self, max_size: int = 50, seed: int = 42):
        self.max_size = max_size
        self.rng = np.random.RandomState(seed)
        self.num_seen = 0

        self.buffer_x: List[torch.Tensor] = []
        self.buffer_y: List[torch.Tensor] = []

    def __len__(self) -> int:
        return len(self.buffer_y)

    def add_sample(self, x: torch.Tensor, y: torch.Tensor):
        """Adds a single sample (x, y) to reservoir buffer."""
        x_cpu = x.detach().cpu()
        y_cpu = y.detach().cpu()

        if len(self.buffer_y) < self.max_size:
            self.buffer_x.append(x_cpu)
            self.buffer_y.append(y_cpu)
        else:
            # Reservoir replacement rule
            idx = self.rng.randint(0, self.num_seen + 1)
            if idx < self.max_size:
                self.buffer_x[idx] = x_cpu
                self.buffer_y[idx] = y_cpu

        self.num_seen += 1

    def add_batch(self, x: torch.Tensor, y: torch.Tensor):
        for i in range(len(y)):
            self.add_sample(x[i], y[i])

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Samples a mini-batch uniformly at random from the buffer."""
        n = len(self.buffer_y)
        if n == 0:
            raise RuntimeError("Cannot sample from empty buffer.")

        k = min(batch_size, n)
        indices = self.rng.choice(n, size=k, replace=False)

        batch_x = torch.stack([self.buffer_x[i] for i in indices])
        batch_y = torch.stack([self.buffer_y[i] for i in indices])
        return batch_x, batch_y

    def get_class_counts(self) -> Dict[int, int]:
        """Returns distribution of classes currently stored in the buffer."""
        counts = {}
        for y in self.buffer_y:
            c = int(y.item())
            counts[c] = counts.get(c, 0) + 1
        return counts


class ClassBalancedBuffer:
    """Class-Balanced Buffer allocating equal memory quota per seen class."""

    def __init__(self, max_size: int = 50, seed: int = 42):
        self.max_size = max_size
        self.rng = np.random.RandomState(seed)
        self.per_class_samples: Dict[int, List[torch.Tensor]] = {}

    def __len__(self) -> int:
        return sum(len(samples) for samples in self.per_class_samples.values())

    def add_batch(self, x: torch.Tensor, y: torch.Tensor):
        x_cpu = x.detach().cpu()
        y_cpu = y.detach().cpu()

        for i in range(len(y_cpu)):
            c = int(y_cpu[i].item())
            if c not in self.per_class_samples:
                self.per_class_samples[c] = []
            self.per_class_samples[c].append(x_cpu[i])

        # Enforce quota per class: max_size // num_classes
        num_classes = len(self.per_class_samples)
        if num_classes > 0:
            quota = max(1, self.max_size // num_classes)
            for c in list(self.per_class_samples.keys()):
                if len(self.per_class_samples[c]) > quota:
                    # Keep most recent or random subset
                    perm = self.rng.permutation(len(self.per_class_samples[c]))
                    self.per_class_samples[c] = [
                        self.per_class_samples[c][idx] for idx in perm[:quota]
                    ]

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        all_x = []
        all_y = []
        for c, samples in self.per_class_samples.items():
            for s in samples:
                all_x.append(s)
                all_y.append(torch.tensor(c, dtype=torch.long))

        n = len(all_y)
        if n == 0:
            raise RuntimeError("Cannot sample from empty buffer.")

        k = min(batch_size, n)
        indices = self.rng.choice(n, size=k, replace=(k > n))

        batch_x = torch.stack([all_x[i] for i in indices])
        batch_y = torch.stack([all_y[i] for i in indices])
        return batch_x, batch_y

    def get_class_counts(self) -> Dict[int, int]:
        return {c: len(samples) for c, samples in self.per_class_samples.items()}


def memory_labels(buffer) -> np.ndarray:
    """Labels currently held in a replay buffer (ReservoirBuffer or ClassBalancedBuffer)."""
    if hasattr(buffer, "buffer_y"):
        return np.array([int(y) for y in buffer.buffer_y], dtype=np.int64)
    if hasattr(buffer, "per_class_samples"):
        return np.array([c for c, xs in buffer.per_class_samples.items() for _ in xs], dtype=np.int64)
    raise TypeError(f"memory_labels: unsupported buffer type {type(buffer).__name__}")
