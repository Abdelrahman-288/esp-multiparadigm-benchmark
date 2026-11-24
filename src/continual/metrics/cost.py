"""Computational and memory efficiency tracking."""
import time
import torch
from typing import Dict, Any


class CostTracker:
    """Monitors training duration, peak GPU/CPU memory, and inference latency."""

    def __init__(self):
        self.stage_times: Dict[int, float] = {}
        self.start_time: float = 0.0
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def start_stage(self):
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        self.start_time = time.perf_counter()

    def stop_stage(self, stage_id: int) -> float:
        if self.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - self.start_time
        self.stage_times[stage_id] = elapsed
        return elapsed

    def get_peak_memory_mb(self) -> float:
        if self.device == "cuda":
            return float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        return 0.0

    def measure_inference_latency(self, model: torch.nn.Module, sample_batch: torch.Tensor, n_runs: int = 50) -> float:
        """Measures average inference latency per sample in milliseconds."""
        model.eval()
        batch = sample_batch.to(next(model.parameters()).device)
        batch_size = len(batch)

        with torch.no_grad():
            # Warmup
            for _ in range(5):
                _ = model(batch)

            if self.device == "cuda":
                torch.cuda.synchronize()

            t0 = time.perf_counter()
            for _ in range(n_runs):
                _ = model(batch)

            if self.device == "cuda":
                torch.cuda.synchronize()

            t_total = time.perf_counter() - t0

        latency_per_sample_ms = (t_total / (n_runs * batch_size)) * 1000.0
        return float(latency_per_sample_ms)
