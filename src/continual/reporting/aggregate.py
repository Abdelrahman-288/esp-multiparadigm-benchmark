"""Aggregation Pipeline for Continual Learning Benchmark Results.

Scans results/runs/ for all completed runs, extracts configurations,
metrics, and cost data, and writes the canonical aggregated dataset to
Parquet and CSV.
"""
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import yaml

from src.continual.utils.paths import get_results_dir


def load_single_run(run_dir: Path) -> Optional[Dict[str, Any]]:
    """Loads all metadata, metrics, and resource usage for a single run."""
    config_file = run_dir / "config.yaml"
    if not config_file.exists():
        config_file = run_dir / "config.json"
    metrics_file = run_dir / "metrics.json"

    if not config_file.exists() or not metrics_file.exists():
        return None

    try:
        if config_file.suffix in [".yaml", ".yml"]:
            with open(config_file, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
        else:
            with open(config_file, "r", encoding="utf-8") as f:
                config = json.load(f)

        with open(metrics_file, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        timing_file = run_dir / "timing_memory.json"
        timing_memory = {}
        if timing_file.exists():
            with open(timing_file, "r", encoding="utf-8") as f:
                timing_memory = json.load(f)

        # Flatten configuration and metrics
        method_cfg = config.get("method", {})
        split_cfg = config.get("split", {})
        scenario_cfg = config.get("scenario", {})
        rep_cfg = config.get("representation", {})

        row = {
            "run_id": run_dir.name,
            "method": method_cfg.get("name", "unknown"),
            "fidelity": method_cfg.get("fidelity", "FAITHFUL"),
            "protocol": split_cfg.get("protocol", "P2"),
            "fold_id": split_cfg.get("fold_id", 0),
            "scenario": scenario_cfg.get("type", "S1"),
            "modality": rep_cfg.get("modality", "tabular"),
            "imbalance_strategy": config.get("imbalance_strategy", "none"),
            "buffer_size": config.get("buffer_size", 0),
            "epochs": config.get("epochs", 20),
            "seed": config.get("seed", 42),
            "macro_f1": metrics.get("macro_f1", np.nan),
            "bwt": metrics.get("bwt", np.nan),
            "forgetting": metrics.get("forgetting", np.nan),
            "misalignment_recall": metrics.get("misalignment_recall", np.nan),
            "rubbing_recall": metrics.get("rubbing_recall", np.nan),
            "accuracy": metrics.get("accuracy", np.nan),
            "balanced_accuracy": metrics.get("balanced_accuracy", np.nan),
            "train_time_sec": timing_memory.get("total_train_time_sec", np.nan),
            "peak_memory_mb": timing_memory.get("peak_memory_mb", np.nan),
            "inference_latency_ms": timing_memory.get("inference_latency_ms", np.nan),
        }
        return row
    except Exception as e:
        print(f"Warning: Failed to load run from {run_dir}: {e}")
        return None


def aggregate_runs(results_dir: Optional[Path] = None) -> pd.DataFrame:
    """Scans all run folders and aggregates them into a consolidated DataFrame."""
    if results_dir is None:
        results_dir = get_results_dir()

    runs_dir = results_dir / "runs"
    if not runs_dir.exists():
        print(f"No runs directory found at {runs_dir}")
        return pd.DataFrame()

    records: List[Dict[str, Any]] = []
    for run_path in sorted(runs_dir.iterdir()):
        if run_path.is_dir():
            rec = load_single_run(run_path)
            if rec is not None:
                records.append(rec)

    df = pd.DataFrame(records)
    print(f"Aggregated {len(df)} experiment runs.")

    # Save to aggregated directory
    agg_dir = results_dir / "aggregated"
    agg_dir.mkdir(parents=True, exist_ok=True)

    csv_path = agg_dir / "all_results_long.csv"
    parquet_path = agg_dir / "all_results_long.parquet"

    df.to_csv(csv_path, index=False)
    try:
        df.to_parquet(parquet_path, index=False)
        print(f"Saved aggregated results to {parquet_path} and {csv_path}")
    except Exception as e:
        print(f"Saved CSV (Parquet write note: {e})")

    return df


if __name__ == "__main__":
    aggregate_runs()
