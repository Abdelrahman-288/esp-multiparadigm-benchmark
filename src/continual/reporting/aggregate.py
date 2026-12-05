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

from src.continual.persistence.run_registry import get_method_fidelity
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

        # Legacy runs from before imbalance_strategy was recorded are duplicates of modern runs
        # (18 default-HP P2 fold-0 seed-42 runs + old smoke runs); excluding them avoids double counting.
        if config.get("imbalance_strategy") is None:
            return None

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

        raw_acc = metrics.get("raw_accuracy", metrics.get("accuracy", np.nan))
        if pd.isna(raw_acc) and "confusion_matrix" in metrics:
            cm = np.asarray(metrics["confusion_matrix"], dtype=np.float64)
            if cm.sum() > 0:
                raw_acc = float(np.trace(cm) / cm.sum())

        # Registry is the source of truth: saved configs keep the label from run time (pre PDF audit).
        fidelity_label = (get_method_fidelity(method_cfg["name"]) if method_cfg.get("name")
                          else method_cfg.get("fidelity", "FAITHFUL"))
        held_out = metrics.get("held_out_pumps", [])
        n_test_cls = metrics.get("n_test_per_class", {})
        if not n_test_cls and "support" in metrics:
            cls_names = ["Normal", "Unbalance", "Faulty sensor", "Rubbing", "Misalignment"]
            sup = metrics["support"]
            n_test_cls = {cls_names[i]: int(sup[i]) for i in range(min(len(cls_names), len(sup)))}

        row = {
            "run_id": run_dir.name,
            "method": method_cfg.get("name", "unknown"),
            "fidelity": fidelity_label,
            "fidelity_label": fidelity_label,
            "protocol": split_cfg.get("protocol", "P2"),
            "fold_id": split_cfg.get("fold_id", 0),
            "fold": split_cfg.get("fold_id", 0),
            "held_out_pumps": json.dumps(held_out),
            "scenario": scenario_cfg.get("type", "S1"),
            "modality": rep_cfg.get("modality", "tabular"),
            "imbalance_strategy": config.get("imbalance_strategy", "none"),
            "imbalance_counts": config.get("imbalance_counts", "stage"),
            "buffer_size": config.get("buffer_size", 0),
            "epochs": config.get("epochs", 20),
            "seed": config.get("seed", 42),
            "tuned": bool(config.get("tuned", False)),
            "n_test_per_class": json.dumps(n_test_cls),
            "macro_f1": metrics.get("macro_f1", np.nan),
            "val_macro_f1": metrics.get("val_macro_f1", np.nan),
            "bwt": metrics.get("bwt", np.nan),
            "forgetting": metrics.get("forgetting", np.nan),
            "misalignment_recall": metrics.get("misalignment_recall", np.nan),
            "rubbing_recall": metrics.get("rubbing_recall", np.nan),
            "accuracy": raw_acc,
            "raw_accuracy": raw_acc,
            "balanced_accuracy": metrics.get("balanced_accuracy", np.nan),
            # P7 only (NaN elsewhere): same test samples scored before few-shot adaptation
            "pre_adapt_macro_f1": metrics.get("pre_adapt_macro_f1", np.nan),
            "pre_adapt_misalignment_recall": metrics.get("pre_adapt_misalignment_recall", np.nan),
            "pre_adapt_rubbing_recall": metrics.get("pre_adapt_rubbing_recall", np.nan),
            "adapt_gain_macro_f1": metrics.get("adapt_gain_macro_f1", np.nan),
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
