"""Atomic result writers: configs, metrics, R-matrices, and SUMMARY.md."""
import json
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
import yaml

from src.continual.utils.paths import get_results_dir


def save_run_results(
    run_id: str,
    config: Dict[str, Any],
    metrics: Dict[str, Any],
    r_matrix: np.ndarray,
    timing_memory: Dict[str, Any],
    predictions: Optional[Dict[str, np.ndarray]] = None,
    r_matrix_bal_acc: Optional[np.ndarray] = None
) -> Path:
    """Saves complete experiment results atomically to results/runs/<run_id>/."""
    run_dir = get_results_dir() / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Config
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False)

    # 2. Metrics JSON
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)

    # 3. R-matrix (Macro-F1) and optional Balanced Accuracy R-matrix
    np.save(str(run_dir / "R_matrix.npy"), r_matrix)
    if r_matrix_bal_acc is not None:
        np.save(str(run_dir / "R_matrix_bal_acc.npy"), r_matrix_bal_acc)

    # 4. Predictions for LOPO pooling / ROC / calibration
    if predictions is not None:
        np.savez_compressed(str(run_dir / "predictions.npz"), **predictions)

    # 5. Timing & Memory
    with open(run_dir / "timing_memory.json", "w", encoding="utf-8") as f:
        json.dump(timing_memory, f, indent=2, default=str)

    # 6. SUMMARY.md
    write_run_summary(run_dir / "SUMMARY.md", run_id, config, metrics, timing_memory)

    return run_dir


def write_run_summary(
    path: Path,
    run_id: str,
    config: Dict[str, Any],
    metrics: Dict[str, Any],
    timing_memory: Dict[str, Any]
):
    """Generates concise, human-readable SUMMARY.md."""
    method_name = config.get("method", {}).get("name", "Unknown")
    fidelity = config.get("method", {}).get("fidelity", "FAITHFUL")
    protocol = config.get("split", {}).get("protocol", "P2")
    fold_id = config.get("split", {}).get("fold_id", 0)
    held_out = metrics.get("held_out_pumps", [])
    scenario = config.get("scenario", {}).get("type", "S1")
    seed = config.get("seed", 42)
    tuned = config.get("tuned", False)
    n_test = metrics.get("n_test_per_class", {})

    md = [
        f"# Run Summary: `{run_id}`",
        f"- **Method:** `{method_name}` (`{fidelity}`) | **Tuned:** `{tuned}`",
        f"- **Scenario:** `{scenario}` | **Protocol:** `{protocol}` | **Fold:** `{fold_id}` | **Seed:** `{seed}`",
        f"- **Held-Out Test Pumps:** `{held_out}`",
        f"- **Representation:** `{config.get('representation', {}).get('modality', 'tabular')}` | **Buffer (M):** `{config.get('buffer_size', 0)}`",
        "",
        "## Primary Continual Learning Metrics",
        f"- **Final Macro-F1:** `{metrics.get('macro_f1', 0.0):.4f}`",
        f"- **Raw Accuracy:** `{metrics.get('raw_accuracy', float('nan')):.4f}`",
        f"- **Balanced Accuracy:** `{metrics.get('balanced_accuracy', 0.0):.4f}`",
        f"- **Backward Transfer (BWT):** `{metrics.get('bwt', 0.0):.4f}`",
        f"- **Catastrophic Forgetting:** `{metrics.get('forgetting', 0.0):.4f}`",
        "",
        "## Minority Class Recalls & Test Support",
        f"- **Misalignment Recall:** `{metrics.get('misalignment_recall', 'NaN')}` (n={n_test.get('Misalignment', 0)})",
        f"- **Rubbing Recall:** `{metrics.get('rubbing_recall', 'NaN')}` (n={n_test.get('Rubbing', 0)})",
        f"- **Test Support per Class:** `{n_test}`",
        "",
        "## Runtime & Compute",
        f"- **Total Training Time:** `{timing_memory.get('total_train_time_sec', 0.0):.2f}s`",
        f"- **Peak GPU Memory:** `{timing_memory.get('peak_memory_mb', 0.0):.2f} MB`",
        f"- **Inference Latency:** `{timing_memory.get('inference_latency_ms', 0.0):.4f} ms/sample`",
    ]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
