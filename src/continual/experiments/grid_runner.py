"""Resumable Grid Runner for Continual Learning Benchmarking.

Iterates over experiment grids defined in YAML configs.
Skips already completed runs by checking results/runs/<run_id>/SUMMARY.md.
"""
import argparse
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List
import yaml
from tabulate import tabulate

# Add project root to sys.path
repo_root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(repo_root))

from src.continual.utils.paths import get_results_dir
from src.continual.persistence.run_registry import compute_run_id, build_experiment_config
from src.continual.experiments.run_experiment import run_experiment


def run_grid(grid_file: Path, smoke: bool = False):
    print("=" * 80)
    print(f"STARTING EXPERIMENT GRID: {grid_file.name} (Mode: {'SMOKE' if smoke else 'FULL'})")
    print("=" * 80)

    with open(grid_file, "r", encoding="utf-8") as f:
        grid_cfg = yaml.safe_load(f)

    methods = grid_cfg.get("methods", ["er", "der_plus", "balanced_er", "ewc", "lwf", "lucir"])
    protocol = grid_cfg.get("protocol", "P2")
    scenario = grid_cfg.get("scenario", "S1")
    modalities = grid_cfg.get("modalities", [grid_cfg.get("modality", "tabular")])
    imbalance_strategies = grid_cfg.get("imbalance_strategies", ["none"])
    buffer_sizes = grid_cfg.get("buffer_sizes", [50])
    epochs = 2 if smoke else grid_cfg.get("epochs", 20)
    seeds = [42] if smoke else grid_cfg.get("seeds", [42])
    folds = [0] if smoke else grid_cfg.get("folds", [0])

    runs_dir = get_results_dir() / "runs"
    logs_dir = get_results_dir() / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    completed_runs = []
    skipped_runs = []
    failed_runs = []

    total_runs = len(methods) * len(modalities) * len(imbalance_strategies) * len(buffer_sizes) * len(seeds) * len(folds)
    current_run = 0

    for m in methods:
        for mod in modalities:
            for imb in imbalance_strategies:
                for b_size in buffer_sizes:
                    for s in seeds:
                        for f_id in folds:
                            current_run += 1
                            exp_cfg = build_experiment_config(
                                method_name=m,
                                protocol=protocol,
                                fold_id=f_id,
                                scenario_type=scenario,
                                modality=mod,
                                imbalance_strategy=imb,
                                buffer_size=b_size,
                                epochs=epochs,
                                seed=s
                            )
                            run_id = compute_run_id(exp_cfg)
                            summary_file = runs_dir / run_id / "SUMMARY.md"

                            if summary_file.exists():
                                print(f"[{current_run}/{total_runs}] SKIPPING {run_id} (already completed).")
                                skipped_runs.append(run_id)
                                continue

                            print(f"\n[{current_run}/{total_runs}] EXECUTING {m.upper()} | Imb: {imb} | Mod: {mod} | M={b_size}...")
                            try:
                                r_id, metrics, timing = run_experiment(
                                    method_name=m,
                                    protocol=protocol,
                                    scenario_type=scenario,
                                    modality=mod,
                                    imbalance_strategy=imb,
                                    buffer_size=b_size,
                                    epochs=epochs,
                                    fold_id=f_id,
                                    seed=s,
                                    smoke=smoke
                                )
                                completed_runs.append({
                                    "run_id": r_id,
                                    "method": m,
                                    "modality": mod,
                                    "imbalance": imb,
                                    "buffer_size": b_size,
                                    "macro_f1": metrics["macro_f1"],
                                    "bwt": metrics["bwt"],
                                    "forgetting": metrics["forgetting"],
                                    "misalignment_recall": metrics.get("misalignment_recall", "NaN"),
                                    "rubbing_recall": metrics.get("rubbing_recall", "NaN"),
                                    "time_sec": timing["total_train_time_sec"]
                                })
                            except Exception as e:
                                print(f"ERROR executing {m}: {e}")
                                trace_str = traceback.format_exc()
                                failed_runs.append({"method": m, "error": str(e), "traceback": trace_str})
                                with open(logs_dir / f"failure_{run_id}.log", "w", encoding="utf-8") as err_f:
                                    err_f.write(trace_str)

    print("\n" + "=" * 80)
    print("GRID EXECUTION COMPLETED")
    print(f"Total: {total_runs} | Completed: {len(completed_runs)} | Skipped: {len(skipped_runs)} | Failed: {len(failed_runs)}")
    print("=" * 80)

    if completed_runs:
        print("\nSummary Table:")
        headers = ["Method", "Modality", "Imbalance", "Buffer (M)", "Macro-F1", "BWT", "Forgetting", "Misalignment Rec", "Rubbing Rec", "Time (s)"]
        rows = [
            [
                r["method"].upper(),
                r.get("modality", "tabular"),
                r.get("imbalance", "none"),
                r["buffer_size"],
                f"{r['macro_f1']:.4f}",
                f"{r['bwt']:.4f}",
                f"{r['forgetting']:.4f}",
                f"{r['misalignment_recall']:.4f}" if isinstance(r['misalignment_recall'], float) else r['misalignment_recall'],
                f"{r['rubbing_recall']:.4f}" if isinstance(r['rubbing_recall'], float) else r['rubbing_recall'],
                f"{r['time_sec']:.2f}"
            ]
            for r in completed_runs
        ]
        print(tabulate(rows, headers=headers, tablefmt="grid"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", type=str, default="configs/continual/grids/screening.yaml", help="Path to grid YAML")
    parser.add_argument("--smoke", action="store_true", help="Run tiny smoke test across grid")
    args = parser.parse_args()

    grid_p = Path(args.grid)
    if not grid_p.exists():
        grid_p = repo_root / args.grid
    run_grid(grid_p, smoke=args.smoke)
