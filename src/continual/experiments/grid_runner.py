"""Resumable Grid Runner for Continual Learning Benchmarking.

Iterates over experiment grids defined in YAML configs.
Skips already completed runs by checking results/runs/<run_id>/SUMMARY.md.
"""
import argparse
import json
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


def load_tuned_config(method: str, tuning_dir: Path) -> Dict[str, Any]:
    """Load best Step-3 config for a method -> {'lr', 'epochs', 'method_kwargs'}.

    Raises FileNotFoundError if the method has not been tuned yet.
    """
    path = tuning_dir / f"{method}.json"
    with open(path, "r", encoding="utf-8") as f:
        best = dict(json.load(f)["best_config"])
    lr = float(best.pop("lr", 0.003))
    epochs = int(best.pop("epochs", 20))
    return {"lr": lr, "epochs": epochs, "method_kwargs": best or None}


def run_grid(grid_file: Path, smoke: bool = False, seeds_override: List[int] = None,
             protocols_override: List[str] = None, tuned: bool = False, shard: str = None, status: bool = False):
    if not status:
        print("=" * 80)
        print(f"STARTING EXPERIMENT GRID: {grid_file.name} (Mode: {'SMOKE' if smoke else 'FULL'})")
        print("=" * 80)

    with open(grid_file, "r", encoding="utf-8") as f:
        grid_cfg = yaml.safe_load(f)

    methods = grid_cfg.get("methods", ["er", "der_plus", "balanced_er", "ewc", "lwf", "lucir"])
    protocols = protocols_override or grid_cfg.get("protocols", [grid_cfg.get("protocol", "P2")])
    protocol_folds_cfg = grid_cfg.get("protocol_folds", {})
    scenarios = grid_cfg.get("scenarios", [grid_cfg.get("scenario", "S1")])
    modalities = grid_cfg.get("modalities", [grid_cfg.get("modality", "tabular")])
    imbalance_strategies = grid_cfg.get("imbalance_strategies", ["none"])
    buffer_sizes = grid_cfg.get("buffer_sizes", [50])
    epochs = 2 if smoke else grid_cfg.get("epochs", 20)
    seeds = [42] if smoke else (seeds_override if seeds_override else grid_cfg.get("seeds", [42]))
    default_folds = [0] if smoke else grid_cfg.get("folds", [0])
    tuned = tuned or bool(grid_cfg.get("tuned", False))

    # Per-method tuned HPs (Step 3). Untuned methods are skipped, not silently run with defaults.
    tuned_cfgs: Dict[str, Dict[str, Any]] = {}
    if tuned:
        tuning_dir = get_results_dir() / "tuning"
        for m in list(methods):
            try:
                tuned_cfgs[m] = load_tuned_config(m, tuning_dir)
            except FileNotFoundError:
                print(f"WARNING: no tuning result for '{m}' in {tuning_dir}; skipping it in tuned grid.")
        methods = [m for m in methods if m in tuned_cfgs]

    runs_dir = get_results_dir() / "runs"
    logs_dir = get_results_dir() / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    completed_runs = []
    skipped_runs = []
    failed_runs = []

    # Build flat task list
    tasks = []
    for proto in protocols:
        p_folds = [0] if smoke else protocol_folds_cfg.get(proto, default_folds)
        for m in methods:
            for scen in scenarios:
                for mod in modalities:
                    for imb in imbalance_strategies:
                        for b_size in buffer_sizes:
                            for s in seeds:
                                for f_id in p_folds:
                                    tasks.append((proto, m, scen, mod, imb, b_size, s, f_id))

    # Optional sharding for parallel workers: "--shard i/n" keeps every n-th task starting at i.
    # Workers never share a task, and completed runs are skipped, so shards can be restarted freely.
    if shard:
        s_idx, s_n = (int(x) for x in shard.split("/"))
        assert 0 <= s_idx < s_n, f"bad shard {shard}"
        tasks = tasks[s_idx::s_n]
        print(f"Shard {s_idx}/{s_n}: {len(tasks)} tasks")

    total_runs = len(tasks)
    for current_run, (protocol, m, scenario, mod, imb, b_size, s, f_id) in enumerate(tasks, start=1):
        t_cfg = tuned_cfgs.get(m)
        run_epochs = epochs if (smoke or t_cfg is None) else t_cfg["epochs"]
        run_lr = 0.003 if t_cfg is None else t_cfg["lr"]
        run_kwargs = None if t_cfg is None else t_cfg["method_kwargs"]
        exp_cfg = build_experiment_config(
            method_name=m,
            protocol=protocol,
            fold_id=f_id,
            scenario_type=scenario,
            modality=mod,
            imbalance_strategy=imb,
            buffer_size=b_size,
            epochs=run_epochs,
            seed=s,
            tuned=tuned,
            method_kwargs=run_kwargs,
            lr=run_lr if tuned else None
        )
        run_id = compute_run_id(exp_cfg)
        summary_file = runs_dir / run_id / "SUMMARY.md"

        if status:  # progress report only: count finished runs, execute nothing
            (skipped_runs if summary_file.exists() else failed_runs).append(run_id)
            continue
        if summary_file.exists():
            print(f"[{current_run}/{total_runs}] SKIPPING {run_id} (already completed).")
            skipped_runs.append(run_id)
            continue

        print(f"\n[{current_run}/{total_runs}] EXECUTING {m.upper()} | {scenario} | {protocol} F{f_id} S{s} | Imb: {imb} | Mod: {mod} | M={b_size}...")
        try:
            r_id, metrics, timing = run_experiment(
                method_name=m,
                protocol=protocol,
                scenario_type=scenario,
                modality=mod,
                imbalance_strategy=imb,
                buffer_size=b_size,
                epochs=run_epochs,
                lr=run_lr,
                fold_id=f_id,
                seed=s,
                smoke=smoke,
                tuned=tuned,
                method_kwargs=run_kwargs
            )
            completed_runs.append({
                "run_id": r_id,
                "protocol": protocol,
                "fold_id": f_id,
                "seed": s,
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
            print(f"ERROR executing {m} ({protocol} F{f_id} S{s}): {e}")
            trace_str = traceback.format_exc()
            failed_runs.append({"method": m, "protocol": protocol, "fold_id": f_id, "seed": s, "error": str(e), "traceback": trace_str})
            with open(logs_dir / f"failure_{run_id}.log", "w", encoding="utf-8") as err_f:
                err_f.write(trace_str)

    if status:
        done = len(skipped_runs)
        pct = 100.0 * done / max(1, total_runs)
        bar = "#" * int(pct // 5) + "-" * (20 - int(pct // 5))
        print(f"{grid_file.stem:<30} [{bar}] {done:>5}/{total_runs:<5} done ({pct:5.1f}%), {len(failed_runs)} to go")
        return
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
    parser.add_argument("--grid", type=str, nargs="+", default=["configs/continual/grids/screening.yaml"],
                        help="Path(s) to grid YAML")
    parser.add_argument("--smoke", action="store_true", help="Run tiny smoke test across grid")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Optional seed override list")
    parser.add_argument("--protocols", type=str, nargs="+", default=None, help="Optional protocol override list")
    parser.add_argument("--shard", type=str, default=None, help="Run only shard i of n, written i/n (e.g. 0/3)")
    parser.add_argument("--tuned", action="store_true", help="Use Step-3 best configs from results/tuning/<method>.json")
    parser.add_argument("--status", action="store_true", help="Only report how many runs of each grid are finished")
    args = parser.parse_args()

    for g in args.grid:
        grid_p = Path(g)
        if not grid_p.exists():
            grid_p = repo_root / g
        run_grid(grid_p, smoke=args.smoke, seeds_override=args.seeds, protocols_override=args.protocols,
                 tuned=args.tuned, shard=args.shard, status=args.status)
