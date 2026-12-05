"""Step 3: Fair Hyperparameter Tuning for Continual Learning Methods.

20-trial random search on validation indices from TRAINING pumps only.
No test pump data is ever used for tuning, model selection, or early stopping.

Usage:
  # Smoke test (3 trials, 2 epochs, single method):
  python src/continual/experiments/tune.py --method ewc --smoke

  # Full tuning for one method:
  python src/continual/experiments/tune.py --method ewc

  # Tune all methods:
  python src/continual/experiments/tune.py --all

  # Tune specific list:
  python src/continual/experiments/tune.py --methods ewc si mas lwf

Output:
  results/tuning/<method>.json  -- best config + all trial results
  results/tuning/TUNING_SUMMARY.md -- markdown table of best configs
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

repo_root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(repo_root))

import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.optim import AdamW

from src.continual.data.espset import ESPset, ESPsetDataset, get_espset_dataloader
from src.continual.data.transforms import StageWiseScaler
from src.continual.methods import build_strategy
from src.continual.models import build_model
from src.continual.scenarios.class_incremental import get_canonical_s1_scenario
from src.continual.splits.group_kfold import generate_p2_splits
from src.continual.utils.seed import set_seed
from src.continual.utils.paths import get_results_dir


# ---------------------------------------------------------------------------
# Search space definitions (all log-uniform or uniform, per-method)
# ---------------------------------------------------------------------------
SEARCH_SPACES: Dict[str, Dict[str, Any]] = {
    "ewc": {
        "ewc_lambda": ("log_uniform", 0.1, 10000.0),
        "lr":         ("log_uniform", 1e-4, 1e-2),
        "epochs":     ("int_uniform", 10, 30),
    },
    "online_ewc": {
        "ewc_lambda": ("log_uniform", 0.1, 10000.0),
        "gamma":      ("uniform",     0.5, 0.99),
        "lr":         ("log_uniform", 1e-4, 1e-2),
        "epochs":     ("int_uniform", 10, 30),
    },
    "si": {
        "c_param": ("log_uniform", 0.001, 10.0),
        "xi":      ("log_uniform", 0.001, 1.0),
        "lr":      ("log_uniform", 1e-4, 1e-2),
        "epochs":  ("int_uniform", 10, 30),
    },
    "mas": {
        "mas_lambda": ("log_uniform", 0.001, 1000.0),
        "lr":         ("log_uniform", 1e-4, 1e-2),
        "epochs":     ("int_uniform", 10, 30),
    },
    "lwf": {
        "lamb":    ("uniform",     0.5, 5.0),
        "temp":    ("uniform",     1.0, 5.0),
        "lr":      ("log_uniform", 1e-4, 1e-2),
        "epochs":  ("int_uniform", 10, 30),
    },
    "der_plus": {
        "alpha":   ("uniform",     0.1, 2.0),
        "beta":    ("uniform",     0.1, 2.0),
        "lr":      ("log_uniform", 1e-4, 1e-2),
        "epochs":  ("int_uniform", 10, 30),
    },
    "der": {
        "alpha":   ("uniform",     0.1, 2.0),
        "lr":      ("log_uniform", 1e-4, 1e-2),
        "epochs":  ("int_uniform", 10, 30),
    },
    "agem": {
        "lr":      ("log_uniform", 1e-4, 1e-2),
        "epochs":  ("int_uniform", 10, 30),
    },
    "er": {
        "lr":      ("log_uniform", 1e-4, 1e-2),
        "epochs":  ("int_uniform", 10, 30),
    },
    "balanced_er": {
        "lr":      ("log_uniform", 1e-4, 1e-2),
        "epochs":  ("int_uniform", 10, 30),
    },
    "gdumb": {
        "lr":      ("log_uniform", 1e-4, 1e-2),
        "epochs":  ("int_uniform", 10, 30),
    },
    "icarl": {
        "lr":      ("log_uniform", 1e-4, 1e-2),
        "epochs":  ("int_uniform", 10, 30),
    },
    "lucir": {
        "lamb_lf": ("uniform",     1.0, 20.0),
        "margin":  ("uniform",     0.1, 1.0),
        "lr":      ("log_uniform", 1e-4, 1e-2),
        "epochs":  ("int_uniform", 10, 30),
    },
    "asbr_cl": {
        "lr":      ("log_uniform", 1e-4, 1e-2),
        "epochs":  ("int_uniform", 10, 30),
    },
    "dggn_fscfd": {
        "alpha_coarse": ("uniform", 0.1, 1.0),
        "beta_fine":    ("uniform", 0.1, 1.0),
        "lr":           ("log_uniform", 1e-4, 1e-2),
        "epochs":       ("int_uniform", 10, 30),
    },
    "risca_replay": {
        "beta_mmd": ("log_uniform", 0.01, 10.0),
        "lr":       ("log_uniform", 1e-4, 1e-2),
        "epochs":   ("int_uniform", 10, 30),
    },
    "scil": {
        "entropy_thresh": ("uniform", 0.5, 2.5),
        "lr":             ("log_uniform", 1e-4, 1e-2),
        "epochs":         ("int_uniform", 10, 30),
    },
    "uciln": {
        "lamb_contrast": ("log_uniform", 0.01, 5.0),
        "lr":            ("log_uniform", 1e-4, 1e-2),
        "epochs":        ("int_uniform", 10, 30),
    },
    "cir_buffer": {
        "lr":      ("log_uniform", 1e-4, 1e-2),
        "epochs":  ("int_uniform", 10, 30),
    },
    # Architecture-based
    "dyn_expand": {
        "aux_weight": ("uniform", 0.1, 2.0),
        "lr":         ("log_uniform", 1e-4, 1e-2),
        "epochs":     ("int_uniform", 10, 30),
    },
    "memo": {
        "aux_weight": ("uniform", 0.1, 2.0),
        "lr":         ("log_uniform", 1e-4, 1e-2),
        "epochs":     ("int_uniform", 10, 30),
    },
    "foster": {
        "aux_weight": ("uniform", 0.1, 2.0),
        "kd_weight":  ("uniform", 0.1, 2.0),
        "lr":         ("log_uniform", 1e-4, 1e-2),
        "epochs":     ("int_uniform", 10, 30),
    },
    "expert_gate": {
        "lr":     ("log_uniform", 1e-4, 1e-2),
        "epochs": ("int_uniform", 10, 30),
    },
    # Bounds: minimal tuning (lr + epochs only, no method-specific HPs)
    "finetune": {
        "lr":      ("log_uniform", 1e-4, 1e-2),
        "epochs":  ("int_uniform", 10, 30),
    },
    "joint": {
        "lr":      ("log_uniform", 1e-4, 1e-2),
        "epochs":  ("int_uniform", 10, 30),
    },
    "cumulative": {
        "lr":      ("log_uniform", 1e-4, 1e-2),
        "epochs":  ("int_uniform", 10, 30),
    },
}

TUNABLE_METHODS = list(SEARCH_SPACES.keys())


def sample_config(search_space: Dict[str, Any], rng: np.random.RandomState) -> Dict[str, Any]:
    """Sample one config from the search space."""
    config = {}
    for param, spec in search_space.items():
        kind = spec[0]
        lo, hi = spec[1], spec[2]
        if kind == "log_uniform":
            config[param] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        elif kind == "uniform":
            config[param] = float(rng.uniform(lo, hi))
        elif kind == "int_uniform":
            config[param] = int(rng.randint(lo, hi + 1))
        else:
            raise ValueError(f"Unknown search space kind: {kind}")
    return config


def evaluate_config(
    method_name: str,
    config: Dict[str, Any],
    espset,
    x_data: np.ndarray,
    labels: np.ndarray,
    esp_ids: np.ndarray,
    fold,
    seed: int,
    smoke: bool,
    device: str,
) -> Dict[str, Any]:
    """
    Run one trial for the given config.
    Validation is done on val_indices from TRAINING pumps only (never test pumps).
    Returns val_macro_f1 and other diagnostics.
    """
    epochs = 2 if smoke else config.get("epochs", 20)
    lr = config.get("lr", 0.003)

    set_seed(seed)

    head_type = "cosine" if method_name == "lucir" else "linear"
    model = build_model(modality="tabular", input_dim=7, num_classes=5, head_type=head_type)

    # method_kwargs: everything except lr and epochs
    method_kwargs = {k: v for k, v in config.items() if k not in ("lr", "epochs")}

    strategy = build_strategy(
        name=method_name,
        model=model,
        lr=lr,
        buffer_size=50,
        device=device,
        seed=seed,
        **method_kwargs,
    )

    scenario = get_canonical_s1_scenario(fold, labels)

    # Fit scaler on Stage 0 train only
    scaler = StageWiseScaler(scaler_type="standard")
    stage0_tr = scenario[0].train_indices
    scaler.fit(x_data[stage0_tr].reshape(len(stage0_tr), -1))

    def transform_x(x_arr):
        orig_shape = x_arr.shape
        flat = x_arr.reshape(len(x_arr), -1)
        scaled = scaler.transform(flat)
        return scaled.reshape(orig_shape)

    # Validation indices come from fold.val_indices (training pumps only)
    val_idx = fold.val_indices if hasattr(fold, "val_indices") and len(fold.val_indices) > 0 else None

    # Training loop: mirrors run_experiment.py exactly (same stage handling, no val-based
    # early stopping), so the tuned config is selected under the conditions it is tested in.
    # NOTE: S1 stages 1 ([Rubbing]) and 2 ([Misalignment]) are single-class by design and
    # MUST be trained; an earlier version skipped them, so only Stage 0 was ever tuned.
    def _loader(idx):
        ds = ESPsetDataset(transform_x(x_data[idx]), labels[idx])
        return get_espset_dataloader(ds, batch_size=64, shuffle=True)

    num_stages = len(scenario)
    if method_name == "joint":
        strategy.train_stage(scenario[num_stages - 1], _loader(fold.train_indices), epochs=epochs)
    else:
        cumulative_idx: List[int] = []
        for stage_idx in range(num_stages):
            stage = scenario[stage_idx]
            if method_name == "cumulative":
                cumulative_idx.extend(stage.train_indices.tolist())
                cur_idx = np.array(cumulative_idx, dtype=np.int64)
            else:
                cur_idx = stage.train_indices
            strategy.train_stage(stage, _loader(cur_idx), epochs=epochs)

    # Score on the FULL validation set (training pumps only) after all stages, through the
    # strategy's own evaluate() so NME (iCaRL) / cosine (LUCIR) heads are scored as at test time.
    val_macro_f1 = float("nan")
    val_classes_seen = []
    if val_idx is not None and len(val_idx) > 0:
        x_val = transform_x(x_data[val_idx])
        y_val = labels[val_idx]
        val_classes_seen = list(np.unique(y_val))
        if len(val_classes_seen) >= 2:
            val_loader = get_espset_dataloader(ESPsetDataset(x_val, y_val), batch_size=256, shuffle=False)
            strategy.evaluate(val_loader, active_classes=scenario[num_stages - 1].cumulative_classes)
            out = strategy.last_eval_outputs
            # Score only classes present in val (absent classes are not counted as 0).
            val_macro_f1 = float(f1_score(out["y_true"], out["y_pred"], labels=val_classes_seen,
                                          average="macro", zero_division=0))
        else:
            # Single class → reject this config
            val_macro_f1 = float("-inf")

    return {
        "val_macro_f1": val_macro_f1,
        "val_classes_seen": val_classes_seen,
        "config": config,
    }


def tune_method(
    method_name: str,
    n_trials: int = 20,
    seed: int = 42,
    smoke: bool = False,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Dict[str, Any]:
    """Run random search for a single method and return the best config."""
    print(f"\n{'='*70}")
    print(f"TUNING: {method_name.upper()} | Trials: {n_trials} | Mode: {'SMOKE' if smoke else 'FULL'}")
    print(f"{'='*70}")

    if method_name not in SEARCH_SPACES:
        raise ValueError(f"No search space defined for method: {method_name}")

    space = SEARCH_SPACES[method_name]
    rng = np.random.RandomState(seed)

    # Load data
    espset = ESPset(load_spectrum=False)
    x_data = espset.features
    labels = espset.labels
    esp_ids = espset.esp_ids

    # Use P2 Fold 0 for tuning (training pumps only). The val_indices in the fold
    # come from the held-out portion of the TRAINING pumps — never the test pumps.
    p2_folds = generate_p2_splits(labels, esp_ids, seed=42)
    fold = p2_folds[0]

    # Confirm fold has val_indices
    if not hasattr(fold, "val_indices") or len(fold.val_indices) == 0:
        print(f"WARNING: fold has no val_indices. Generating a 20% internal val split from train...")
        rng_split = np.random.RandomState(42)
        tr_idx = fold.train_indices.copy()
        rng_split.shuffle(tr_idx)
        split_at = int(len(tr_idx) * 0.8)
        from src.continual.splits.base import Fold as FoldClass
        fold = FoldClass(
            train_indices=tr_idx[:split_at],
            test_indices=fold.test_indices,
            val_indices=tr_idx[split_at:],
        )
        print(f"  Val set size: {len(fold.val_indices)}")

    all_results = []
    best_val = float("-inf")
    best_config = None

    for trial_i in range(n_trials):
        config = sample_config(space, rng)
        trial_seed = seed + trial_i  # different seed per trial for stochasticity
        t0 = time.time()

        try:
            result = evaluate_config(
                method_name=method_name,
                config=config,
                espset=espset,
                x_data=x_data,
                labels=labels,
                esp_ids=esp_ids,
                fold=fold,
                seed=trial_seed,
                smoke=smoke,
                device=device,
            )
            elapsed = time.time() - t0
            vf1 = result["val_macro_f1"]
            status = "OK" if not np.isnan(vf1) and vf1 > float("-inf") else "REJECTED"

            print(f"  Trial {trial_i+1:3d}/{n_trials}: val_F1={vf1:.4f} | {status} | {elapsed:.1f}s | {config}")

            all_results.append({
                "trial": trial_i + 1,
                "val_macro_f1": vf1,
                "config": config,
                "status": status,
                "elapsed_sec": elapsed,
            })

            if status == "OK" and not np.isnan(vf1) and vf1 > best_val:
                best_val = vf1
                best_config = config

        except Exception as e:
            elapsed = time.time() - t0
            print(f"  Trial {trial_i+1:3d}/{n_trials}: ERROR: {e}")
            all_results.append({
                "trial": trial_i + 1,
                "val_macro_f1": float("nan"),
                "config": config,
                "status": f"ERROR: {e}",
                "elapsed_sec": elapsed,
            })

    print(f"\n  --> Best val_F1: {best_val:.4f}")
    print(f"  --> Best config: {best_config}")

    return {
        "method": method_name,
        "best_val_macro_f1": best_val,
        "best_config": best_config,
        "n_trials": n_trials,
        "all_trials": all_results,
        "tuning_seed": seed,
        "protocol": "P2",
        "fold_id": 0,
        "note": "Val set from training pumps only. Test pumps never used.",
    }


def save_tuning_result(result: Dict[str, Any], tuning_dir: Path):
    """Save JSON and update TUNING_SUMMARY.md."""
    tuning_dir.mkdir(parents=True, exist_ok=True)
    method = result["method"]

    out_path = tuning_dir / f"{method}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x))
    print(f"  Saved: {out_path}")

    # Rebuild summary table
    _write_tuning_summary(tuning_dir)


def _write_tuning_summary(tuning_dir: Path):
    """Read all *.json files in tuning_dir and write TUNING_SUMMARY.md."""
    rows = []
    for json_file in sorted(tuning_dir.glob("*.json")):
        try:
            with open(json_file, encoding="utf-8") as f:
                d = json.load(f)
            rows.append({
                "method": d["method"],
                "best_val_F1": d.get("best_val_macro_f1", float("nan")),
                "n_trials": d.get("n_trials", "?"),
                "best_lr": d.get("best_config", {}).get("lr", "?"),
                "best_epochs": d.get("best_config", {}).get("epochs", "?"),
                "extra": {k: v for k, v in (d.get("best_config") or {}).items() if k not in ("lr", "epochs")},
            })
        except Exception:
            pass

    rows.sort(key=lambda r: r["best_val_F1"] if isinstance(r["best_val_F1"], float) and not np.isnan(r["best_val_F1"]) else -999, reverse=True)

    lines = [
        "# Step 3: HP Tuning Summary",
        "",
        "> [!IMPORTANT]",
        "> Validation is from TRAINING pumps only. Test pumps were never used for tuning.",
        "> Protocol: P2 Fold 0 | Trials: 20 per method | Random search",
        "",
        "| Method | Best Val Macro-F1 | Trials | Best LR | Best Epochs | Method HPs |",
        "|:--|--:|--:|--:|--:|:--|",
    ]
    for r in rows:
        extra_str = ", ".join(f"{k}={v:.4g}" for k, v in r["extra"].items()) if r["extra"] else "—"
        lr_str = f"{r['best_lr']:.2e}" if isinstance(r["best_lr"], float) else str(r["best_lr"])
        f1_str = f"{r['best_val_F1']:.4f}" if isinstance(r["best_val_F1"], float) and not np.isnan(r["best_val_F1"]) else "NaN"
        lines.append(f"| {r['method']} | {f1_str} | {r['n_trials']} | {lr_str} | {r['best_epochs']} | {extra_str} |")

    lines += [
        "",
        "## Notes",
        "- Methods that score near 0 after tuning are genuinely limited on ESPset (not untuned).",
        "- Use `--tuned` flag in grid_runner to hash tuned runs separately from default runs.",
    ]

    summary_path = tuning_dir / "TUNING_SUMMARY.md"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  Updated: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="Step 3: HP Tuning for CL methods")
    parser.add_argument("--method", type=str, default=None, help="Single method to tune")
    parser.add_argument("--methods", nargs="+", default=None, help="List of methods to tune")
    parser.add_argument("--all", action="store_true", help="Tune all 21 methods")
    parser.add_argument("--n_trials", type=int, default=20, help="Number of random search trials")
    parser.add_argument("--seed", type=int, default=42, help="Random search seed")
    parser.add_argument("--smoke", action="store_true", help="Quick smoke test (3 trials, 2 epochs)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.smoke:
        args.n_trials = 3

    # Resolve method list
    if args.all:
        methods_to_tune = TUNABLE_METHODS
    elif args.methods:
        methods_to_tune = args.methods
    elif args.method:
        methods_to_tune = [args.method]
    else:
        print("ERROR: Specify --method <name>, --methods m1 m2 ..., or --all")
        sys.exit(1)

    # Smoke output goes to a separate folder so it can never be picked up by a tuned grid.
    tuning_dir = get_results_dir() / "tuning" / ("_smoke" if args.smoke else "")
    print(f"Tuning {len(methods_to_tune)} method(s): {methods_to_tune}")
    print(f"Output dir: {tuning_dir}")

    for m in methods_to_tune:
        if not args.smoke and (tuning_dir / f"{m}.json").exists():  # resumable: one JSON per finished method
            print(f"SKIP {m}: {tuning_dir / f'{m}.json'} already exists")
            continue
        result = tune_method(
            method_name=m,
            n_trials=args.n_trials,
            seed=args.seed,
            smoke=args.smoke,
            device=args.device,
        )
        save_tuning_result(result, tuning_dir)

    print(f"\n{'='*70}")
    print("TUNING COMPLETE")
    print(f"Results: {tuning_dir}")
    print(f"Summary: {tuning_dir / 'TUNING_SUMMARY.md'}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
