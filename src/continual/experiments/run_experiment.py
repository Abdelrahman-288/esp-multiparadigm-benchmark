"""Universal Experiment Runner CLI for Continual Learning on ESPset.

Usage:
  python src/continual/experiments/run_experiment.py --method der_plus --protocol P2 --smoke
  python src/continual/experiments/run_experiment.py --config configs/continual/base.yaml
"""
import argparse
import sys
from pathlib import Path

# Add project root to sys.path
repo_root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(repo_root))

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
import yaml

from src.continual.utils.seed import set_seed
from src.continual.utils.paths import get_configs_dir, get_results_dir
from src.continual.data.espset import ESPset, ESPsetDataset, get_espset_dataloader
from src.continual.data.transforms import StageWiseScaler
from typing import Any, Dict, Optional
from src.continual.splits.base import Fold, audit_fold_leakage
from src.continual.splits.random_kfold import generate_p1_splits
from src.continual.splits.group_kfold import generate_p2_splits
from src.continual.splits.lopo import generate_p3_splits
from src.continual.splits.leave_k_pumps import generate_p4_splits
from src.continual.splits.low_data import generate_p5_splits
from src.continual.splits.pump_adaptation import generate_p7_splits
from src.continual.scenarios.class_incremental import get_canonical_s1_scenario, get_s2_permutations
from src.continual.scenarios.domain_incremental import get_s3_scenario
from src.continual.scenarios.streaming import get_s5_scenario, S5_BATCH_SIZE
from src.continual.models import build_model
from src.continual.methods import build_strategy
from src.continual.metrics.cl_metrics import CLMetricsCalculator
from src.continual.metrics.cost import CostTracker
from src.continual.imbalance.losses import (
    compute_class_weights,
    FocalLoss,
    LDAMLoss,
    BalancedSoftmaxLoss
)
from src.continual.imbalance.data_level import apply_tabular_resampling
from src.continual.imbalance.samplers import BalancedBatchSampler
from src.continual.methods.replay.buffers import memory_labels
from src.continual.persistence.run_registry import compute_run_id, register_run, build_experiment_config, counts_include_memory
from src.continual.persistence.writers import save_run_results


def run_experiment(
    method_name: str = "der_plus",
    protocol: str = "P2",
    scenario_type: str = "S1",
    modality: str = "tabular",
    imbalance_strategy: str = "none",
    buffer_size: int = 50,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 0.003,
    fold_id: int = 0,
    seed: int = 42,
    smoke: bool = False,
    tuned: bool = False,
    method_kwargs: Optional[Dict[str, Any]] = None,
    adapt_steps: int = 100,
    adapt_lr: float = 1e-3,
    adapt_anchor_per_class: int = 5,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
):
    is_p7 = protocol.startswith("P7")
    if smoke:
        epochs = 2
        batch_size = 32

    set_seed(seed)
    print("=" * 80)
    print(f"RUNNING EXPERIMENT: {method_name.upper()} | Imbalance: {imbalance_strategy} | Protocol: {protocol} | Mode: {'SMOKE' if smoke else 'FULL'}")
    print("=" * 80)

    # 1. Load Dataset
    load_spec = modality in ["spectrum_band", "patches"]
    espset = ESPset(load_spectrum=load_spec)

    # Resolve features based on modality
    if modality == "tabular":
        x_data = espset.features
        in_dim = 7
    elif modality == "spectrum_band":
        x_data = espset.extract_band_reduced_spectrum(window_half_width=64)
        in_dim = 256
    elif modality == "patches":
        x_data = espset.extract_harmonic_patches(patch_width=128)
        in_dim = 128
    else:
        raise ValueError(f"Unknown modality: {modality}")

    labels = espset.labels
    esp_ids = espset.esp_ids

    # 2. Load Split Fold (use canonical seed=42 pump-group split when seed-specific file absent)
    splits_dir = get_results_dir() / "splits" / protocol
    fold_file = splits_dir / f"fold_{fold_id}_seed_{seed}.npz"
    fallback_seed42 = splits_dir / f"fold_{fold_id}_seed_42.npz"
    if fold_file.exists():
        fold = Fold.load(fold_file)
    elif fallback_seed42.exists():
        fold = Fold.load(fallback_seed42)
    else:
        print(f"Split file {fold_file} not found. Generating on the fly for {protocol}...")
        if protocol == "P1":
            folds = generate_p1_splits(labels, esp_ids, n_splits=5, seed=42)
        elif protocol == "P2":
            folds = generate_p2_splits(labels, esp_ids, seed=42)
        elif protocol == "P3":
            folds = generate_p3_splits(labels, esp_ids, seed=42)
        elif protocol == "P4":
            folds = generate_p4_splits(labels, esp_ids, k_pumps=3, n_repeats=5, seed=42)
        elif protocol.startswith("P5"):
            frac = float(protocol.split("_")[1].replace("pct", "")) / 100.0 if "_" in protocol else 0.25
            folds = generate_p5_splits(labels, esp_ids, fraction=frac, seed=42)
        elif protocol.startswith("P7"):
            shots = int(protocol.split("_")[1].replace("shot", "")) if "_" in protocol else 5
            folds = generate_p7_splits(labels, esp_ids, shots_per_class=shots, seed=42)
        else:
            raise ValueError(f"Unknown protocol: {protocol}")
        fold = folds[fold_id]

    # Strict runtime pump leakage assertion for pump-grouped protocols
    if protocol in ["P2", "P3", "P4"] or protocol.startswith("P5"):
        leak_audit = audit_fold_leakage(fold, esp_ids)
        if leak_audit["is_pump_leaked"]:
            raise RuntimeError(f"CRITICAL: Pump leakage detected in {protocol} fold {fold_id}: {leak_audit}")

    # P7: the adaptation shots come from the target pump by design, so the generic audit does
    # not apply. Check instead: no target pump in training, shots and test disjoint, shots
    # only from the target pump.
    if is_p7:
        train_p = set(esp_ids[fold.train_indices].tolist())
        test_p = set(esp_ids[fold.test_indices].tolist())
        shot_p = set(esp_ids[fold.val_indices].tolist())
        overlap = np.intersect1d(fold.val_indices, fold.test_indices)
        if train_p & test_p or len(overlap) > 0 or not shot_p <= test_p:
            raise RuntimeError(
                f"CRITICAL: P7 split invalid in fold {fold_id}: train&test pumps={sorted(train_p & test_p)}, "
                f"shot/test overlap={len(overlap)}, shot pumps={sorted(shot_p)}, test pumps={sorted(test_p)}"
            )

    # 3. Build Scenario
    if scenario_type == "S1":
        scenario = get_canonical_s1_scenario(fold, labels)
    elif scenario_type == "S3":
        scenario = get_s3_scenario(fold, labels, esp_ids, n_groups=3)
    elif scenario_type == "S5":
        scenario = get_s5_scenario(fold, labels, seed=seed)
    else:
        s2_dict = get_s2_permutations(fold, labels)
        if scenario_type in s2_dict:
            scenario = s2_dict[scenario_type]
        else:
            raise ValueError(f"Unknown scenario_type: {scenario_type}")

    num_stages = len(scenario)

    # S5 is online: every sample is seen once, in stream order, in small batches. The joint upper bound
    # stays offline (its tuned epochs). The config keeps the tuned `epochs` value so run IDs stay
    # resumable; for S5 runs it is not used.
    online = scenario_type == "S5" and method_name.lower() != "joint"
    cfg_epochs = epochs
    if online:
        batch_size = S5_BATCH_SIZE
        # GDumb reads the stream once into its memory and then trains only on that memory, so its
        # epochs are passes over the memory, not the stream (Prabhu et al. 2020 is an online method).
        if method_name.lower() != "gdumb":
            epochs = 1

    # 4. Build Model & Strategy
    head_type = "cosine" if method_name == "lucir" else "linear"
    model = build_model(modality=modality, input_dim=in_dim, num_classes=5, head_type=head_type)

    extra_kwargs = dict(method_kwargs or {})
    strategy = build_strategy(
        name=method_name,
        model=model,
        lr=lr,
        buffer_size=buffer_size,
        device=device,
        seed=seed,
        **extra_kwargs
    )

    cl_metrics = CLMetricsCalculator(num_stages=num_stages)
    cl_metrics_bal_acc = CLMetricsCalculator(num_stages=num_stages)
    cost_tracker = CostTracker()
    total_train_time = 0.0

    # Fit scaler strictly on Stage 0 training data only (no look-ahead to future stages)
    scaler = StageWiseScaler(scaler_type="standard")
    stage0_tr = scenario[0].train_indices
    scaler.fit(x_data[stage0_tr].reshape(len(stage0_tr), -1))

    def transform_x(x_arr):
        orig_shape = x_arr.shape
        flat = x_arr.reshape(len(x_arr), -1)
        scaled = scaler.transform(flat)
        return scaled.reshape(orig_shape)

    count_memory = counts_include_memory(method_name, imbalance_strategy)

    def _build_loader_and_criterion(x_arr, y_arr):
        if imbalance_strategy in ["smote", "random_over", "adasyn"] and modality == "tabular":
            x_arr, y_arr = apply_tabular_resampling(x_arr, y_arr, strategy=imbalance_strategy, seed=seed)
        # Class counts for weights/margins: stage labels, plus the replay memory's labels for methods that train
        # on both (memory as it stands at the start of the stage: no look-ahead).
        y_cnt = np.concatenate([y_arr, memory_labels(strategy.buffer)]) if count_memory else y_arr

        if imbalance_strategy in ["class_weighted", "balanced_ce", "balanced_both"]:
            weights = compute_class_weights(y_cnt, num_classes=5, weight_type="inverse")
            strategy.criterion = nn.CrossEntropyLoss(weight=weights.to(device))
        elif imbalance_strategy == "effective_number":
            weights = compute_class_weights(y_cnt, num_classes=5, weight_type="effective_number")
            strategy.criterion = nn.CrossEntropyLoss(weight=weights.to(device))
        elif imbalance_strategy == "focal":
            strategy.criterion = FocalLoss(gamma=2.0)
        elif imbalance_strategy == "ldam":
            cls_counts = np.bincount(y_cnt, minlength=5).tolist()
            strategy.criterion = LDAMLoss(cls_num_list=cls_counts, max_m=0.5, s=30.0)
        elif imbalance_strategy == "balanced_softmax":
            cls_counts = np.bincount(y_cnt, minlength=5).tolist()
            strategy.criterion = BalancedSoftmaxLoss(cls_num_list=cls_counts)

        ds = ESPsetDataset(x_arr, y_arr)
        if imbalance_strategy in ["balanced_sampler", "balanced_both"] and len(np.unique(y_arr)) > 1:
            batch_sampler = BalancedBatchSampler(y_arr, batch_size=batch_size, seed=seed)
            return torch.utils.data.DataLoader(ds, batch_sampler=batch_sampler)
        return get_espset_dataloader(ds, batch_size=batch_size, shuffle=not online)

    # 5. Execute Training (Offline Joint vs Sequential Continual)
    if method_name.lower() == "joint":
        print("\nTraining Joint offline upper bound across all training samples...")
        cost_tracker.start_stage()
        x_tr = transform_x(x_data[fold.train_indices])
        y_tr = labels[fold.train_indices]
        tr_loader = _build_loader_and_criterion(x_tr, y_tr)
        strategy.train_stage(scenario[num_stages - 1], tr_loader, epochs=epochs)
        total_train_time += cost_tracker.stop_stage(0)

        for eval_st in range(num_stages):
            test_indices = scenario[eval_st].task_test_indices
            if len(test_indices) == 0:
                continue
            x_te = transform_x(x_data[test_indices])
            y_te = labels[test_indices]
            te_loader = get_espset_dataloader(ESPsetDataset(x_te, y_te), batch_size=batch_size, shuffle=False)
            eval_res = strategy.evaluate(te_loader, active_classes=scenario[num_stages - 1].cumulative_classes)
            cl_metrics.record_eval(num_stages - 1, eval_st, eval_res["macro_f1"])
            cl_metrics.record_eval(eval_st, eval_st, eval_res["macro_f1"])
            cl_metrics_bal_acc.record_eval(num_stages - 1, eval_st, eval_res["balanced_accuracy"])
            cl_metrics_bal_acc.record_eval(eval_st, eval_st, eval_res["balanced_accuracy"])
    else:
        print(f"\nTraining across {num_stages} sequential stages...")
        cumulative_train_indices = []
        for stage_idx in range(num_stages):
            stage = scenario[stage_idx]
            if method_name.lower() == "cumulative":
                cumulative_train_indices.extend(stage.train_indices.tolist())
                current_indices = np.array(cumulative_train_indices, dtype=np.int64)
            else:
                current_indices = stage.train_indices

            print(f"  --> Stage {stage_idx}: Classes {stage.stage_classes} (Samples: {len(current_indices)})...")
            cost_tracker.start_stage()
            x_tr = transform_x(x_data[current_indices])
            y_tr = labels[current_indices]
            tr_loader = _build_loader_and_criterion(x_tr, y_tr)

            strategy.train_stage(stage, tr_loader, epochs=epochs)
            stage_time = cost_tracker.stop_stage(stage_idx)
            total_train_time += stage_time

            # Evaluate performance on all tasks seen so far
            for eval_st in range(stage_idx + 1):
                test_indices = scenario[eval_st].task_test_indices
                if len(test_indices) == 0:
                    continue
                x_te = transform_x(x_data[test_indices])
                y_te = labels[test_indices]
                te_ds = ESPsetDataset(x_te, y_te)
                te_loader = get_espset_dataloader(te_ds, batch_size=batch_size, shuffle=False)

                eval_res = strategy.evaluate(te_loader, active_classes=scenario[stage_idx].cumulative_classes)
                cl_metrics.record_eval(stage_idx, eval_st, eval_res["macro_f1"])
                cl_metrics_bal_acc.record_eval(stage_idx, eval_st, eval_res["balanced_accuracy"])

    # 6. Final Overall Evaluation on Full Test Set
    all_test_x = transform_x(x_data[fold.test_indices])
    all_test_y = labels[fold.test_indices]
    final_te_ds = ESPsetDataset(all_test_x, all_test_y)
    final_te_loader = get_espset_dataloader(final_te_ds, batch_size=batch_size, shuffle=False)

    # 6a. P7: score the target pump before adaptation, then calibrate on the shots.
    # Both scores use the same test samples (shots excluded), so the gain is a paired comparison.
    pre_adapt = None
    adapt_info: Dict[str, Any] = {}
    if is_p7:
        pre_adapt = strategy.evaluate(final_te_loader, active_classes=list(range(5)))
        shot_x = transform_x(x_data[fold.val_indices])
        shot_y = labels[fold.val_indices]
        # Anchor: `adapt_anchor_per_class` samples of every class from the training pumps
        # (already seen in training, so no leakage) so the head does not learn which classes
        # are absent on the target pump.
        anchor_rng = np.random.RandomState(seed + fold_id)
        train_y = labels[fold.train_indices]
        anchor_idx = []
        for c in np.unique(train_y):
            c_idx = fold.train_indices[train_y == c]
            anchor_idx.extend(anchor_rng.choice(c_idx, size=min(adapt_anchor_per_class, len(c_idx)), replace=False).tolist())
        anchor_idx = np.array(anchor_idx, dtype=np.int64)
        anchor_x = transform_x(x_data[anchor_idx]) if len(anchor_idx) else None
        anchor_y = labels[anchor_idx] if len(anchor_idx) else None
        cost_tracker.start_stage()
        adapt_info = strategy.adapt_few_shot(shot_x, shot_y, steps=adapt_steps, lr=adapt_lr,
                                             anchor_x=anchor_x, anchor_y=anchor_y)
        total_train_time += cost_tracker.stop_stage(num_stages)
        adapt_info["n_shots"] = int(len(shot_y))
        adapt_info["shots_per_class"] = {int(c): int(n) for c, n in zip(*np.unique(shot_y, return_counts=True))}
        adapt_info["n_anchor"] = int(len(anchor_idx))
        print(f"  --> P7 adaptation on {len(shot_y)} target-pump shots {adapt_info['shots_per_class']} "
              f"+ {len(anchor_idx)} training-pump anchor samples: {adapt_info}")

    final_metrics = strategy.evaluate(final_te_loader, active_classes=list(range(5)))
    if pre_adapt is not None:
        for key in ["macro_f1", "balanced_accuracy", "misalignment_recall", "rubbing_recall"]:
            if key in pre_adapt:
                final_metrics[f"pre_adapt_{key}"] = pre_adapt[key]
        final_metrics["adapt_gain_macro_f1"] = final_metrics["macro_f1"] - pre_adapt["macro_f1"]
        final_metrics["adaptation"] = adapt_info
    test_outputs = getattr(strategy, "last_eval_outputs", None)
    predictions_payload = None
    if test_outputs is not None:
        predictions_payload = {
            "y_true": test_outputs["y_true"],
            "y_pred": test_outputs["y_pred"],
            "logits": test_outputs["logits"],
            "test_indices": fold.test_indices,
            "esp_ids": esp_ids[fold.test_indices]
        }

    # Validation evaluation (strictly on training-pump val_indices).
    # Skipped for P7: there val_indices are the target-pump shots the model was just trained on.
    if len(fold.val_indices) > 0 and not is_p7:
        val_x = transform_x(x_data[fold.val_indices])
        val_y = labels[fold.val_indices]
        val_ds = ESPsetDataset(val_x, val_y)
        val_loader = get_espset_dataloader(val_ds, batch_size=batch_size, shuffle=False)
        val_res = strategy.evaluate(val_loader, active_classes=list(range(5)))
        final_metrics["val_macro_f1"] = val_res["macro_f1"]

    # Measure latency
    sample_batch = torch.as_tensor(all_test_x[:16], dtype=torch.float32)
    latency_ms = cost_tracker.measure_inference_latency(strategy.model, sample_batch)  # strategy may wrap/grow the model

    cl_summary = cl_metrics.get_summary()
    cl_bal_summary = cl_metrics_bal_acc.get_summary()
    final_metrics["bwt"] = cl_summary["bwt"]
    final_metrics["forgetting"] = cl_summary["forgetting"]
    final_metrics["bwt_bal_acc"] = cl_bal_summary["bwt"]
    final_metrics["forgetting_bal_acc"] = cl_bal_summary["forgetting"]
    final_metrics["held_out_pumps"] = [int(p) for p in fold.test_pumps]

    timing_memory = {
        "total_train_time_sec": total_train_time,
        "peak_memory_mb": cost_tracker.get_peak_memory_mb(),
        "inference_latency_ms": latency_ms
    }

    # 7. Persistence & Registry
    config = build_experiment_config(
        method_name=method_name,
        protocol=protocol,
        fold_id=fold_id,
        scenario_type=scenario_type,
        modality=modality,
        imbalance_strategy=imbalance_strategy,
        buffer_size=buffer_size,
        epochs=cfg_epochs,
        seed=seed,
        tuned=tuned,
        method_kwargs=method_kwargs,
        lr=lr,
        adaptation={"steps": adapt_steps, "lr": adapt_lr, "anchor_per_class": adapt_anchor_per_class} if is_p7 else None
    )

    run_id = compute_run_id(config)
    run_dir = save_run_results(
        run_id,
        config,
        final_metrics,
        cl_metrics.r_matrix,
        timing_memory,
        predictions=predictions_payload,
        r_matrix_bal_acc=cl_metrics_bal_acc.r_matrix
    )
    register_run(run_id, {
        "config": config,
        "macro_f1": final_metrics["macro_f1"],
        "raw_accuracy": final_metrics.get("raw_accuracy", np.nan),
        "balanced_accuracy": final_metrics.get("balanced_accuracy", np.nan),
        "bwt": final_metrics["bwt"],
        "misalignment_recall": final_metrics.get("misalignment_recall", np.nan),
        "rubbing_recall": final_metrics.get("rubbing_recall", np.nan),
        "held_out_pumps": final_metrics["held_out_pumps"],
        "n_test_per_class": final_metrics.get("n_test_per_class", {})
    })

    print("\n" + "=" * 80)
    print(f"RUN COMPLETE: {run_id}")
    print(f"Final Macro-F1: {final_metrics['macro_f1']:.4f} | BWT: {final_metrics['bwt']:.4f} | Forgetting: {final_metrics['forgetting']:.4f}")
    print(f"Misalignment Recall: {final_metrics['misalignment_recall']} | Rubbing Recall: {final_metrics['rubbing_recall']}")
    if pre_adapt is not None:
        print(f"P7 before adaptation: Macro-F1 {pre_adapt['macro_f1']:.4f} -> after: {final_metrics['macro_f1']:.4f} "
              f"(gain {final_metrics['adapt_gain_macro_f1']:+.4f})")
    print(f"Saved results to: {run_dir}")
    print("=" * 80)

    return run_id, final_metrics, timing_memory


def main():
    parser = argparse.ArgumentParser(description="Continual Learning Experiment Runner")
    parser.add_argument("--config", type=str, default=None, help="Path to base YAML config")
    parser.add_argument("--method", type=str, default="der_plus", help="CL strategy name")
    parser.add_argument("--protocol", type=str, default="P2", help="Split protocol (P1-P7)")
    parser.add_argument("--scenario", type=str, default="S1", help="Scenario type (S1, S2)")
    parser.add_argument("--modality", type=str, default="tabular", help="Modality (tabular, spectrum_band, patches)")
    parser.add_argument("--imbalance_strategy", type=str, default="none", help="Imbalance strategy (none, class_weighted, effective_number, focal, ldam, balanced_softmax, smote, balanced_sampler)")
    parser.add_argument("--buffer_size", type=int, default=50, help="Replay buffer size (M)")
    parser.add_argument("--epochs", type=int, default=20, help="Epochs per stage")
    parser.add_argument("--fold", type=int, default=0, help="Fold index")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--smoke", action="store_true", help="Run tiny smoke test")

    args = parser.parse_args()

    # Load from config file if supplied
    if args.config:
        config_path = Path(args.config)
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        method_name = cfg.get("method", {}).get("name", args.method)
        protocol = cfg.get("split", {}).get("protocol", args.protocol)
        scenario_type = cfg.get("scenario", {}).get("type", args.scenario)
        modality = cfg.get("representation", {}).get("modality", args.modality)
        imbalance_strategy = cfg.get("imbalance", {}).get("strategy", args.imbalance_strategy)
        buffer_size = cfg.get("method", {}).get("buffer_size", args.buffer_size)
        epochs = cfg.get("method", {}).get("epochs_per_stage", args.epochs)
        fold_id = cfg.get("split", {}).get("fold", args.fold)
        seed = cfg.get("benchmark", {}).get("seed", args.seed)
        smoke = args.smoke or cfg.get("smoke", {}).get("is_smoke", False)
    else:
        method_name = args.method
        protocol = args.protocol
        scenario_type = args.scenario
        modality = args.modality
        imbalance_strategy = args.imbalance_strategy
        buffer_size = args.buffer_size
        epochs = args.epochs
        fold_id = args.fold
        seed = args.seed
        smoke = args.smoke

    run_experiment(
        method_name=method_name,
        protocol=protocol,
        scenario_type=scenario_type,
        modality=modality,
        imbalance_strategy=imbalance_strategy,
        buffer_size=buffer_size,
        epochs=epochs,
        fold_id=fold_id,
        seed=seed,
        smoke=smoke
    )


if __name__ == "__main__":
    main()
