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
from src.continual.splits.base import Fold
from src.continual.splits.group_kfold import generate_p2_splits
from src.continual.scenarios.class_incremental import get_canonical_s1_scenario, get_s2_permutations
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
from src.continual.persistence.run_registry import compute_run_id, register_run, build_experiment_config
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
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
):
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

    # 2. Load Split Fold
    splits_dir = get_results_dir() / "splits" / protocol
    fold_file = splits_dir / f"fold_{fold_id}_seed_{seed}.npz"
    if fold_file.exists():
        fold = Fold.load(fold_file)
    else:
        # Fallback generate if not yet generated
        print(f"Split file {fold_file} not found. Generating on the fly...")
        folds = generate_p2_splits(labels, esp_ids, seed=seed)
        fold = folds[fold_id]

    # 3. Build Scenario
    if scenario_type == "S1":
        scenario = get_canonical_s1_scenario(fold, labels)
    else:
        s2_dict = get_s2_permutations(fold, labels)
        if scenario_type in s2_dict:
            scenario = s2_dict[scenario_type]
        else:
            raise ValueError(f"Unknown scenario_type: {scenario_type}")

    num_stages = len(scenario)

    # 4. Build Model & Strategy
    head_type = "cosine" if method_name == "lucir" else "linear"
    model = build_model(modality=modality, input_dim=in_dim, num_classes=5, head_type=head_type)

    strategy = build_strategy(
        name=method_name,
        model=model,
        lr=lr,
        buffer_size=buffer_size,
        device=device,
        seed=seed
    )

    cl_metrics = CLMetricsCalculator(num_stages=num_stages)
    cost_tracker = CostTracker()
    total_train_time = 0.0

    # Fit scaler strictly on fold train data
    scaler = StageWiseScaler(scaler_type="standard")
    scaler.fit(x_data[fold.train_indices].reshape(len(fold.train_indices), -1))

    def transform_x(x_arr):
        orig_shape = x_arr.shape
        flat = x_arr.reshape(len(x_arr), -1)
        scaled = scaler.transform(flat)
        return scaled.reshape(orig_shape)

    # 5. Execute Continual Training across Stages
    print(f"\nTraining across {num_stages} sequential stages...")
    for stage_idx in range(num_stages):
        stage = scenario[stage_idx]
        print(f"  --> Stage {stage_idx}: Classes {stage.stage_classes} (Samples: {len(stage.train_indices)})...")

        cost_tracker.start_stage()
        x_tr = transform_x(x_data[stage.train_indices])
        y_tr = labels[stage.train_indices]

        # Apply data-level resampling (SMOTE / RandomOver) if requested (tabular only)
        if imbalance_strategy in ["smote", "random_over", "adasyn"] and modality == "tabular":
            x_tr, y_tr = apply_tabular_resampling(x_tr, y_tr, strategy=imbalance_strategy, seed=seed)

        # Apply loss-level re-weighting or margin adjustment
        if imbalance_strategy == "class_weighted":
            weights = compute_class_weights(y_tr, num_classes=5, weight_type="inverse")
            strategy.criterion = nn.CrossEntropyLoss(weight=weights.to(device))
        elif imbalance_strategy == "effective_number":
            weights = compute_class_weights(y_tr, num_classes=5, weight_type="effective_number")
            strategy.criterion = nn.CrossEntropyLoss(weight=weights.to(device))
        elif imbalance_strategy == "focal":
            strategy.criterion = FocalLoss(gamma=2.0)
        elif imbalance_strategy == "ldam":
            cls_counts = np.bincount(y_tr, minlength=5).tolist()
            strategy.criterion = LDAMLoss(cls_num_list=cls_counts, max_m=0.5, s=30.0)
        elif imbalance_strategy == "balanced_softmax":
            cls_counts = np.bincount(y_tr, minlength=5).tolist()
            strategy.criterion = BalancedSoftmaxLoss(cls_num_list=cls_counts)

        tr_ds = ESPsetDataset(x_tr, y_tr)

        if imbalance_strategy == "balanced_sampler" and len(np.unique(y_tr)) > 1:
            batch_sampler = BalancedBatchSampler(y_tr, batch_size=batch_size, seed=seed)
            tr_loader = torch.utils.data.DataLoader(tr_ds, batch_sampler=batch_sampler)
        else:
            tr_loader = get_espset_dataloader(tr_ds, batch_size=batch_size, shuffle=True)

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
            score = eval_res.get("balanced_accuracy", eval_res["macro_f1"])
            cl_metrics.record_eval(stage_idx, eval_st, score)

    # 6. Final Overall Evaluation on Full Test Set
    all_test_x = transform_x(x_data[fold.test_indices])
    all_test_y = labels[fold.test_indices]
    final_te_ds = ESPsetDataset(all_test_x, all_test_y)
    final_te_loader = get_espset_dataloader(final_te_ds, batch_size=batch_size, shuffle=False)
    final_metrics = strategy.evaluate(final_te_loader, active_classes=list(range(5)))

    # Measure latency
    sample_batch = torch.as_tensor(all_test_x[:16], dtype=torch.float32)
    latency_ms = cost_tracker.measure_inference_latency(model, sample_batch)

    cl_summary = cl_metrics.get_summary()
    final_metrics["bwt"] = cl_summary["bwt"]
    final_metrics["forgetting"] = cl_summary["forgetting"]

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
        epochs=epochs,
        seed=seed
    )

    run_id = compute_run_id(config)
    run_dir = save_run_results(run_id, config, final_metrics, cl_metrics.r_matrix, timing_memory)
    register_run(run_id, {
        "config": config,
        "macro_f1": final_metrics["macro_f1"],
        "bwt": final_metrics["bwt"],
        "misalignment_recall": final_metrics.get("misalignment_recall", np.nan),
        "rubbing_recall": final_metrics.get("rubbing_recall", np.nan)
    })

    print("\n" + "=" * 80)
    print(f"RUN COMPLETE: {run_id}")
    print(f"Final Macro-F1: {final_metrics['macro_f1']:.4f} | BWT: {final_metrics['bwt']:.4f} | Forgetting: {final_metrics['forgetting']:.4f}")
    print(f"Misalignment Recall: {final_metrics['misalignment_recall']} | Rubbing Recall: {final_metrics['rubbing_recall']}")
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
