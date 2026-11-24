"""Sanity Checks Runner: Joint, Cumulative, Fine-tuning, and Reference ER (M=50).

Verifies the foundational sanity criteria:
1. Joint > Fine-tuning (in final Macro-F1)
2. Fine-tuning forgets on S1 (BWT < 0, high forgetting on Stage 0)
3. ER (M=50) mitigates catastrophic forgetting compared to Fine-tuning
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

from src.continual.utils.seed import set_seed
from src.continual.utils.paths import get_results_dir
from src.continual.data.espset import ESPset, ESPsetDataset, get_espset_dataloader
from src.continual.data.transforms import StageWiseScaler
from src.continual.splits.group_kfold import generate_p2_splits
from src.continual.scenarios.class_incremental import get_canonical_s1_scenario
from src.continual.models.mlp import TabularMLP
from src.continual.metrics.cl_metrics import CLMetricsCalculator
from src.continual.metrics.cost import CostTracker
from src.continual.methods.bounds.joint import JointStrategy
from src.continual.methods.bounds.cumulative import CumulativeStrategy
from src.continual.methods.bounds.finetune import FineTuningStrategy
from src.continual.methods.replay.er import ExperienceReplayStrategy
from src.continual.persistence.run_registry import compute_run_id, register_run
from src.continual.persistence.writers import save_run_results


def run_strategy_on_s1(
    strategy_name: str,
    fold,
    features: np.ndarray,
    labels: np.ndarray,
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 0.003,
    seed: int = 42,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
):
    set_seed(seed)
    scenario = get_canonical_s1_scenario(fold, labels)
    num_stages = len(scenario)

    # Instantiate model & optimizer
    model = TabularMLP(in_features=7, hidden_dim=64, latent_dim=64, num_classes=5)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    # Instantiate method strategy
    if strategy_name == "finetune":
        strategy = FineTuningStrategy(model, optimizer, criterion, device=device)
    elif strategy_name == "joint":
        strategy = JointStrategy(model, optimizer, criterion, device=device)
    elif strategy_name == "cumulative":
        strategy = CumulativeStrategy(model, optimizer, criterion, device=device)
    elif strategy_name == "er":
        strategy = ExperienceReplayStrategy(
            model, optimizer, buffer_size=50, buffer_type="reservoir", criterion=criterion, device=device, seed=seed
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy_name}")

    cl_metrics = CLMetricsCalculator(num_stages=num_stages)
    cost_tracker = CostTracker()
    total_train_time = 0.0

    # Fit scaler strictly on fold train data
    scaler = StageWiseScaler(scaler_type="standard")
    scaler.fit(features[fold.train_indices])

    # For joint strategy, train on all classes in one go
    if strategy_name == "joint":
        cost_tracker.start_stage()
        # Train dataset containing all training samples
        x_tr = scaler.transform(features[fold.train_indices])
        y_tr = labels[fold.train_indices]
        tr_ds = ESPsetDataset(x_tr, y_tr)
        tr_loader = get_espset_dataloader(tr_ds, batch_size=batch_size, shuffle=True)

        strategy.train_stage(scenario[-1], tr_loader, epochs=epochs * num_stages)
        total_train_time += cost_tracker.stop_stage(0)

        # Evaluate on each stage's task test data
        for eval_st in range(num_stages):
            test_indices = scenario[eval_st].task_test_indices
            if len(test_indices) == 0:
                continue
            x_te = scaler.transform(features[test_indices])
            y_te = labels[test_indices]
            te_ds = ESPsetDataset(x_te, y_te)
            te_loader = get_espset_dataloader(te_ds, batch_size=batch_size, shuffle=False)

            eval_res = strategy.evaluate(te_loader, active_classes=scenario[num_stages - 1].cumulative_classes)
            score = eval_res.get("balanced_accuracy", eval_res["macro_f1"])
            cl_metrics.record_eval(num_stages - 1, eval_st, score)
            cl_metrics.record_eval(eval_st, eval_st, score)

    else:
        # Sequential class-incremental training
        cumulative_train_indices = []

        for stage_idx in range(num_stages):
            stage = scenario[stage_idx]
            cost_tracker.start_stage()

            if strategy_name == "cumulative":
                cumulative_train_indices.extend(stage.train_indices.tolist())
                current_indices = np.array(cumulative_train_indices, dtype=np.int64)
            else:
                current_indices = stage.train_indices

            x_tr = scaler.transform(features[current_indices])
            y_tr = labels[current_indices]
            tr_ds = ESPsetDataset(x_tr, y_tr)
            tr_loader = get_espset_dataloader(tr_ds, batch_size=batch_size, shuffle=True)

            strategy.train_stage(stage, tr_loader, epochs=epochs)
            total_train_time += cost_tracker.stop_stage(stage_idx)

            # Evaluate after stage_idx on all task test partitions up to stage_idx
            for eval_st in range(stage_idx + 1):
                test_indices = scenario[eval_st].task_test_indices
                if len(test_indices) == 0:
                    continue
                x_te = scaler.transform(features[test_indices])
                y_te = labels[test_indices]
                te_ds = ESPsetDataset(x_te, y_te)
                te_loader = get_espset_dataloader(te_ds, batch_size=batch_size, shuffle=False)

                # Class-Incremental: model predicts over ALL classes seen up to current stage_idx
                eval_res = strategy.evaluate(te_loader, active_classes=scenario[stage_idx].cumulative_classes)
                score = eval_res.get("balanced_accuracy", eval_res["macro_f1"])
                cl_metrics.record_eval(stage_idx, eval_st, score)

    # Final overall evaluation across all classes on test fold
    all_test_x = scaler.transform(features[fold.test_indices])
    all_test_y = labels[fold.test_indices]
    final_te_ds = ESPsetDataset(all_test_x, all_test_y)
    final_te_loader = get_espset_dataloader(final_te_ds, batch_size=batch_size, shuffle=False)
    final_metrics = strategy.evaluate(final_te_loader, active_classes=list(range(5)))

    # Measure latency
    sample_batch = torch.as_tensor(all_test_x[:16], dtype=torch.float32)
    latency_ms = cost_tracker.measure_inference_latency(model, sample_batch)

    # Merge continual metrics
    cl_summary = cl_metrics.get_summary()
    final_metrics["bwt"] = cl_summary["bwt"]
    final_metrics["forgetting"] = cl_summary["forgetting"]

    timing_memory = {
        "total_train_time_sec": total_train_time,
        "peak_memory_mb": cost_tracker.get_peak_memory_mb(),
        "inference_latency_ms": latency_ms
    }

    # Configuration dictionary
    config = {
        "method": {"name": strategy_name, "fidelity": "FAITHFUL"},
        "split": {"protocol": "P2", "fold_id": fold.fold_id},
        "scenario": {"type": "S1"},
        "representation": {"modality": "tabular", "dim": 7},
        "epochs": epochs,
        "seed": seed
    }

    run_id = compute_run_id(config)
    save_run_results(run_id, config, final_metrics, cl_metrics.r_matrix, timing_memory)
    register_run(run_id, {"config": config, "macro_f1": final_metrics["macro_f1"], "bwt": final_metrics["bwt"]})

    return run_id, final_metrics, timing_memory


def run_sanity_checks(smoke: bool = False):
    print("=" * 80)
    print(f"RUNNING CONTINUAL LEARNING SANITY CHECKS (Mode: {'SMOKE' if smoke else 'FULL'})")
    print("=" * 80)

    espset = ESPset(load_spectrum=False)
    folds = generate_p2_splits(espset.labels, espset.esp_ids, seed=42)
    fold = folds[0]  # Fold 0 of P2

    epochs = 2 if smoke else 20
    methods = ["joint", "cumulative", "finetune", "er"]
    results = {}

    for m in methods:
        print(f"\n---> Running Method: {m.upper()} (epochs per stage: {epochs})...")
        run_id, metrics, timing = run_strategy_on_s1(
            strategy_name=m,
            fold=fold,
            features=espset.features,
            labels=espset.labels,
            epochs=epochs,
            seed=42
        )
        results[m] = {"metrics": metrics, "timing": timing, "run_id": run_id}
        print(f"     Run ID: {run_id}")
        print(f"     Macro-F1: {metrics['macro_f1']:.4f} | BWT: {metrics['bwt']:.4f} | Forgetting: {metrics['forgetting']:.4f}")
        print(f"     Misalignment Recall: {metrics['misalignment_recall']} | Rubbing Recall: {metrics['rubbing_recall']}")

    print("\n" + "=" * 80)
    print("EVALUATING FOUNDATIONAL SANITY CRITERIA:")
    print("=" * 80)

    # 1. Joint > Fine-tuning
    f1_joint = results["joint"]["metrics"]["macro_f1"]
    f1_ft = results["finetune"]["metrics"]["macro_f1"]
    check1 = f1_joint > f1_ft
    print(f"1. Joint ({f1_joint:.4f}) > Fine-tuning ({f1_ft:.4f}): {'PASSED' if check1 else 'FAILED'}")

    # 2. Fine-tuning forgets on S1
    bwt_ft = results["finetune"]["metrics"]["bwt"]
    check2 = bwt_ft < 0.0 or results["finetune"]["metrics"]["forgetting"] > 0.1
    print(f"2. Fine-tuning Catastrophic Forgetting (BWT = {bwt_ft:.4f}): {'PASSED' if check2 else 'FAILED'}")

    # 3. ER mitigates forgetting vs Fine-tuning
    bwt_er = results["er"]["metrics"]["bwt"]
    f1_er = results["er"]["metrics"]["macro_f1"]
    check3 = (bwt_er > bwt_ft) or (f1_er > f1_ft)
    print(f"3. ER (M=50) Mitigates Forgetting vs FT (BWT: {bwt_er:.4f} vs {bwt_ft:.4f}): {'PASSED' if check3 else 'FAILED'}")

    # Generate overarching Sanity SUMMARY.md
    sanity_summary_path = get_results_dir() / "SANITY_SUMMARY.md"
    write_sanity_summary(sanity_summary_path, results, [check1, check2, check3], smoke)
    print(f"\nWritten Sanity Summary to {sanity_summary_path}")


def write_sanity_summary(path: Path, results: dict, checks: list, smoke: bool):
    md = [
        f"# Continual Learning Sanity Checks Summary ({'Smoke Mode' if smoke else 'Full Mode'})",
        "",
        "| Method | Fidelity | Macro-F1 | BWT | Forgetting | Misalignment Recall | Rubbing Recall | Total Time (s) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |"
    ]
    for m, d in results.items():
        met = d["metrics"]
        t = d["timing"]
        mis = f"{met['misalignment_recall']:.4f}" if not np.isnan(met.get("misalignment_recall", np.nan)) else "NaN"
        rub = f"{met['rubbing_recall']:.4f}" if not np.isnan(met.get("rubbing_recall", np.nan)) else "NaN"
        md.append(f"| {m.upper()} | FAITHFUL | {met['macro_f1']:.4f} | {met['bwt']:.4f} | {met['forgetting']:.4f} | {mis} | {rub} | {t['total_train_time_sec']:.2f}s |")

    md.append("")
    md.append("## Sanity Criteria Verification")
    md.append(f"1. **Joint > Fine-Tuning:** {'PASSED' if checks[0] else 'FAILED'}")
    md.append(f"2. **Fine-Tuning Catastrophic Forgetting on S1:** {'PASSED' if checks[1] else 'FAILED'}")
    md.append(f"3. **ER (M=50) Retention Advantage:** {'PASSED' if checks[2] else 'FAILED'}")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run tiny smoke test (2 epochs, under 1 minute)")
    args = parser.parse_args()
    run_sanity_checks(smoke=args.smoke)
