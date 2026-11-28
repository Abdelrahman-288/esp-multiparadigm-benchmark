"""Library cross-check: our ER vs Avalanche ER (avalanche-lib 0.6.0), S1 / P3 LOPO, tuned ER settings.

Run inside the separate venv (.venv-avalanche), from the repo root:
    .venv-avalanche\\Scripts\\python scripts/er_library_check.py --smoke     # 1 pump, 1 seed, 2 epochs, < 2 min
    .venv-avalanche\\Scripts\\python scripts/er_library_check.py             # 11 pumps x 5 seeds

PRE-REGISTERED PASS RULE (fixed before any library result was seen):
    PASS  if |mean pooled-LOPO Macro-F1 (Avalanche) - mean pooled-LOPO Macro-F1 (ours)| <= 0.05
    The paired Wilcoxon over the 11 pump blocks and the per-class recalls are reported as supporting
    information only; "not significant" is never read as proof that the two are equal.

Identical in both implementations: ESPset tabular features, saved P3 folds, S1 stage order [0,1,2] -> [3] -> [4],
StandardScaler fitted on Stage-0 training data only, TabularMLP (linear head), AdamW(lr, weight_decay=1e-4),
batch size 64, tuned lr and epochs from results/tuning/er.json, buffer M=50, cross-entropy over all 5 logits,
final prediction = argmax over all 5 classes on the held-out pump. Test pumps are used only for that final prediction.

Different by library design (documented, expected to matter little):
    - Avalanche fills its reservoir buffer at the END of each experience; ours inserts samples online during a stage.
      So Avalanche replays nothing during Stage 0, and its buffer holds no Rubbing samples while training Stage 1.
    - Avalanche runs on CPU here; our runs used the GPU.

Outputs (resumable: finished pump/seed files are skipped):
    results/library_check/avalanche_er/P3_f<fold>_s<seed>.npz     (y_true, y_pred, buffer class counts)
    results/library_check/SUMMARY.md and comparison.csv          (smoke: results/library_check/smoke/)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.continual.utils.seed import set_seed  # noqa: E402
from src.continual.data.espset import ESPset  # noqa: E402
from src.continual.data.transforms import StageWiseScaler  # noqa: E402
from src.continual.splits.base import Fold, audit_fold_leakage  # noqa: E402
from src.continual.scenarios.class_incremental import get_canonical_s1_scenario  # noqa: E402
from src.continual.models import build_model  # noqa: E402
from src.continual.metrics.classification import compute_classification_metrics  # noqa: E402

RES = ROOT / "results"
SEEDS = [42, 66, 2024, 3407, 6546]
N_FOLDS = 11
TOLERANCE = 0.05
BUFFER_SIZE = 50
BATCH_SIZE = 64


def load_fold(fold_id: int, seed: int) -> Fold:
    """Same rule as run_experiment: seed-specific split file if present, else the canonical seed-42 file."""
    d = RES / "splits" / "P3"
    f = d / f"fold_{fold_id}_seed_{seed}.npz"
    return Fold.load(f if f.exists() else d / f"fold_{fold_id}_seed_42.npz")


def run_avalanche_er(x_data, labels, esp_ids, fold, seed, lr, epochs, device):
    from avalanche.benchmarks.scenarios.dataset_scenario import benchmark_from_datasets
    from avalanche.benchmarks.utils import _make_taskaware_tensor_classification_dataset as make_dataset
    from avalanche.training.plugins import EvaluationPlugin, ReplayPlugin
    from avalanche.training.storage_policy import ReservoirSamplingBuffer
    from avalanche.training.supervised import Naive

    if audit_fold_leakage(fold, esp_ids)["is_pump_leaked"]:
        raise RuntimeError(f"Pump leakage in P3 fold {fold.fold_id}")

    set_seed(seed)
    scenario = get_canonical_s1_scenario(fold, labels)

    # Scaler fitted on Stage-0 training data only (same as run_experiment)
    scaler = StageWiseScaler(scaler_type="standard")
    s0 = scenario[0].train_indices
    scaler.fit(x_data[s0].reshape(len(s0), -1))

    def to_tensor(idx):
        return torch.tensor(scaler.transform(x_data[idx].reshape(len(idx), -1)), dtype=torch.float32)

    stage_datasets = []
    for i in range(len(scenario)):
        idx = scenario[i].train_indices
        stage_datasets.append(make_dataset(to_tensor(idx), torch.tensor(labels[idx], dtype=torch.long), task_labels=0))
    bench = benchmark_from_datasets(train=stage_datasets)

    model = build_model(modality="tabular", input_dim=7, num_classes=5, head_type="linear")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    replay = ReplayPlugin(mem_size=BUFFER_SIZE, storage_policy=ReservoirSamplingBuffer(max_size=BUFFER_SIZE))
    strategy = Naive(
        model=model, optimizer=optimizer, criterion=torch.nn.CrossEntropyLoss(),
        train_mb_size=BATCH_SIZE, train_epochs=epochs, eval_mb_size=256, device=device,
        plugins=[replay], evaluator=EvaluationPlugin(loggers=[]),
    )
    for exp in bench.train_stream:
        strategy.train(exp, num_workers=0)

    model.eval()
    with torch.no_grad():
        logits = model(to_tensor(fold.test_indices).to(device)).cpu().numpy()
    buffer_counts = np.bincount(np.asarray(list(replay.storage_policy.buffer.targets), dtype=int), minlength=5)
    return labels[fold.test_indices], logits.argmax(axis=1), buffer_counts


def load_our_er(epochs: int):
    """Our tuned ER P3 runs -> {(fold, seed): (y_true, y_pred)}."""
    out = {}
    for d in (RES / "runs").iterdir():
        try:
            c = yaml.safe_load(open(d / "config.yaml", encoding="utf-8"))
        except Exception:
            continue
        if (c.get("method", {}).get("name") == "er" and c.get("tuned") and c.get("epochs") == epochs
                and c.get("scenario", {}).get("type") == "S1" and c.get("representation", {}).get("modality") == "tabular"
                and c.get("imbalance_strategy", "none") == "none" and c.get("buffer_size") == BUFFER_SIZE
                and c.get("split", {}).get("protocol") == "P3"):
            z = np.load(d / "predictions.npz")
            out[(int(c["split"]["fold_id"]), int(c["seed"]))] = (z["y_true"], z["y_pred"])
    return out


def summarize(preds: dict, folds, seeds):
    """Pooled-LOPO metrics per seed + per-pump-block Macro-F1 (mean over seeds)."""
    pooled = []
    for s in seeds:
        keys = [(f, s) for f in folds if (f, s) in preds]
        if not keys:
            continue
        yt = np.concatenate([preds[k][0] for k in keys])
        yp = np.concatenate([preds[k][1] for k in keys])
        m = compute_classification_metrics(yt, yp, all_classes=list(range(5)))
        pooled.append({"seed": s, "n_pumps": len(keys), "macro_f1": m["macro_f1"],
                       "mis_recall": m["misalignment_recall"], "rub_recall": m["rubbing_recall"]})
    blocks = {}
    for f in folds:
        vals = [compute_classification_metrics(*preds[(f, s)], all_classes=list(range(5)))["macro_f1"]
                for s in seeds if (f, s) in preds]
        if vals:
            blocks[f] = float(np.mean(vals))
    cols = ["seed", "n_pumps", "macro_f1", "mis_recall", "rub_recall"]
    return pd.DataFrame(pooled, columns=cols), pd.Series(blocks, dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="P3 pump 0, seed 42, 2 epochs")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    best = json.load(open(RES / "tuning" / "er.json", encoding="utf-8"))["best_config"]
    lr, tuned_epochs = float(best["lr"]), int(best["epochs"])
    epochs = 2 if args.smoke else tuned_epochs
    folds = [0] if args.smoke else list(range(N_FOLDS))
    seeds = [42] if args.smoke else SEEDS

    out_dir = RES / "library_check" / ("smoke" if args.smoke else "")
    run_dir = out_dir / "avalanche_er"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Avalanche ER | lr={lr:.3g} epochs={epochs} M={BUFFER_SIZE} | {len(folds)} pump(s) x {len(seeds)} seed(s)")

    espset = ESPset(load_spectrum=False)
    x_data, labels, esp_ids = espset.features, espset.labels, espset.esp_ids

    lib_preds, buffer_counts = {}, []
    for s in seeds:
        for f in folds:
            path = run_dir / f"P3_f{f}_s{s}.npz"
            if path.exists():
                print(f"  skip  pump-fold {f:2d} seed {s} (done)")
            else:
                t0 = time.time()
                yt, yp, bc = run_avalanche_er(x_data, labels, esp_ids, load_fold(f, s), s, lr, epochs, args.device)
                np.savez(path, y_true=yt, y_pred=yp, buffer_counts=bc)
                print(f"  done  pump-fold {f:2d} seed {s}  {time.time() - t0:5.1f}s  buffer per class {bc.tolist()}")
            z = np.load(path)
            lib_preds[(f, s)] = (z["y_true"], z["y_pred"])
            buffer_counts.append(z["buffer_counts"])

    # Our ER: the full comparison uses the tuned runs; smoke compares against our tuned run of the same pump/seed
    ours = load_our_er(tuned_epochs)
    lib_pool, lib_blocks = summarize(lib_preds, folds, seeds)
    our_pool, our_blocks = summarize(ours, folds, seeds)

    rows = []
    for name, pool in (("ours (src ER)", our_pool), ("Avalanche 0.6.0 ER", lib_pool)):
        rows.append({"implementation": name, "seeds": len(pool),
                     "pumps_per_seed": int(pool.n_pumps.min()) if len(pool) else 0,
                     "macro_f1_mean": pool.macro_f1.mean(), "macro_f1_std": pool.macro_f1.std(ddof=0),
                     "mis_recall_mean": pool.mis_recall.mean(), "rub_recall_mean": pool.rub_recall.mean()})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "comparison.csv", index=False)

    delta = table.macro_f1_mean.iloc[1] - table.macro_f1_mean.iloc[0]
    common = lib_blocks.index.intersection(our_blocks.index)
    diffs = (lib_blocks[common] - our_blocks[common]).values
    n_nonzero = int(np.sum(np.abs(diffs) > 1e-12))
    wil_p = np.nan
    if n_nonzero >= 6:
        from scipy.stats import wilcoxon
        wil_p = float(wilcoxon(lib_blocks[common].values, our_blocks[common].values, zero_method="wilcox").pvalue)

    complete = (not args.smoke and len(lib_pool) == len(SEEDS) and len(our_pool) == len(SEEDS)
                and int(lib_pool.n_pumps.min()) == N_FOLDS and int(our_pool.n_pumps.min()) == N_FOLDS)
    if args.smoke:
        verdict = "SMOKE ONLY (2 epochs vs tuned run): no verdict"
    elif not complete:
        verdict = "INCOMPLETE: missing pumps or seeds, no verdict"
    else:
        verdict = "PASS" if abs(delta) <= TOLERANCE else "FAIL"

    mean_buf = np.mean(buffer_counts, axis=0)
    f = lambda x: "n/a" if pd.isna(x) else f"{x:.3f}"
    lines = [
        f"# Library ER cross-check{' (SMOKE)' if args.smoke else ''}", "",
        f"S1, P3 LOPO, tabular, M={BUFFER_SIZE}, tuned ER settings lr={lr:.3g}, epochs={epochs} "
        f"(ours: epochs={tuned_epochs}). Pre-registered rule: PASS if |delta pooled Macro-F1| <= {TOLERANCE}.", "",
        "| Implementation | Seeds | Pumps/seed | Pooled Macro-F1 | Misalign. recall | Rubbing recall |",
        "|:--|--:|--:|--:|--:|--:|",
    ]
    for _, r in table.iterrows():
        lines.append(f"| {r.implementation} | {r.seeds} | {r.pumps_per_seed} | {f(r.macro_f1_mean)} +/- {f(r.macro_f1_std)} | "
                     f"{f(r.mis_recall_mean)} | {f(r.rub_recall_mean)} |")
    lines += [
        "",
        f"- Delta pooled Macro-F1 (Avalanche - ours): **{delta:+.3f}** (tolerance +/- {TOLERANCE})",
        f"- Paired Wilcoxon over pump blocks: {'n/a' if np.isnan(wil_p) else f'p = {wil_p:.4f}'} "
        f"({n_nonzero}/{len(common)} blocks differ{'; LOW POWER' if n_nonzero < 6 else ''})",
        f"- Avalanche buffer at the end, mean samples per class [Normal, Unbalance, Faulty sensor, Rubbing, Misalignment]: "
        f"{[round(float(v), 1) for v in mean_buf]}",
        f"- **Verdict: {verdict}**", "",
        "+/- is the standard deviation over seeds. Known design difference: Avalanche updates its buffer at the end of each "
        "experience, ours online within each stage.",
    ]
    (out_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'SUMMARY.md'}  ->  {verdict}")


if __name__ == "__main__":
    main()
