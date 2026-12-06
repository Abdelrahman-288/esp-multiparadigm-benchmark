"""Diagnose why balanced_er never predicts Misalignment (Step 5C finding). Writes no run files.

Runs ER and balanced_er (tuned, S1, P3, tabular, M=50, imbalance none) on one fold and prints, after each stage:
  - replay-memory class counts,
  - predicted-class histogram on the stage's own training data (did it learn the new class?),
  - predicted-class histogram on the memory samples (does it still know the old classes?).
At the end: confusion matrix on the fold's validation indices (training pumps only; no test-pump data is printed).

Usage: python scripts/diagnose_balanced_er.py [--fold 0] [--seed 42] [--epochs N]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.continual.experiments.run_experiment as rx  # noqa: E402
from src.continual.experiments.grid_runner import load_tuned_config  # noqa: E402
from src.continual.methods.replay.balanced_er import ClassBalancedERStrategy  # noqa: E402
from src.continual.methods.replay.er import ExperienceReplayStrategy  # noqa: E402
from src.continual.methods.replay.buffers import memory_labels  # noqa: E402

NAMES = ["Normal", "Unbalance", "FaultySensor", "Rubbing", "Misalignment"]


def hist(pred):
    c = np.bincount(np.asarray(pred, dtype=np.int64), minlength=5)
    return " ".join(f"{n[:5]}={k}" for n, k in zip(NAMES, c))


@torch.no_grad()
def predict(model, x, device):
    model.eval()
    out = model(torch.as_tensor(x, dtype=torch.float32, device=device)).argmax(1).cpu().numpy()
    model.train()
    return out


def memory_x(buf):
    if hasattr(buf, "buffer_x"):
        return torch.stack([torch.as_tensor(v) for v in buf.buffer_x]).numpy()
    return torch.stack([s for xs in buf.per_class_samples.values() for s in xs]).numpy()


def wrap(cls):
    orig = cls.train_stage

    def train_stage(self, stage, train_loader, val_loader=None, epochs=30):
        res = orig(self, stage, train_loader, val_loader=val_loader, epochs=epochs)
        xs = np.concatenate([b["x"].numpy() for b in train_loader])
        ys = np.concatenate([b["y"].numpy() for b in train_loader])
        mem_y = memory_labels(self.buffer)
        print(f"    stage {stage.stage_id} classes {list(stage.stage_classes)} | last-epoch loss {res['loss'][-1]:.4f}")
        print(f"      memory counts      : {hist(mem_y)}")
        print(f"      stage data  true   : {hist(ys)}")
        print(f"      stage data  pred   : {hist(predict(self.model, xs, self.device))}")
        if len(mem_y):
            print(f"      memory      pred   : {hist(predict(self.model, memory_x(self.buffer), self.device))}")
        return res

    cls.train_stage = train_stage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=None, help="override tuned epochs (e.g. 1 for a quick check)")
    ap.add_argument("--lr", type=float, default=None, help="override tuned lr")
    ap.add_argument("--methods", nargs="+", default=["er", "balanced_er"])
    a = ap.parse_args()

    rx.save_run_results = lambda *args, **kw: "(not saved: diagnostic)"
    rx.register_run = lambda *args, **kw: None
    wrap(ExperienceReplayStrategy)
    wrap(ClassBalancedERStrategy)

    for method in a.methods:
        t = load_tuned_config(method, ROOT / "results" / "tuning")
        epochs = a.epochs or t["epochs"]
        t["lr"] = a.lr or t["lr"]
        print("=" * 80, f"\n{method}: lr {t['lr']:.5f}, epochs {epochs}, fold {a.fold}, seed {a.seed}")
        captured = {}
        orig_eval = rx.build_strategy

        def build_and_keep(*args, **kw):
            captured["s"] = orig_eval(*args, **kw)
            return captured["s"]

        rx.build_strategy = build_and_keep
        rx.run_experiment(method_name=method, protocol="P3", scenario_type="S1", modality="tabular",
                          imbalance_strategy="none", buffer_size=50, epochs=epochs, lr=t["lr"], fold_id=a.fold,
                          seed=a.seed, tuned=True, method_kwargs=t["method_kwargs"])
        rx.build_strategy = orig_eval
        out = captured["s"].last_eval_outputs  # the last evaluate() call in run_experiment is on val_indices
        yt, yp = np.asarray(out["y_true"]), np.asarray(out["y_pred"])
        cm = np.zeros((5, 5), dtype=int)
        np.add.at(cm, (yt, yp), 1)
        print(f"\n  {method} VALIDATION confusion (rows true, cols pred; training pumps only):")
        print("  " + " " * 13 + " ".join(f"{n[:5]:>6}" for n in NAMES))
        for n, row in zip(NAMES, cm):
            print(f"  {n:<13}" + " ".join(f"{v:>6}" for v in row))


if __name__ == "__main__":
    main()
