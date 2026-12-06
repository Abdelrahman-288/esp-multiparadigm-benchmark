"""Step 5C summary: replay-memory size M in {20, 50, 100, 200, 500} on S1 P3 (tuned, tabular, imbalance none).

Per method and M: P3 pooled Macro-F1 (11 held-out pumps concatenated per seed, mean +/- std over seeds), pooled
Misalignment / Rubbing recall, forgetting, classes never predicted, mean time per run.
Tests per method on the 11 P3 pump blocks: Friedman across M, paired Wilcoxon of each M vs M=50, Holm-corrected
within the method. Tuned HPs were chosen at M=50 and reused for every M (flagged in the output).

Output: results/aggregated/buffer_summary.{md,csv}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from imbalance_summary import verdicts  # noqa: E402
from robustness_summary import ms, pooled  # noqa: E402
from src.continual.reporting.aggregate import load_single_run  # noqa: E402

RES = ROOT / "results"
METHODS = ["er", "balanced_er", "icarl", "gdumb", "dggn_fscfd"]
SIZES = [20, 50, 100, 200, 500]


def load(runs_dir):
    rows = [load_single_run(d) for d in sorted(runs_dir.iterdir()) if d.is_dir()]
    df = pd.DataFrame([r for r in rows if r is not None])
    keep = ((df.modality == "tabular") & (df.imbalance_strategy == "none") & df.tuned & (df.epochs > 2)
            & (df.scenario == "S1") & (df.protocol == "P3") & df.method.isin(METHODS) & df.buffer_size.isin(SIZES))
    return df[keep].copy()


def main(runs_dir: Path = None, out_dir: Path = None):
    runs_dir = runs_dir or RES / "runs"
    out_dir = out_dir or RES / "aggregated"
    df = load(runs_dir)
    lines = ["# Replay-memory size sweep (Step 5C): S1, P3 pooled, tuned, tabular, imbalance none", "",
             "Tuned HPs were chosen at M=50 and reused for every M (not re-tuned). +/- is the standard deviation over "
             "seeds, not a CI. 'better'/'worse' vs M=50 only when Holm p < 0.05 on the 11 P3 pump blocks.", ""]
    rows = []
    for m in METHODS:
        g = df[df.method == m]
        v, fr = verdicts(g.assign(M=g.buffer_size.astype(int)), col="M", ref=50, what="memory sizes")
        lines += [f"## {m}", "", fr, "",
                  "| M | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | Train time/run (s) | vs M=50 "
                  "| Never predicts | seeds |",
                  "|--:|--:|--:|--:|--:|--:|:--|:--|--:|"]
        for size in SIZES:
            gs = g[g.buffer_size == size]
            pl = pooled(gs, runs_dir, 11) if len(gs) else pd.DataFrame()
            never = sorted({c for x in pl.never for c in x}) if len(pl) else []
            t = gs["train_time_sec"].mean() if "train_time_sec" in gs and len(gs) else np.nan
            r = dict(method=m, M=size, f1=pl.f1.mean() if len(pl) else np.nan,
                     f1_txt=ms(pl.f1) if len(pl) else "n/a", mis=ms(pl.mis) if len(pl) else "n/a",
                     rub=ms(pl.rub) if len(pl) else "n/a", forg=gs.forgetting.mean() if len(gs) else np.nan,
                     time=t, vs_50=v.get(size, "n/a"), never=", ".join(never) if never else "-", seeds=len(pl))
            rows.append(r)
            lines.append(f"| {size} | {r['f1_txt']} | {r['mis']} | {r['rub']} | {r['forg']:.3f} | {r['time']:.1f} | "
                         f"{r['vs_50']} | {r['never']} | {r['seeds']} |")
        lines.append("")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "buffer_summary.csv", index=False)
    (out_dir / "buffer_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'buffer_summary.md'} ({len(df)} runs considered)")


if __name__ == "__main__":
    main()
