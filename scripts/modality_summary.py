"""Step 6 summary: input representation (tabular / spectrum_band / patches) on S1 P3 (tuned, imbalance none, M=50).

Per method and modality: P3 pooled Macro-F1 (11 held-out pumps concatenated per seed, mean +/- std over seeds),
pooled Misalignment / Rubbing recall, forgetting, train time and inference latency per sample.
Tests per method on the 11 P3 pump blocks: paired Wilcoxon of each modality vs tabular, Holm-corrected (Friedman
needs >= 3 levels, so it is reported when all three modalities are present).
HPs were tuned on tabular features only and reused for the other representations (flagged in the output).

Output: results/aggregated/modality_summary.{md,csv}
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
METHODS = ["joint", "finetune", "er", "gdumb", "icarl", "dggn_fscfd"]
MODS = ["tabular", "spectrum_band", "patches"]


def load(runs_dir):
    rows = [load_single_run(d) for d in sorted(runs_dir.iterdir()) if d.is_dir()]
    df = pd.DataFrame([r for r in rows if r is not None])
    keep = ((df.imbalance_strategy == "none") & df.tuned & (df.epochs > 2) & (df.scenario == "S1")
            & (df.protocol == "P3") & df.method.isin(METHODS) & df.modality.isin(MODS)
            & ((df.buffer_size == 50) | df.method.isin(["joint", "finetune"])))
    return df[keep].copy()


def main(runs_dir: Path = None, out_dir: Path = None):
    runs_dir = runs_dir or RES / "runs"
    out_dir = out_dir or RES / "aggregated"
    df = load(runs_dir)
    lines = ["# Input representation (Step 6): S1, P3 pooled, tuned, imbalance none, M=50", "",
             "HPs were tuned on tabular features only and reused for spectrum_band (Conv1DNet) and patches "
             "(PatchTransformer): the non-tabular rows are 'tabular-tuned', not tuned for their own input. "
             "dyn_expand/memo/foster are not run (their branch split is implemented for the tabular MLP only). "
             "+/- is the standard deviation over seeds. 'better'/'worse' vs tabular only when Holm p < 0.05 on the "
             "11 P3 pump blocks.", ""]
    rows = []
    for m in METHODS:
        g = df[df.method == m]
        if g.empty:
            continue
        v, fr = verdicts(g, col="modality", ref="tabular", what="modalities")
        lines += [f"## {m}", "", fr, "",
                  "| Modality | P3 pooled Macro-F1 | Misalign. recall | Rubbing recall | Forgetting | Train time/run (s) "
                  "| Latency (ms/sample) | vs tabular | Never predicts | seeds |",
                  "|:--|--:|--:|--:|--:|--:|--:|:--|:--|--:|"]
        for mod in MODS:
            gs = g[g.modality == mod]
            pl = pooled(gs, runs_dir, 11) if len(gs) else pd.DataFrame()
            never = sorted({c for x in pl.never for c in x}) if len(pl) else []
            r = dict(method=m, modality=mod, f1=pl.f1.mean() if len(pl) else np.nan,
                     f1_txt=ms(pl.f1) if len(pl) else "n/a", mis=ms(pl.mis) if len(pl) else "n/a",
                     rub=ms(pl.rub) if len(pl) else "n/a", forg=gs.forgetting.mean() if len(gs) else np.nan,
                     time=gs.train_time_sec.mean() if len(gs) else np.nan,
                     lat=gs.inference_latency_ms.mean() if len(gs) else np.nan,
                     vs_tab=v.get(mod, "n/a"), never=", ".join(never) if never else "-", seeds=len(pl))
            rows.append(r)
            lines.append(f"| {mod} | {r['f1_txt']} | {r['mis']} | {r['rub']} | {r['forg']:.3f} | {r['time']:.1f} | "
                         f"{r['lat']:.3f} | {r['vs_tab']} | {r['never']} | {r['seeds']} |")
        lines.append("")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "modality_summary.csv", index=False)
    (out_dir / "modality_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'modality_summary.md'} ({len(df)} runs considered)")


if __name__ == "__main__":
    main()
