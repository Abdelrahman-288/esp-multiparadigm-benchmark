"""Step 3 test-set comparison: default vs tuned hyperparameters, from saved runs only.

Setting compared (same as tuning): scenario S1, tabular, imbalance 'none', M=50.
  default = untuned runs with epochs == 15 (Step 1 grid)
  tuned   = runs with tuned == True (step3_tuned grid)

Per method:
  - P2 per-fold Macro-F1 (mean +/- std over folds x seeds)
  - P3 per-block Macro-F1: mean over seeds for each held-out pump (11 blocks)
  - P3 pooled-LOPO Macro-F1: predictions pooled over the 11 pumps per seed, mean over seeds
  - Paired two-sided Wilcoxon on the 11 P3 pump blocks (tuned vs default), Holm-corrected across methods.
    "not distinguishable" when Holm p >= 0.05.

Outputs: results/aggregated/tuning_impact.{csv,md}
"""
import collections
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def load():
    recs = []
    preds = collections.defaultdict(lambda: [[], []])  # (method, tuned, seed) -> pooled y_true / y_pred on P3
    for d in sorted((RES / "runs").iterdir()):
        try:
            c = yaml.safe_load(open(d / "config.yaml", encoding="utf-8"))
            m = json.load(open(d / "metrics.json", encoding="utf-8"))
        except Exception:
            continue
        # imbalance_strategy missing/None = legacy duplicate run (see aggregate.load_single_run): skipped
        if (c.get("scenario", {}).get("type") != "S1" or c.get("representation", {}).get("modality") != "tabular"
                or c.get("imbalance_strategy") != "none" or c.get("buffer_size") != 50):
            continue
        tuned = bool(c.get("tuned", False))
        if not tuned and c.get("epochs") != 15:
            continue
        if tuned and (c.get("epochs") or 0) <= 2:  # --smoke runs (2 epochs) never count as results
            continue
        proto = c["split"]["protocol"]
        if proto not in ("P2", "P3"):
            continue
        meth, seed, fold = c["method"]["name"], c["seed"], c["split"]["fold_id"]
        recs.append(dict(method=meth, tuned=tuned, protocol=proto, seed=seed, fold=fold, macro_f1=m["macro_f1"]))
        if proto == "P3":
            z = np.load(d / "predictions.npz")
            yt = [k for k in z.files if "true" in k][0]
            yp = [k for k in z.files if "pred" in k][0]
            preds[(meth, tuned, seed)][0].extend(z[yt].tolist())
            preds[(meth, tuned, seed)][1].extend(z[yp].tolist())
    return pd.DataFrame(recs), preds


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    pv = p[ok][idx]
    m = len(pv)
    adj = np.maximum.accumulate([(m - i) * v for i, v in enumerate(pv)])
    res = np.empty(m)
    res[idx] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


def main():
    df, preds = load()
    rows = []
    for meth in sorted(df.method.unique()):
        r = {"method": meth}
        for tuned, tag in ((False, "default"), (True, "tuned")):
            g = df[(df.method == meth) & (df.tuned == tuned)]
            p2 = g[g.protocol == "P2"].macro_f1
            p3 = g[g.protocol == "P3"]
            r[f"{tag}_P2_mean"], r[f"{tag}_P2_std"], r[f"{tag}_P2_n"] = p2.mean(), p2.std(ddof=0), len(p2)
            blocks = p3.groupby("fold").macro_f1.mean()
            r[f"{tag}_P3_block_mean"], r[f"{tag}_P3_n_runs"] = blocks.mean(), len(p3)
            r[f"_{tag}_blocks"] = blocks
            pooled = [f1_score(a, b, average="macro") for (mm, t, s), (a, b) in preds.items() if mm == meth and t == tuned and a]
            r[f"{tag}_P3_pooled_mean"] = float(np.mean(pooled)) if pooled else np.nan
            r[f"{tag}_P3_pooled_std"] = float(np.std(pooled)) if pooled else np.nan
            r[f"{tag}_P3_pooled_seeds"] = len(pooled)
        d_b, t_b = r.pop("_default_blocks"), r.pop("_tuned_blocks")
        common = d_b.index.intersection(t_b.index)
        r["P3_paired_blocks"] = len(common)
        r["delta_P3_block"] = float((t_b[common] - d_b[common]).mean()) if len(common) else np.nan
        r["delta_P3_pooled"] = r["tuned_P3_pooled_mean"] - r["default_P3_pooled_mean"]
        # Wilcoxon drops blocks where tuned == default (difference 0). Count the blocks it actually uses;
        # with fewer than 6 the test has no power, so we report LOW POWER instead of a p-value.
        diffs = (t_b[common] - d_b[common]).values
        n_nonzero = int(np.sum(np.abs(diffs) > 1e-12))
        r["P3_nonzero_diffs"] = n_nonzero
        if n_nonzero >= 6:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # scipy notes it uses the normal approximation when zeros exist
                r["wilcoxon_p"] = float(wilcoxon(t_b[common].values, d_b[common].values, zero_method="wilcox").pvalue)
        else:
            r["wilcoxon_p"] = np.nan
        rows.append(r)

    out = pd.DataFrame(rows)
    out["holm_p"] = holm(out["wilcoxon_p"].values)

    def concl(r):
        if r.P3_paired_blocks < 11:
            return "incomplete"
        if r.P3_nonzero_diffs < 6:
            return f"not distinguishable (LOW POWER: {r.P3_nonzero_diffs}/11 blocks differ)"
        if r.holm_p >= 0.05:
            return "not distinguishable"
        return "tuned better" if r.delta_P3_block > 0 else "tuned worse"
    out["conclusion"] = out.apply(concl, axis=1)
    out = out.sort_values("tuned_P3_pooled_mean", ascending=False)

    agg = RES / "aggregated"
    agg.mkdir(parents=True, exist_ok=True)
    out.to_csv(agg / "tuning_impact.csv", index=False)

    f = lambda m, s: "n/a" if np.isnan(m) else f"{m:.4f} ± {s:.4f}"
    lines = ["# Step 3: Default vs Tuned Hyperparameters (test set)", "",
             "S1, tabular, imbalance none, M=50. Default = Step 1 runs (lr 0.003, 15 epochs); tuned = best config from "
             "`results/tuning/<method>.json` (20-trial search on P2 fold-0 training-pump validation).", "",
             "Paired two-sided Wilcoxon over the 11 P3 pump blocks (per-block mean over 5 seeds), Holm-corrected across methods.", "",
             "Blocks where tuned and default give the same score are dropped by Wilcoxon; 'Blocks differ' counts the rest. "
             "Fewer than 6 -> LOW POWER, no p-value.", "",
             "| Method | P2 default | P2 tuned | P3 pooled default | P3 pooled tuned | Δ P3 block | Blocks differ | Holm p | Conclusion |",
             "|:--|--:|--:|--:|--:|--:|--:|--:|:--|"]
    for _, r in out.iterrows():
        lines.append(f"| {r.method} | {f(r.default_P2_mean, r.default_P2_std)} | {f(r.tuned_P2_mean, r.tuned_P2_std)} | "
                     f"{f(r.default_P3_pooled_mean, r.default_P3_pooled_std)} | {f(r.tuned_P3_pooled_mean, r.tuned_P3_pooled_std)} | "
                     f"{'n/a' if np.isnan(r.delta_P3_block) else f'{r.delta_P3_block:+.4f}'} | {r.P3_nonzero_diffs}/11 | "
                     f"{'n/a' if np.isnan(r.holm_p) else f'{r.holm_p:.4f}'} | {r.conclusion} |")
    lines += ["", "± is the standard deviation (P2: over folds x seeds; P3 pooled: over seeds), not a confidence interval."]
    (agg / "tuning_impact.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {agg / 'tuning_impact.md'} and tuning_impact.csv ({len(out)} methods)")


if __name__ == "__main__":
    main()
