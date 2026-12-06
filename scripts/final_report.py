"""Step 6: rebuild every second-pass summary from saved runs and join them into results/aggregated/FINAL_RESULTS.md.

Exclusions applied by every summary: smoke runs (epochs <= 2), untuned runs (except the tuning-impact table),
legacy runs without imbalance_strategy, and stale ER runs of count-based imbalance strategies (pre memory-count fix).
P7 runs without the training-pump anchor exist only as smoke runs, so the epochs filter removes them.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGG = ROOT / "results" / "aggregated"
PARTS = ["results_so_far", "robustness_summary", "imbalance_summary", "buffer_summary", "modality_summary"]

HEADER = """# ESPset continual-learning benchmark: final results (second pass)

Built by `python scripts/final_report.py` from `results/runs/` only. Every number below comes from saved run files.

Rules applied everywhere: test pumps are never used for tuning, early stopping, scaling or model selection; scalers
are fitted on stage-0 training data; absent classes are NaN (never 0 or 1); 'better'/'worse' only with a
Holm-corrected paired Wilcoxon p < 0.05 on the 11 P3 pump blocks, otherwise 'not distinguishable'; fewer than 6
non-tied blocks is LOW POWER. Smoke runs (epochs <= 2) are excluded.

Known limitation of tuning: HPs were chosen on P2 fold-0 validation pumps (training pumps only). That validation set
contains 0 Misalignment samples (644 Normal, 34 Unbalance, 23 FaultySensor, 46 Rubbing), so tuning cannot reward
learning the last S1 stage. Methods whose tuned setting gives few updates on that 70-sample stage never predict
Misalignment (e.g. balanced_er: 12 epochs x 2 batches; with 21 or 60 epochs it fits all 70 training samples, checked
with scripts/diagnose_balanced_er.py on training data only). Tuned settings are kept as primary, as pre-registered.
"""


def main():
    for p in PARTS:
        print(f"--> {p}")
        subprocess.run([sys.executable, str(ROOT / "scripts" / f"{p}.py")], check=True, cwd=ROOT)
    body = [HEADER]
    for p in PARTS:
        body += ["\n---\n", (AGG / f"{p}.md").read_text(encoding="utf-8")]
    (AGG / "FINAL_RESULTS.md").write_text("\n".join(body), encoding="utf-8")
    print(f"Wrote {AGG / 'FINAL_RESULTS.md'}")


if __name__ == "__main__":
    main()
