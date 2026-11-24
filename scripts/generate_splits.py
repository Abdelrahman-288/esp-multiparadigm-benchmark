"""Generates and saves immutable split indices for all protocols (P1, P2, P3, P4, P5, P7).

Writes .npz files into results/splits/<protocol>/ and records SHA-256 hashes into
results/splits/splits_manifest.json for team provenance.
"""
import json
import sys
from pathlib import Path

# Add project root to sys.path
repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

from src.continual.utils.paths import get_results_dir
from src.continual.data.espset import ESPset
from src.continual.splits.random_kfold import generate_p1_splits
from src.continual.splits.group_kfold import generate_p2_splits
from src.continual.splits.lopo import generate_p3_splits
from src.continual.splits.leave_k_pumps import generate_p4_splits
from src.continual.splits.low_data import generate_p5_splits
from src.continual.splits.pump_adaptation import generate_p7_splits
from src.continual.splits.base import audit_fold_leakage


def main():
    print("=" * 80)
    print("GENERATING BENCHMARK SPLITS (P1 - P7)")
    print("=" * 80)

    espset = ESPset(load_spectrum=False)
    labels = espset.labels
    esp_ids = espset.esp_ids

    manifest = {}

    protocols = [
        ("P1", lambda: generate_p1_splits(labels, esp_ids, n_splits=5, seed=42)),
        ("P2", lambda: generate_p2_splits(labels, esp_ids, seed=42)),
        ("P3", lambda: generate_p3_splits(labels, esp_ids, seed=42)),
        ("P4", lambda: generate_p4_splits(labels, esp_ids, k_pumps=3, n_repeats=5, seed=42)),
        ("P5_25pct", lambda: generate_p5_splits(labels, esp_ids, fraction=0.25, seed=42)),
        ("P7_5shot", lambda: generate_p7_splits(labels, esp_ids, shots_per_class=5, seed=42))
    ]

    splits_base_dir = get_results_dir() / "splits"
    splits_base_dir.mkdir(parents=True, exist_ok=True)

    for proto_name, gen_func in protocols:
        print(f"\nProcessing Protocol {proto_name}...")
        folds = gen_func()
        proto_manifest = []

        for fold in folds:
            saved_path = fold.save(output_dir=splits_base_dir / proto_name)
            leakage_info = audit_fold_leakage(fold, esp_ids)

            record = {
                "protocol": fold.protocol,
                "fold_id": int(fold.fold_id),
                "seed": int(fold.seed),
                "file": str(saved_path.relative_to(get_results_dir())),
                "sha256": fold.sha256_hash,
                "train_samples": int(len(fold.train_indices)),
                "val_samples": int(len(fold.val_indices)),
                "test_samples": int(len(fold.test_indices)),
                "train_pumps": [int(p) for p in fold.train_pumps],
                "val_pumps": [int(p) for p in fold.val_pumps],
                "test_pumps": [int(p) for p in fold.test_pumps],
                "pump_leakage_detected": bool(leakage_info["is_pump_leaked"])
            }
            proto_manifest.append(record)
            status_str = "LEAKED (P1 reference)" if leakage_info["is_pump_leaked"] else "ISOLATED (LEAK-FREE)"
            print(f"  Fold {fold.fold_id:<2}: {status_str:<22} | Train: {len(fold.train_indices):<4} Val: {len(fold.val_indices):<4} Test: {len(fold.test_indices):<4} | SHA-256: {fold.sha256_hash[:12]}...")

        manifest[proto_name] = proto_manifest

    manifest_path = splits_base_dir / "splits_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)

    print("\n" + "=" * 80)
    print(f"All protocol splits generated successfully. Manifest written to {manifest_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
