"""Run registry and deterministic configuration hashing."""
import hashlib
import json
from pathlib import Path
from typing import Any, Dict

from src.continual.utils.paths import get_results_dir


def get_method_fidelity(method_name: str) -> str:
    """Returns pre-registered fidelity label for a continual learning method."""
    paper_methods = {"asbr_cl", "dggn_fscfd", "risca_replay", "scil", "uciln", "cir_buffer"}
    if method_name.lower() in paper_methods:
        return "ADAPTED"
    return "FAITHFUL"


def build_experiment_config(
    method_name: str,
    protocol: str = "P2",
    fold_id: int = 0,
    scenario_type: str = "S1",
    modality: str = "tabular",
    imbalance_strategy: str = "none",
    buffer_size: int = 50,
    epochs: int = 20,
    seed: int = 42
) -> Dict[str, Any]:
    """Builds a canonical, deterministic configuration dictionary for a benchmark run."""
    dim = 7 if modality == "tabular" else (300 if modality == "spectrum_band" else [5, 64])
    fidelity = get_method_fidelity(method_name)
    return {
        "method": {"name": method_name, "fidelity": fidelity},
        "split": {"protocol": protocol, "fold_id": fold_id},
        "scenario": {"type": scenario_type},
        "representation": {"modality": modality, "dim": dim},
        "imbalance_strategy": imbalance_strategy,
        "buffer_size": buffer_size,
        "epochs": epochs,
        "seed": seed
    }


def compute_run_id(config: Dict[str, Any]) -> str:
    """Computes a deterministic 12-character SHA-256 hash of the experiment configuration."""
    config_str = json.dumps(config, sort_keys=True, default=str)
    hasher = hashlib.sha256()
    hasher.update(config_str.encode("utf-8"))
    prefix = f"{config.get('method', {}).get('name', 'run')}_{config.get('split', {}).get('protocol', 'P2')}"
    return f"{prefix}_{hasher.hexdigest()[:10]}"


def register_run(run_id: str, run_metadata: Dict[str, Any]):
    """Registers the run into the persistent benchmark manifest."""
    manifest_path = get_results_dir() / "MANIFEST.json"
    manifest = {}

    if manifest_path.exists():
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception:
            manifest = {}

    manifest[run_id] = run_metadata

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)
