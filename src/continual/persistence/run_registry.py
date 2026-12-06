"""Run registry and deterministic configuration hashing."""
import contextlib
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional

from src.continual.utils.paths import get_results_dir


# PDF audit 2026-12-06 (docs/papers/pdf_audit_2026-12-06.md): these share only replay with their papers.
INSPIRED_BY_METHODS = {"dggn_fscfd", "risca_replay", "scil", "uciln"}  # uciln: from its abstract (PDF unreachable)


def get_method_fidelity(method_name: str) -> str:
    """Returns pre-registered fidelity label for a continual learning method."""
    # dyn_expand / memo / foster / expert_gate: simplified (no pruning, no balanced classifier fine-tuning), see methods/architecture
    if method_name.lower() in INSPIRED_BY_METHODS:
        return "INSPIRED-BY"
    paper_methods = {"asbr_cl", "cir_buffer", "dyn_expand", "memo", "foster", "expert_gate"}
    if method_name.lower() in paper_methods:
        return "ADAPTED"
    return "FAITHFUL"


# Count-based imbalance strategies (loss weights / LDAM margins / balanced softmax). For methods that train on
# stage data + replay memory, class counts include the memory labels (Step 5B fix, 2026-12-05): with stage
# labels only, S1's single-class stages give all-ones weights, i.e. plain CE.
COUNT_BASED_IMBALANCE = {"class_weighted", "balanced_ce", "balanced_both", "effective_number", "ldam", "balanced_softmax"}
MEMORY_COUNTED_METHODS = {"er", "balanced_er"}


def counts_include_memory(method_name: str, imbalance_strategy: str) -> bool:
    return method_name.lower() in MEMORY_COUNTED_METHODS and imbalance_strategy in COUNT_BASED_IMBALANCE


def build_experiment_config(
    method_name: str,
    protocol: str = "P2",
    fold_id: int = 0,
    scenario_type: str = "S1",
    modality: str = "tabular",
    imbalance_strategy: str = "none",
    buffer_size: int = 50,
    epochs: int = 20,
    seed: int = 42,
    tuned: bool = False,
    method_kwargs: Optional[Dict[str, Any]] = None,
    lr: Optional[float] = None,
    adaptation: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Builds a canonical, deterministic configuration dictionary for a benchmark run."""
    dim = 7 if modality == "tabular" else (256 if modality == "spectrum_band" else [5, 128])
    fidelity = get_method_fidelity(method_name)
    cfg: Dict[str, Any] = {
        "method": {"name": method_name, "fidelity": fidelity},
        "split": {"protocol": protocol, "fold_id": fold_id},
        "scenario": {"type": scenario_type},
        "representation": {"modality": modality, "dim": dim},
        "imbalance_strategy": imbalance_strategy,
        "buffer_size": buffer_size,
        "epochs": epochs,
        "seed": seed
    }
    if tuned:
        cfg["tuned"] = True
        # lr only enters the hash for tuned runs so default-run IDs stay stable.
        if lr is not None:
            cfg["lr"] = float(lr)
    if method_kwargs:
        cfg["method_kwargs"] = method_kwargs
    # P7 only, so run IDs of all other protocols stay unchanged.
    if adaptation:
        cfg["adaptation"] = adaptation
    # Only these runs get the key, so all other run IDs stay unchanged.
    if counts_include_memory(method_name, imbalance_strategy):
        cfg["imbalance_counts"] = "stage+memory"
    return cfg


def compute_run_id(config: Dict[str, Any]) -> str:
    """Computes a deterministic 12-character SHA-256 hash of the experiment configuration."""
    config_str = json.dumps(config, sort_keys=True, default=str)
    hasher = hashlib.sha256()
    hasher.update(config_str.encode("utf-8"))
    prefix = f"{config.get('method', {}).get('name', 'run')}_{config.get('split', {}).get('protocol', 'P2')}"
    return f"{prefix}_{hasher.hexdigest()[:10]}"


@contextlib.contextmanager
def _manifest_lock(lock_path: Path, timeout: float = 120.0, stale_after: float = 300.0):
    """Cross-process lock via exclusive lock-file creation (works on Windows and POSIX)."""
    start = time.time()
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            break
        except FileExistsError:
            try:
                if time.time() - lock_path.stat().st_mtime > stale_after:
                    lock_path.unlink()  # holder died; reclaim
                    continue
            except FileNotFoundError:
                continue
            if time.time() - start > timeout:
                raise TimeoutError(f"Could not acquire {lock_path} within {timeout}s")
            time.sleep(0.05 + random.random() * 0.1)
    try:
        yield
    finally:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def register_run(run_id: str, run_metadata: Dict[str, Any]):
    """Registers the run into the persistent benchmark manifest.

    Safe for concurrent grid workers: read-modify-write happens under a lock file, and the
    manifest is replaced atomically so a reader never sees a half-written file.
    """
    manifest_path = get_results_dir() / "MANIFEST.json"
    with _manifest_lock(manifest_path.with_suffix(".json.lock")):
        manifest = {}
        if manifest_path.exists():
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)  # do NOT swallow errors: an empty dict here would wipe the manifest

        manifest[run_id] = run_metadata

        tmp_path = manifest_path.with_suffix(f".json.tmp{os.getpid()}")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, default=str)
        os.replace(tmp_path, manifest_path)
