"""Repository paths and directory resolution."""
from pathlib import Path


def get_repo_root() -> Path:
    """Returns repository root directory."""
    return Path(__file__).resolve().parents[3]


def get_data_dir() -> Path:
    """Returns data directory."""
    return get_repo_root() / "data" / "espset"


def get_results_dir() -> Path:
    """Returns results directory."""
    return get_repo_root() / "results"


def get_configs_dir() -> Path:
    """Returns configs directory."""
    return get_repo_root() / "configs" / "continual"


def get_docs_dir() -> Path:
    """Returns docs directory."""
    return get_repo_root() / "docs"
