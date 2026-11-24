"""Class-by-pump audit, coverage statistics, and temporal integrity verification."""
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd


def compute_class_by_pump_coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Computes crosstab of class counts across all 11 physical pumps.

    Args:
        df: DataFrame containing 'esp_id' and 'label'

    Returns:
        pd.DataFrame crosstab with counts per (label, esp_id), totals, and class percentages.
    """
    crosstab = pd.crosstab(
        df["label"],
        df["esp_id"],
        margins=True,
        margins_name="Total"
    )
    # Sort classes with Normal first, Misalignment last
    class_order = ["Normal", "Unbalance", "Faulty sensor", "Rubbing", "Misalignment", "Total"]
    existing_order = [c for c in class_order if c in crosstab.index]
    crosstab = crosstab.reindex(existing_order)
    return crosstab


def analyze_misalignment_coverage(df: pd.DataFrame) -> Dict[str, Any]:
    """Analyzes distribution of the rare Misalignment class across pumps."""
    mis = df[df["label"] == "Misalignment"]
    total_mis = len(mis)
    pumps_with_mis = sorted(mis["esp_id"].unique().tolist())
    pumps_without_mis = sorted(list(set(df["esp_id"].unique()) - set(pumps_with_mis)))

    counts_by_pump = mis["esp_id"].value_counts().to_dict()

    return {
        "total_misalignment_samples": total_mis,
        "pumps_present": pumps_with_mis,
        "pumps_absent": pumps_without_mis,
        "counts_per_pump": counts_by_pump,
        "min_count": int(mis["esp_id"].value_counts().min()) if total_mis > 0 else 0,
        "max_count": int(mis["esp_id"].value_counts().max()) if total_mis > 0 else 0,
    }


def verify_temporal_ordering(df: pd.DataFrame) -> Dict[str, Any]:
    """Checks whether the dataset contains a valid, monotonic physical time ordering.

    Investigates:
    1. Does 'id' represent consecutive time-series records for each pump?
    2. Are there explicit timestamps or interval metadata?
    3. Autocorrelation of vibration indicators across sequential row indices within each pump.
    """
    has_explicit_timestamp = any("time" in col.lower() or "date" in col.lower() for col in df.columns)

    # Check row ordering of 'id' per pump
    autocorr_results = {}
    for esp_id, group in df.groupby("esp_id"):
        # Sort by id to examine if sequence exhibits smooth physical autocorrelation
        sorted_grp = group.sort_values("id")
        peak1x = sorted_grp["peak1x"].values
        if len(peak1x) > 10:
            # Lag-1 autocorrelation
            c1 = np.corrcoef(peak1x[:-1], peak1x[1:])[0, 1]
            autocorr_results[int(esp_id)] = float(c1)

    mean_autocorr = float(np.mean(list(autocorr_results.values()))) if autocorr_results else 0.0

    # Decision on whether P6 (Temporal protocol) is physically justified
    # If id is simply a shuffled index or arbitrary identifier without continuous time recording,
    # synthetic temporal ordering must be avoided.
    is_temporal_verified = has_explicit_timestamp and (mean_autocorr > 0.8)

    return {
        "has_explicit_timestamp": has_explicit_timestamp,
        "lag1_autocorrelation_by_pump": autocorr_results,
        "mean_lag1_autocorrelation": mean_autocorr,
        "is_temporal_ordering_verified": is_temporal_verified,
        "recommendation": (
            "Temporal ordering NOT verified: ESPset lacks explicit timestamp columns. "
            "Row 'id' indices cannot be assumed to form a continuous physical time series. "
            "P6 temporal protocol and temporal replay policies (e.g. ASBR-CL temporal rule) "
            "must be adapted or disabled to prevent ungrounded time assumptions."
            if not is_temporal_verified else
            "Temporal ordering verified with physical autocorrelation."
        )
    }
