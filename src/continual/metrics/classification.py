"""Classification metrics with strict handling for extreme imbalance and absent classes."""
import warnings
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    matthews_corrcoef
)

# Silence benign warning when evaluating in single-head class-incremental setting
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", category=UndefinedMetricWarning, module="sklearn")

from src.continual.data.espset import CLASS_NAMES


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    all_classes: Optional[List[int]] = None
) -> Dict[str, Union[float, Dict[str, float], list]]:
    """Computes comprehensive classification metrics with absent class masking.

    Args:
        y_true: Ground truth labels (1D numpy array)
        y_pred: Predicted class labels (1D numpy array)
        all_classes: List of all valid class IDs (default: [0, 1, 2, 3, 4])

    Returns:
        Dictionary with macro_f1, balanced_accuracy, per-class metrics, and confusion matrix.
    """
    if all_classes is None:
        all_classes = list(range(len(CLASS_NAMES)))

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    # Classes actually present in y_true
    present_classes = np.unique(y_true)

    # Per-class metrics
    p, r, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=all_classes,
        zero_division=0
    )

    per_class_f1 = {}
    per_class_recall = {}
    per_class_precision = {}
    valid_f1s = []

    for idx, c_id in enumerate(all_classes):
        c_name = CLASS_NAMES[c_id]
        if c_id in present_classes:
            per_class_f1[c_name] = float(f1[idx])
            per_class_recall[c_name] = float(r[idx])
            per_class_precision[c_name] = float(p[idx])
            valid_f1s.append(float(f1[idx]))
        else:
            # Class completely absent in test set: strictly mask as NaN
            per_class_f1[c_name] = np.nan
            per_class_recall[c_name] = np.nan
            per_class_precision[c_name] = np.nan

    # Primary metric: Macro-F1 across classes actually present in evaluation
    macro_f1 = float(np.mean(valid_f1s)) if valid_f1s else 0.0

    # Balanced accuracy
    bal_acc = float(balanced_accuracy_score(y_true, y_pred)) if len(present_classes) > 1 else 0.0

    # Matthews Correlation Coefficient
    mcc = float(matthews_corrcoef(y_true, y_pred)) if len(present_classes) > 1 else 0.0

    # Confusion matrix over all_classes
    cm = confusion_matrix(y_true, y_pred, labels=all_classes)
    raw_accuracy = float(np.mean(y_true == y_pred)) if len(y_true) > 0 else np.nan
    n_test_per_class = {CLASS_NAMES[c_id]: int(support[idx]) for idx, c_id in enumerate(all_classes)}

    return {
        "macro_f1": macro_f1,
        "raw_accuracy": raw_accuracy,
        "balanced_accuracy": bal_acc,
        "mcc": mcc,
        "misalignment_recall": per_class_recall.get("Misalignment", np.nan),
        "rubbing_recall": per_class_recall.get("Rubbing", np.nan),
        "per_class_f1": per_class_f1,
        "per_class_recall": per_class_recall,
        "per_class_precision": per_class_precision,
        "confusion_matrix": cm.tolist(),
        "support": support.tolist(),
        "n_test_per_class": n_test_per_class
    }
