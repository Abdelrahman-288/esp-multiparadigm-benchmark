"""Continual Learning dynamics metrics: R-Matrix, BWT, FWT, Forgetting, and Intransigence.

Definition of R-Matrix:
R[i, j] is the evaluation metric (e.g. Accuracy or Macro-F1) on Task/Stage j after training on Task/Stage i.
"""
from typing import Dict, Optional, Tuple, Union
import numpy as np


class CLMetricsCalculator:
    """Calculates continual learning progression metrics from an evaluation matrix R."""

    def __init__(self, num_stages: int):
        self.num_stages = num_stages
        # R[i, j]: evaluated on task j after completing training on task i
        self.r_matrix = np.full((num_stages, num_stages), np.nan, dtype=np.float64)

    def record_eval(self, train_stage: int, eval_stage: int, score: float) -> None:
        """Records evaluation score for task eval_stage evaluated after train_stage."""
        self.r_matrix[train_stage, eval_stage] = score

    def compute_bwt(self) -> float:
        """Computes Backward Transfer (BWT).

        BWT = 1/(K-1) * sum_{i=0}^{K-2} (R[K-1, i] - R[i, i])
        Measures how much learning new tasks influences performance on previous tasks.
        Negative BWT indicates catastrophic forgetting.
        """
        k = self.num_stages
        if k <= 1:
            return 0.0

        bwt_terms = []
        for i in range(k - 1):
            if not np.isnan(self.r_matrix[k - 1, i]) and not np.isnan(self.r_matrix[i, i]):
                bwt_terms.append(self.r_matrix[k - 1, i] - self.r_matrix[i, i])

        return float(np.mean(bwt_terms)) if bwt_terms else 0.0

    def compute_forgetting(self) -> float:
        """Computes average catastrophic forgetting across past tasks.

        Forgetting_j = max_{l in {0,...,K-2}} R[l, j] - R[K-1, j]
        Average Forgetting = 1/(K-1) * sum_{j=0}^{K-2} Forgetting_j
        """
        k = self.num_stages
        if k <= 1:
            return 0.0

        forgetting_vals = []
        for j in range(k - 1):
            past_scores = self.r_matrix[: k - 1, j]
            final_score = self.r_matrix[k - 1, j]
            valid_past = past_scores[~np.isnan(past_scores)]
            if len(valid_past) > 0 and not np.isnan(final_score):
                f_j = np.max(valid_past) - final_score
                forgetting_vals.append(max(0.0, f_j))

        return float(np.mean(forgetting_vals)) if forgetting_vals else 0.0

    def compute_average_final_score(self) -> float:
        """Average performance across all seen tasks at the final stage."""
        final_row = self.r_matrix[self.num_stages - 1, :]
        valid = final_row[~np.isnan(final_row)]
        return float(np.mean(valid)) if len(valid) > 0 else 0.0

    def get_summary(self) -> Dict[str, Union[float, list]]:
        """Returns full metrics dictionary."""
        return {
            "bwt": self.compute_bwt(),
            "forgetting": self.compute_forgetting(),
            "average_final_score": self.compute_average_final_score(),
            "r_matrix": self.r_matrix.tolist()
        }
