"""Domain-Incremental Scenario (S3 across pump groups).

In domain-incremental learning, class labels remain fixed across tasks,
but the input distribution shifts sequentially across distinct pump domains.
"""
from typing import List
import numpy as np

from src.continual.splits.base import Fold
from src.continual.scenarios.class_incremental import StageData


class DomainIncrementalScenario:
    """Manages sequential domain task arrivals across physical pumps."""

    def __init__(
        self,
        fold: Fold,
        labels: np.ndarray,
        esp_ids: np.ndarray,
        pump_stages: List[List[int]],
        scenario_id: str = "S3"
    ):
        self.fold = fold
        self.labels = labels
        self.esp_ids = esp_ids
        self.pump_stages = pump_stages
        self.scenario_id = scenario_id
        self.stages: List[StageData] = self._build_stages()

    def _build_stages(self) -> List[StageData]:
        stages = []
        all_classes = sorted(list(np.unique(self.labels)))

        for stage_idx, current_pumps in enumerate(self.pump_stages):
            # Only samples from training pumps allocated to this stage
            tr_mask = np.isin(self.esp_ids[self.fold.train_indices], current_pumps)
            tr_indices = self.fold.train_indices[tr_mask]

            val_indices = self.fold.val_indices

            stage = StageData(
                stage_id=stage_idx,
                stage_classes=all_classes,
                cumulative_classes=all_classes,
                train_indices=tr_indices,
                val_indices=val_indices,
                task_test_indices=self.fold.test_indices,
                test_eval_indices=self.fold.test_indices
            )
            stages.append(stage)
        return stages

    def __len__(self) -> int:
        return len(self.pump_stages)

    def __getitem__(self, idx: int) -> StageData:
        return self.stages[idx]
