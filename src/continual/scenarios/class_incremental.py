"""Class-Incremental Scenarios (S1 Canonical & S2 Class-Order Permutations).

A Scenario decides how classes arrive across sequential stages, given a split Fold.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from src.continual.splits.base import Fold


@dataclass
class StageData:
    """Contains sample indices for a single stage in a continual learning scenario."""
    stage_id: int
    stage_classes: List[int]
    cumulative_classes: List[int]
    train_indices: np.ndarray
    val_indices: np.ndarray
    task_test_indices: np.ndarray  # Test samples belonging strictly to this stage's classes
    test_eval_indices: np.ndarray  # Cumulative test samples belonging to all seen classes up to this stage


class ClassIncrementalScenario:
    """Manages sequential stage partitioning for class-incremental learning."""

    def __init__(
        self,
        fold: Fold,
        labels: np.ndarray,
        stage_classes: List[List[int]],
        scenario_id: str = "S1"
    ):
        self.fold = fold
        self.labels = labels
        self.stage_classes = stage_classes
        self.scenario_id = scenario_id
        self.num_stages = len(stage_classes)

        # Pre-compute stages
        self.stages: List[StageData] = self._build_stages()

    def _build_stages(self) -> List[StageData]:
        stages = []
        cumulative_classes = []

        for stage_idx, current_classes in enumerate(self.stage_classes):
            cumulative_classes.extend(current_classes)
            seen_classes = sorted(list(set(cumulative_classes)))

            # Stage training data: ONLY samples from the current stage's newly introduced classes
            stage_train_mask = np.isin(self.labels[self.fold.train_indices], current_classes)
            stage_train_indices = self.fold.train_indices[stage_train_mask]

            # Stage validation data: samples from current stage classes
            stage_val_mask = np.isin(self.labels[self.fold.val_indices], current_classes)
            stage_val_indices = self.fold.val_indices[stage_val_mask]

            # Task-specific test data (strictly current classes)
            task_test_mask = np.isin(self.labels[self.fold.test_indices], current_classes)
            task_test_indices = self.fold.test_indices[task_test_mask]

            # Cumulative evaluation test data at stage_idx: contains all classes seen so far
            stage_test_mask = np.isin(self.labels[self.fold.test_indices], seen_classes)
            stage_test_indices = self.fold.test_indices[stage_test_mask]

            stage = StageData(
                stage_id=stage_idx,
                stage_classes=current_classes,
                cumulative_classes=seen_classes,
                train_indices=stage_train_indices,
                val_indices=stage_val_indices,
                task_test_indices=task_test_indices,
                test_eval_indices=stage_test_indices
            )
            stages.append(stage)

        return stages

    def __len__(self) -> int:
        return self.num_stages

    def __getitem__(self, stage_idx: int) -> StageData:
        return self.stages[stage_idx]


def get_canonical_s1_scenario(fold: Fold, labels: np.ndarray) -> ClassIncrementalScenario:
    """Canonical S1 Setup:
    Stage 0: [Normal (0), Unbalance (1), Faulty sensor (2)]
    Stage 1: [Rubbing (3)]
    Stage 2: [Misalignment (4)]
    """
    s1_stages = [
        [0, 1, 2],
        [3],
        [4]
    ]
    return ClassIncrementalScenario(fold, labels, s1_stages, scenario_id="S1")


def get_s2_permutations(fold: Fold, labels: np.ndarray) -> Dict[str, ClassIncrementalScenario]:
    """S2 Scenarios: Class order robustness permutations."""
    permutations = {
        # Order A: Misalignment first
        "S2_misalignment_first": [
            [4, 0],
            [1],
            [3],
            [2]
        ],
        # Order B: 5 sequential 1-class stages
        "S2_single_class_5stages": [
            [0],
            [1],
            [2],
            [3],
            [4]
        ],
        # Order C: Rubbing first, Sensor last
        "S2_rubbing_first": [
            [3, 0],
            [1, 4],
            [2]
        ],
        # Order D: Unbalance first
        "S2_unbalance_first": [
            [1, 2],
            [0, 3],
            [4]
        ],
        # Order E: Inverted canonical
        "S2_inverted": [
            [4, 3],
            [2],
            [1, 0]
        ]
    }
    return {
        name: ClassIncrementalScenario(fold, labels, stages, scenario_id=name)
        for name, stages in permutations.items()
    }
