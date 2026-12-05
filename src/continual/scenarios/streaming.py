"""S5 Streaming scenario: online class-incremental learning with blurry stage boundaries.

The S1 class order ([Normal, Unbalance, Faulty sensor] -> [Rubbing] -> [Misalignment]) arrives as one
ordered stream that is seen once (one pass, small batches, no reshuffling across the stream).
Boundaries are blurry (i-Blurry style, Koh et al. 2022): a fraction `blur` of each later stage's
samples arrives early, mixed into the previous segment, so new classes appear gradually ("drift")
instead of at a clean, announced boundary. The stream is cut into 3 consecutive segments; the model is
scored after each segment, so forgetting/BWT stay comparable with S1.
"""
from typing import List
import numpy as np

from src.continual.splits.base import Fold
from src.continual.scenarios.class_incremental import StageData

S5_BASE_STAGES = [[0, 1, 2], [3], [4]]
S5_BATCH_SIZE = 10  # online setting: small batches, one pass (epochs are ignored)


def get_s5_scenario(fold: Fold, labels: np.ndarray, seed: int = 42, blur: float = 0.1) -> List[StageData]:
    rng = np.random.RandomState(seed)
    tr_y = labels[fold.train_indices]
    seg_idx: List[List[int]] = [[] for _ in S5_BASE_STAGES]
    for k, classes in enumerate(S5_BASE_STAGES):
        idx = rng.permutation(fold.train_indices[np.isin(tr_y, classes)])
        n_early = int(round(blur * len(idx))) if k > 0 else 0
        seg_idx[k - 1 if k > 0 else 0].extend(idx[:n_early].tolist())  # early arrivals join the previous segment
        seg_idx[k].extend(idx[n_early:].tolist())

    stages, seen = [], set()
    test_y, val_y = labels[fold.test_indices], labels[fold.val_indices]
    for k, idx in enumerate(seg_idx):
        tr = rng.permutation(np.asarray(idx, dtype=np.int64))
        new = sorted(set(labels[tr].tolist()) - seen)
        seen |= set(new)
        cum = sorted(seen)
        stages.append(StageData(
            stage_id=k,
            stage_classes=new,
            cumulative_classes=cum,
            train_indices=tr,
            val_indices=fold.val_indices[np.isin(val_y, new)],
            task_test_indices=fold.test_indices[np.isin(test_y, new)],
            test_eval_indices=fold.test_indices[np.isin(test_y, cum)],
        ))
    return stages
