"""Tests for the architecture-based methods (dyn_expand, memo) and the S5 streaming scenario."""
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.continual.methods import build_strategy
from src.continual.models.mlp import TabularMLP
from src.continual.scenarios.class_incremental import StageData
from src.continual.scenarios.streaming import get_s5_scenario
from src.continual.splits.base import Fold


def _stage(sid, classes, cum):
    z = np.arange(3)
    return StageData(sid, classes, cum, z, z, z, z)


def _loader(classes, n=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.tensor(classes)[torch.randint(0, len(classes), (n,), generator=g)]
    x = torch.randn(n, 7, generator=g) + y[:, None].float() * 2.0  # separable
    return DataLoader([{"x": x[i], "y": y[i]} for i in range(n)], batch_size=8, shuffle=True)


@pytest.mark.parametrize("name", ["dyn_expand", "memo"])
def test_expansion_grows_and_freezes(name):
    torch.manual_seed(0)
    s = build_strategy(name=name, model=TabularMLP(in_features=7, latent_dim=16), buffer_size=10,
                       device="cpu", seed=1, aux_weight=0.5)
    s.train_stage(_stage(0, [0, 1, 2], [0, 1, 2]), _loader([0, 1, 2]), epochs=2)
    net = s.model
    frozen_before = {k: v.clone() for k, v in net.branches[0].state_dict().items()}
    shared_before = {k: v.clone() for k, v in net.shared.state_dict().items()}

    s.train_stage(_stage(1, [3], [0, 1, 2, 3]), _loader([3], seed=1), epochs=2)
    assert len(net.branches) == 2 and net.head.fc.in_features == 32
    # old branch and shared stem untouched (weights and BatchNorm running stats)
    for k, v in net.branches[0].state_dict().items():
        assert torch.equal(v, frozen_before[k]), k
    for k, v in net.shared.state_dict().items():
        assert torch.equal(v, shared_before[k]), k
    assert (name == "memo") == (len(net.shared) > 0)

    s.train_stage(_stage(2, [4], [0, 1, 2, 3, 4]), _loader([4], seed=2), epochs=2)
    assert len(net.branches) == 3
    x = torch.randn(5, 7)
    assert s.model(x).shape == (5, 5)
    # P7 adaptation path (head + extract_features) works on the grown net
    out = s.adapt_few_shot(np.random.randn(6, 7).astype(np.float32), np.array([0, 1, 2, 3, 4, 0]), steps=3)
    assert out["adapt_steps"] == 3


def test_s5_stream_blurry_and_leak_free():
    rng = np.random.RandomState(0)
    labels = np.concatenate([np.repeat([0, 1, 2], 100), np.repeat(3, 50), np.repeat(4, 20)])
    idx = rng.permutation(len(labels))
    fold = Fold("P2", 0, 42, train_indices=idx[:300], val_indices=np.array([], dtype=np.int64),
                test_indices=idx[300:], train_pumps=[], val_pumps=[], test_pumps=[])
    st = get_s5_scenario(fold, labels, seed=3, blur=0.1)
    assert len(st) == 3
    all_tr = np.concatenate([s.train_indices for s in st])
    assert sorted(all_tr.tolist()) == sorted(fold.train_indices.tolist())  # every training sample once
    assert not set(all_tr.tolist()) & set(fold.test_indices.tolist())
    # blurry: some Rubbing arrives in segment 0, Misalignment first appears in segment 1
    assert 3 in labels[st[0].train_indices] and 3 in st[0].stage_classes
    assert 4 in st[1].stage_classes and 4 not in st[0].cumulative_classes
    assert st[-1].cumulative_classes == [0, 1, 2, 3, 4]
    # same seed -> same stream
    st2 = get_s5_scenario(fold, labels, seed=3, blur=0.1)
    assert all(np.array_equal(a.train_indices, b.train_indices) for a, b in zip(st, st2))


def _s1_run(name, **kw):
    torch.manual_seed(0)
    s = build_strategy(name=name, model=TabularMLP(in_features=7, latent_dim=16), buffer_size=10,
                       device="cpu", seed=1, **kw)
    for sid, (cls, cum) in enumerate([([0, 1, 2], [0, 1, 2]), ([3], [0, 1, 2, 3]), ([4], [0, 1, 2, 3, 4])]):
        s.train_stage(_stage(sid, cls, cum), _loader(cls, n=60, seed=sid), epochs=15)
    return s


def test_foster_compresses_to_one_branch():
    s = _s1_run("foster", kd_weight=1.0)
    assert len(s.model.branches) == 1 and s.model.head.fc.in_features == 16  # grown then compressed
    assert s.model(torch.randn(4, 7)).shape == (4, 5)
    assert s.adapt_few_shot(np.random.randn(5, 7).astype(np.float32), np.arange(5), steps=2)["adapt_steps"] == 2


_MEANS = {0: [0] * 7, 1: [0.8] + [0] * 6, 2: [0, 0.8] + [0] * 5, 3: [1.5] * 4 + [0] * 3, 4: [0] * 3 + [-1.5] * 4}


def _region_data(classes, n, seed):
    """Each stage's classes live in their own region of input space (different features shift)."""
    g = torch.Generator().manual_seed(seed)
    y = torch.tensor(classes)[torch.randint(0, len(classes), (n,), generator=g)]
    x = torch.randn(n, 7, generator=g) * 0.5 + torch.tensor([_MEANS[int(c)] for c in y])
    return x, y


def test_expert_gate_routes_to_the_right_expert():
    torch.manual_seed(0)
    s = build_strategy(name="expert_gate", model=TabularMLP(in_features=7, latent_dim=16), device="cpu", seed=1)
    for sid, (cls, cum) in enumerate([([0, 1, 2], [0, 1, 2]), ([3], [0, 1, 2, 3]), ([4], [0, 1, 2, 3, 4])]):
        x, y = _region_data(cls, 90, sid)
        loader = DataLoader([{"x": x[i], "y": y[i]} for i in range(90)], batch_size=16, shuffle=True)
        s.train_stage(_stage(sid, cls, cum), loader, epochs=30)
    net = s.model
    assert len(net.experts) == 3 and net.classes == [[0, 1, 2], [3], [4]]
    net.eval()
    with torch.no_grad():
        for c in [3, 4]:  # single-class stages: right gate -> right class
            x, _ = _region_data([c], 100, 99)
            assert (net(x).argmax(1) == c).float().mean() > 0.9
        x, _ = _region_data([0, 1, 2], 150, 98)
        assert (net(x).argmax(1) <= 2).float().mean() > 0.9
