"""Mechanics of the federated engine and the two training-time agents (tiny synthetic data)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest
import torch

from battery.federated import FED_ARMS, _known, _random_groups, cluster_updates, federated
from battery.methods import fedavg
from battery.model import predict

SITES = ["hust_low", "hust_mid", "mit_b1_low", "mit_b1_high", "mit_b2_low"]


def toy_data(seed=0, n=96, L=30, F=7):
    rng = np.random.default_rng(seed)
    data = {}
    for s in SITES:
        sign = 1.0 if s.startswith("mit") else -1.0
        parts = {}
        for part, m in (("train", n), ("val", n // 2)):
            X = rng.normal(0, 1, (m, L, F)).astype(np.float32)
            y = np.clip(500 + sign * 300 * X[:, -1, 0] + rng.normal(0, 20, m), 0, None)
            parts[part] = (X, y, pd.DataFrame({"cell": f"{s}_{part}", "cycle": np.arange(m)}))
        data[s] = parts
    return data


@pytest.fixture(scope="module")
def data():
    torch.set_num_threads(1)
    return toy_data()


def test_engine_reproduces_fedavg_exactly(data):
    E, P = 8, 2
    a, _ = fedavg(data, E, P, seed=3, local_epochs=2)
    b, info = federated(data, E, P, seed=3, local_epochs=2, grouping="global", participation="always")
    X = data["mit_b1_low"]["val"][0]
    for s in data:
        np.testing.assert_array_equal(predict(a[s], X), predict(b[s], X))
    assert info["rounds"] == 3


@pytest.mark.parametrize("arm", sorted(FED_ARMS))
def test_every_arm_spends_exactly_E_local_epochs_per_site(data, arm):
    E, P = 10, 2
    _, info = FED_ARMS[arm](data, E, P, seed=1, local_epochs=2, warmup=2)
    assert set(info["epochs"].values()) == {E}
    psize = info["bytes_up"] / max(1, sum(sum(v) for v in info["joined"].values()))
    assert all(len(v) == info["rounds"] == 4 for v in info["joined"].values())
    assert psize > 0


def test_participation_rules(data):
    E, P, W = 14, 2, 2
    _, always = federated(data, E, P, 0, 2, "global", "always", warmup=W)
    _, rnd = federated(data, E, P, 0, 2, "global", "random", warmup=W)
    _, agent = federated(data, E, P, 0, 2, "global", "agent", warmup=W)
    assert all(all(j == 1 for j in v) for v in always["joined"].values())
    for info in (rnd, agent):
        assert all(all(j == 1 for j in v[:W]) for v in info["joined"].values())   # warm-up forced
    later = [j for v in rnd["joined"].values() for j in v[W:]]
    assert 0 < sum(later) < len(later)
    psize = always["bytes_up"] / (6 * len(SITES))
    for info in (rnd, agent):
        assert info["bytes_up"] == pytest.approx(psize * sum(sum(v) for v in info["joined"].values()))


def test_cluster_updates_finds_structure_and_declines_noise():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 50), rng.normal(0, 1, 50)
    two = np.stack([a + rng.normal(0, .2, 50) for _ in range(4)] + [b + rng.normal(0, .2, 50) for _ in range(5)])
    lab, sil = cluster_updates(two)
    assert len(set(lab)) == 2 and len(set(lab[:4])) == 1 and len(set(lab[4:])) == 1 and sil > 0.5
    same = np.stack([a + rng.normal(0, .05, 50) for _ in range(9)])
    lab, sil = cluster_updates(same)
    assert set(lab) == {0}


def test_known_and_random_groups():
    k = _known(SITES)
    assert k["hust_low"] == k["hust_mid"] != k["mit_b1_low"] == k["mit_b2_low"]
    r1, r2 = _random_groups(SITES, 2, 5), _random_groups(SITES, 2, 5)
    assert r1 == r2
    sizes = np.bincount(list(r1.values()))
    assert sizes.max() - sizes.min() <= 1


def test_learned_grouping_separates_opposite_labs():
    """MIT and HUST toy sites have opposite input-output relations: updates should split them.
    (Needs enough gradient steps in warm-up: with 96 windows per site the split is not found.)"""
    _, info = federated(toy_data(n=1024), 16, 2, 0, 2, "learned", "always", warmup=3)
    g = info["groups"]
    assert len(set(g.values())) >= 2
    assert info["ari"] > 0.5
