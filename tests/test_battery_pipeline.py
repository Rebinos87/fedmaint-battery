"""Leakage and labelling tests for the battery pipeline.

Unit tests run on a small synthetic fleet; data tests run on data_battery/processed when
it exists (skipped otherwise).   python -I -m pytest tests/test_battery_pipeline.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import pytest

from battery.build import EXCLUDE, STITCH, balanced_bins, clean_causal, first_step_c_rate
from battery.features import FEATURES, cycle_features
from battery.splits import make_fold
from battery.windows import Scaler, make_windows, site_datasets

PROCESSED = os.path.join(ROOT, "data_battery", "processed")


def toy_fleet(n_sites=3, cells_per_site=7, seed=0):
    rng = np.random.default_rng(seed)
    rows, cells = [], []
    for s in range(n_sites):
        for c in range(cells_per_site):
            cell = f"s{s}c{c}"
            eol = int(rng.integers(60, 120))
            cells.append(dict(cell=cell, site=f"site{s}", eol=eol))
            for k in range(1, eol):
                rows.append(dict(cell=cell, site=f"site{s}", cycle=k, eol=eol, rul=eol - k,
                                 **{f: rng.normal(s, 1) for f in FEATURES}))
    return pd.DataFrame(rows), pd.DataFrame(cells)


# ---------------------------------------------------------------- splits
@pytest.mark.parametrize("seed", [0, 1, 7])
def test_folds_disjoint_and_cover_every_cell_once(seed):
    _, cells = toy_fleet()
    k = 5
    tested = []
    for f in range(k):
        split = make_fold(cells, f, k=k, seed=seed)
        for site, d in split.items():
            tr, ca, te = map(set, (d["train"], d["cal"], d["test"]))
            assert not (tr & ca) and not (tr & te) and not (ca & te)
            assert tr | ca | te == set(cells[cells.site == site].cell)
            assert len(ca) >= 1 and len(tr) >= 1
            tested += d["test"]
    assert sorted(tested) == sorted(cells.cell)


def test_fold_assignment_is_deterministic():
    _, cells = toy_fleet()
    assert make_fold(cells, 2, seed=3) == make_fold(cells, 2, seed=3)
    assert make_fold(cells, 2, seed=3) != make_fold(cells, 2, seed=4)


# ---------------------------------------------------------------- scaling
def test_scaler_uses_training_cells_only():
    cyc, cells = toy_fleet()
    split = make_fold(cells, 0)
    ds = site_datasets(cyc, split, L=10)
    for site, d in split.items():
        x = cyc[cyc.cell.isin(d["train"])][FEATURES].to_numpy()
        np.testing.assert_allclose(ds[site]["scaler"].mean, x.mean(0))
        # corrupting test and calibration cells must not move the scaler
        bad = cyc.copy()
        held = bad.cell.isin(d["test"] + d["cal"])
        bad.loc[held, FEATURES] = 1e6
        np.testing.assert_allclose(Scaler.fit(bad, d["train"]).mean, ds[site]["scaler"].mean)


def test_pooled_scaler_ignores_held_out_cells():
    cyc, cells = toy_fleet()
    split = make_fold(cells, 1)
    a = site_datasets(cyc, split, L=10, scaler_scope="pooled")
    bad = cyc.copy()
    held = [c for d in split.values() for c in d["test"] + d["cal"]]
    bad.loc[bad.cell.isin(held), FEATURES] = -1e6
    b = site_datasets(bad, split, L=10, scaler_scope="pooled")
    site = next(iter(split))
    np.testing.assert_allclose(a[site]["scaler"].mean, b[site]["scaler"].mean)


# ---------------------------------------------------------------- windows
def test_windows_stay_inside_one_cell_and_split():
    cyc, cells = toy_fleet()
    split = make_fold(cells, 0)
    ds = site_datasets(cyc, split, L=10, train_stride=3)
    for site, d in split.items():
        for part in ("train", "cal", "test"):
            X, y, meta = ds[site][part]
            assert set(meta.cell) <= set(d[part])
            assert len(X) == len(y) == len(meta)


def test_window_contents_and_label():
    cyc, cells = toy_fleet(n_sites=1, cells_per_site=2)
    cell = cells.cell.iloc[0]
    L = 8
    X, y, meta = make_windows(cyc, [cell], L)
    g = cyc[cyc.cell == cell].sort_values("cycle")
    for i in [0, 5, len(X) - 1]:
        k = meta.cycle.iloc[i]
        expect = g[(g.cycle <= k)].tail(L)[FEATURES].to_numpy()
        np.testing.assert_allclose(X[i], expect)
        assert y[i] == g.eol.iloc[0] - k


def test_windows_are_causal():
    """Changing a cell's data after cycle k leaves every window ending at <= k unchanged."""
    cyc, cells = toy_fleet(n_sites=1, cells_per_site=1)
    X0, _, m0 = make_windows(cyc, cells.cell, L=10)
    k = 40
    fut = cyc.copy()
    fut.loc[fut.cycle > k, FEATURES] = 999.0
    X1, _, m1 = make_windows(fut, cells.cell, L=10)
    keep = (m0.cycle <= k).to_numpy()
    np.testing.assert_array_equal(X0[keep], X1[keep])


def _plausible_cycles(n):
    base = dict(q_dis=1.05, q_chg=1.06, ce=1.05 / 1.06, t_chg=25.0, t_dis=19.0,
                v_chg_mean=3.5, v_dis_mean=2.8)
    return pd.DataFrame({"cell": "a", "cycle": np.arange(1, n + 1), **{f: base[f] for f in FEATURES}})


def test_causal_cleaning_fills_from_the_past_only():
    df = _plausible_cycles(4)
    df["q_dis"] = [1.00, 5.00, 1.01, 1.02]  # 5.0 is implausible
    out = clean_causal(df)
    assert out.q_dis.tolist() == [1.00, 1.00, 1.01, 1.02]


def test_spike_filter_removes_one_cycle_dip_and_is_causal():
    df = _plausible_cycles(12)
    q = np.linspace(1.06, 1.05, 12)
    q[8] = 0.95                        # one-cycle dip
    df["q_dis"] = q
    out = clean_causal(df).set_index("cycle")
    assert out.q_dis[9] == pytest.approx(q[7])       # replaced by the previous value
    assert out.q_dis[10] == pytest.approx(q[9])      # next cycle untouched
    # future values cannot change the cleaned value of an earlier cycle
    df2 = df.copy()
    df2.loc[df2.cycle > 9, "q_dis"] = 0.85
    out2 = clean_causal(df2).set_index("cycle")
    assert out2.q_dis[:9].tolist() == out.q_dis[:9].tolist()


# ---------------------------------------------------------------- helpers
def test_policy_parsing_and_bins():
    assert first_step_c_rate("5.4C(40%)-3.6C") == 5.4
    assert first_step_c_rate("4C(31%)-5") == 4.0
    assert first_step_c_rate("5.3C(54%)-4C-newstructure") == 5.3
    g = balanced_bins([1, 1, 2, 2, 3, 3, 3], 2)
    assert len(set(zip([1, 1, 2, 2, 3, 3, 3], g))) == 3  # equal values share a bin


def test_cycle_features_on_synthetic_cycle():
    t = np.linspace(0, 60, 601)                      # minutes
    i = np.where(t < 30, 1.1, -1.1)                  # 1C charge then 1C discharge
    v = np.where(t < 30, 3.4, 3.0)
    f = cycle_features(t, i, v, q_dis_ah=0.55)
    assert abs(f["t_chg"] - 30) < 0.2 and abs(f["t_dis"] - 30) < 0.2
    assert abs(f["q_chg"] - 0.55) < 0.01
    assert abs(f["v_chg_mean"] - 3.4) < 1e-6 and abs(f["v_dis_mean"] - 3.0) < 1e-6


# ---------------------------------------------------------------- real data
needs_data = pytest.mark.skipif(not os.path.exists(os.path.join(PROCESSED, "cycles.parquet")),
                                reason="processed battery data not built")


@pytest.fixture(scope="module")
def real():
    return (pd.read_parquet(os.path.join(PROCESSED, "cycles.parquet")),
            pd.read_csv(os.path.join(PROCESSED, "cells.csv")))


@needs_data
def test_real_cell_counts_and_exclusions(real):
    cyc, cells = real
    assert (cells.source == "severson").sum() == 124
    assert (cells.source == "hust").sum() == 77
    assert not set(EXCLUDE) & set(cells.cell)
    assert not set(STITCH.values()) & set(cells.cell)
    assert cells.site.nunique() == 9
    assert set(cyc.cell) == set(cells.cell)


@needs_data
def test_real_labels(real):
    cyc, _ = real
    assert (cyc.cycle < cyc.eol).all()
    assert (cyc.rul == cyc.eol - cyc.cycle).all()
    assert not cyc[FEATURES].isna().any().any()
    assert cyc.groupby("cell").cycle.apply(lambda c: c.is_monotonic_increasing and c.is_unique).all()


@needs_data
def test_real_stitched_cells_are_continuous(real):
    cyc, cells = real
    eol = cells.set_index("cell").eol
    for a in STITCH:
        assert eol[a] > 1400
        q = cyc[cyc.cell == a].sort_values("cycle").q_dis.to_numpy()
        assert np.abs(np.diff(q)).max() < 0.05


@needs_data
def test_real_one_site_per_policy(real):
    _, cells = real
    for src, g in cells.groupby("source"):
        key = ["batch", "policy"] if src == "severson" else ["policy"]
        assert (g.groupby(key).site.nunique() == 1).all()
