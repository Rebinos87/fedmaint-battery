import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from battery.methods import _seed
from battery.planner import (apply_margin, cell_cost, cell_scores, conformal_g, fleet_cost,
                             simulate, tuned_g)


def test_cost_formula():
    assert cell_cost(t_r=90, T=100, cf=10) == pytest.approx(1.1)
    assert cell_cost(t_r=100, T=100, cf=10) == 10
    assert cell_cost(t_r=np.inf, T=100, cf=5) == 5


def test_simulate_orders_with_lead_time():
    cycles = np.arange(1, 101)
    score = 100 - cycles                     # perfect RUL for T = 100
    assert simulate(score, cycles, 100, tau=20) == 80 + 20
    assert simulate(score + 1000, cycles, 100, tau=20) == np.inf


def test_perfect_predictor_is_nearly_oracle():
    T, tau = 300, 25
    k = np.arange(30, T)
    fr = pd.DataFrame({"cell": "a", "cycle": k, "T": T, "s": T - k - 1})  # one-cycle safety
    fc = fleet_cost(fr, "s", tau, cf=10)
    assert not fc.failed.iloc[0]
    assert fc.cost.iloc[0] == pytest.approx(fc.oracle.iloc[0])


def fake_fleet(rng, n, sites=("a", "b"), noise=0.15):
    """Cells whose predictions carry a cell-level bias (correlated within the cell)."""
    rows = []
    for c in range(n):
        site = sites[c % len(sites)]
        scale = 500 if site == "a" else 1500
        T = int(rng.uniform(0.6, 1.4) * scale)
        k = np.arange(30, T)
        bias = rng.normal(0, noise) * scale
        yhat = np.clip(T - k + bias + rng.normal(0, 0.03 * scale, len(k)), 0, None)
        rows.append(pd.DataFrame({"cell": f"c{c}", "site": site, "cycle": k, "T": T, "yhat": yhat}))
    return pd.concat(rows, ignore_index=True), {"a": 500.0, "b": 1500.0}


def test_score_is_exactly_the_minimal_safe_margin():
    rng = np.random.default_rng(3)
    fr, tbar = fake_fleet(rng, 8)
    tau = 50
    s = cell_scores(fr, tau, tbar)
    for cell, sc in s.items():
        g = fr[fr.cell == cell]
        if not np.isfinite(sc) or sc < 0:
            continue
        safe = fleet_cost(g.assign(z=apply_margin(g, sc + 1e-9, tbar)), "z", tau, 10)
        unsafe = fleet_cost(g.assign(z=apply_margin(g, sc - 1e-3, tbar)), "z", tau, 10)
        assert not safe.failed.iloc[0] and unsafe.failed.iloc[0]


def test_conformal_margin_controls_failure_rate():
    """Over many calibration/test draws, failure rate of new cells <= alpha (+ MC slack)."""
    rng = np.random.default_rng(0)
    tau, alpha, fails, total = 50, 0.1, 0, 0
    for _ in range(60):
        cal, tbar = fake_fleet(rng, 30)
        test, _ = fake_fleet(rng, 20)
        g = conformal_g(cell_scores(cal, tau, tbar), alpha)
        fc = fleet_cost(test.assign(z=apply_margin(test, g, tbar)), "z", tau, 10)
        fails += fc.failed.sum(); total += len(fc)
    assert fails / total <= alpha + 0.02


def test_lab_conditional_margin_protects_the_worse_lab():
    """Lab 'hust' has 3x larger normalised errors; pooled calibration under-protects it,
    per-lab calibration keeps its failure rate near alpha."""
    from battery.planner import conformal_by_lab
    rng = np.random.default_rng(5)
    tau, alpha = 50, 0.1

    def fleet(n):
        rows = []
        for c in range(n):
            site = ["mit_a", "mit_b", "hust_a"][c % 3]
            T = int(rng.uniform(600, 1400))
            k = np.arange(30, T)
            sd = 0.05 if site.startswith("mit") else 0.15
            yhat = np.clip(T - k + rng.normal(0, sd) * 1000, 0, None)
            rows.append(pd.DataFrame({"cell": f"c{c}", "site": site, "cycle": k, "T": T, "yhat": yhat}))
        return pd.concat(rows, ignore_index=True)

    tbar = {"mit_a": 1000.0, "mit_b": 1000.0, "hust_a": 1000.0}
    f_pool = f_lab = n = 0
    for _ in range(40):
        cal, test = fleet(60), fleet(30)
        hust = test[test.site == "hust_a"]
        g_pool = conformal_g(cell_scores(cal, tau, tbar), alpha)
        g_lab = conformal_by_lab(cal, tau, tbar, alpha)
        f_pool += fleet_cost(hust.assign(z=apply_margin(hust, g_pool, tbar)), "z", tau, 10).failed.sum()
        f_lab += fleet_cost(hust.assign(z=apply_margin(hust, g_lab, tbar)), "z", tau, 10).failed.sum()
        n += hust.cell.nunique()
    assert f_lab / n <= alpha + 0.03
    assert f_pool / n > f_lab / n


def test_conformal_margin_infinite_with_too_few_cells():
    assert conformal_g([0.1, 0.2, 0.3], alpha=0.1) == np.inf
    assert conformal_g(np.arange(9) / 10, alpha=0.1) == pytest.approx(0.8)


def test_tuned_margin_matches_brute_force():
    rng = np.random.default_rng(1)
    fr, tbar = fake_fleet(rng, 10)
    grid = np.arange(0, 0.31, 0.01)
    brute = [fleet_cost(fr.assign(z=apply_margin(fr, g, tbar)), "z", 40, 10).cost.mean() for g in grid]
    assert tuned_g(fr, 40, 10, tbar, grid) == pytest.approx(grid[int(np.argmin(brute))])


def test_floored_margin_keeps_guarantee_and_is_never_below_conformal():
    """v3: g = max(conformal, tuned) per lab, so g >= conformal and failure <= alpha (+ MC slack)
    even when cost tuning alone would pick a riskier margin (low c_f)."""
    from battery.planner import conformal_by_lab, floored_by_lab
    rng = np.random.default_rng(7)
    tau, alpha, fails, total = 50, 0.1, 0, 0
    for _ in range(40):
        cal, tbar = fake_fleet(rng, 30, sites=("mit_a", "mit_b"))
        test, _ = fake_fleet(rng, 20, sites=("mit_a", "mit_b"))
        tbar = {"mit_a": 1500.0, "mit_b": 1500.0}   # fake_fleet scale is 1500 for sites != "a"
        gf = floored_by_lab(cal, tau, 2, tbar, alpha)   # low c_f: tuning wants a SMALL margin
        gc = conformal_by_lab(cal, tau, tbar, alpha)
        assert all(gf[s] >= gc[s] for s in tbar)
        fc = fleet_cost(test.assign(z=apply_margin(test, gf, tbar)), "z", tau, 2)
        fails += fc.failed.sum(); total += len(fc)
    assert fails / total <= alpha + 0.02


def test_seeds_are_stable_across_processes():
    import subprocess
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from battery.methods import _seed; "
            "print(_seed(3, 'site_a', 7))")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    outs = {subprocess.run([sys.executable, "-I", "-c", code, root], capture_output=True,
                           text=True, check=True).stdout.strip() for _ in range(2)}
    assert outs == {str(_seed(3, "site_a", 7))}
