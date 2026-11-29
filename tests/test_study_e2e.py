"""End-to-end: study runner + frozen analysis on a tiny synthetic fleet (no real data)."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import pytest

from battery.features import FEATURES

SITES = ["mit_b1_low", "mit_b1_high", "mit_b2_low", "hust_low", "hust_mid", "hust_high"]


def make_processed(path, cells_per_site=6, seed=0):
    rng = np.random.default_rng(seed)
    rows, cells = [], []
    for s in SITES:
        lab = s.split("_")[0]
        for c in range(cells_per_site):
            cell = f"{s}_c{c}"
            T = int(rng.integers(120, 200))
            cells.append(dict(cell=cell, site=s, source=lab, eol=T))
            k = np.arange(1, T)
            fade = 1.1 - 0.2 * k / T
            f = {name: rng.normal(0, .01, len(k)) for name in FEATURES}
            f["q_dis"] = fade + f["q_dis"]
            rows.append(pd.DataFrame({"cell": cell, "site": s, "source": lab, "cycle": k, **f,
                                      "eol": T, "rul": T - k}))
    os.makedirs(path, exist_ok=True)
    pd.concat(rows).to_parquet(f"{path}/cycles.parquet", index=False)
    pd.DataFrame(cells).to_csv(f"{path}/cells.csv", index=False)


V3_SITES = {"mit_b1_low": ("severson", "dev"), "hust_low": ("hust", "dev"),
            "mit_b9_low": ("attia", "confirm"), "mit_b9_high": ("attia", "confirm"),
            "tongji_nca_25": ("tongji", "confirm"), "tongji_ncm_warm": ("tongji", "confirm")}


def test_v3_study_and_frozen_v3_analysis(tmp_path):
    from battery.features import DQ_FEATURES
    proc, runs, out = tmp_path / "processed", tmp_path / "runs", tmp_path / "analysis"
    rng = np.random.default_rng(1)
    rows, cells = [], []
    for s, (src, role) in V3_SITES.items():
        for c in range(6):
            cell = f"{s}_c{c}"
            T = int(rng.integers(120, 200))
            cells.append(dict(cell=cell, site=s, source=src, role=role, eol=T))
            k = np.arange(1, T)
            f = {n: rng.normal(0, .01, len(k)) for n in FEATURES + DQ_FEATURES}
            f["q_dis"] = 1.1 - 0.2 * k / T + f["q_dis"]
            rows.append(pd.DataFrame({"cell": cell, "site": s, "source": src, "cycle": k, **f, "eol": T, "rul": T - k}))
    os.makedirs(proc)
    pd.concat(rows).to_parquet(proc / "cycles.parquet", index=False)
    pd.DataFrame(cells).to_csv(proc / "cells.csv", index=False)
    preds = {"cnn": dict(model="cnn", features="v2"), "linear": dict(model="linear", features="v3", lr_scale=10)}
    for name, extra in preds.items():
        settings = json.dumps(dict(E=8, P=2, local_epochs=2, L=10, train_stride=4, k_folds=2, **extra))
        subprocess.run([sys.executable, "-I", os.path.join(ROOT, "battery", "study.py"), str(proc), str(runs / name),
                        "--seeds", "200", "201", "202", "--folds", "0", "1", "--threads", "1", "--settings", settings,
                        "--methods", "fedavg", "learned_group", "mafl"], check=True, capture_output=True, text=True)
        meta = json.load(open(runs / name / "s200_f0_mafl.json"))
        assert meta["model"] == extra["model"] and meta["features"] == extra["features"]
        for site, d in meta["split"].items():
            assert not set(d["test"]) & (set(d["fit"]) | set(d["val"]) | set(d["cal"]))
    subprocess.run([sys.executable, "-I", os.path.join(ROOT, "battery", "analyze_v3.py"), str(proc), str(out),
                    f"cnn={runs / 'cnn'}", f"linear={runs / 'linear'}"], check=True, capture_output=True, text=True)
    res = json.load(open(out / "hypotheses.json"))
    for name in preds:
        assert {"P1", "P2", "G1", "G2", "M1", "M2"} <= set(res[name])
        for k in ("P1", "G1", "G2", "M1"):
            assert res[name][k]["p_holm"] >= res[name][k]["p"]
    cr = pd.read_parquet(out / "cnn" / "cell_results.parquet")
    n = cr[cr.role == "confirm"].groupby(["seed", "method", "policy", "cf"]).cell.nunique()
    assert (n == 4 * 6).all()
    # floored margin is never below conformal, so it never fails more often
    f = cr.groupby(["seed", "fold", "method", "cf", "policy"]).failed.sum().unstack("policy")
    assert (f["floored"] <= f["conformal"]).all()


def test_study_and_analysis_run_end_to_end(tmp_path):
    proc, runs, out = tmp_path / "processed", tmp_path / "runs", tmp_path / "analysis"
    make_processed(proc)
    settings = json.dumps(dict(E=8, P=2, local_epochs=2, L=10, train_stride=4, k_folds=2))
    cmd = [sys.executable, "-I", os.path.join(ROOT, "battery", "study.py"), str(proc), str(runs),
           "--seeds", "0", "1", "2", "--folds", "0", "1", "--threads", "1", "--settings", settings]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert len(list(runs.glob("*.parquet"))) == 3 * 2 * 10
    # resumable: a second call does nothing
    r = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert r.stdout.strip() == ""
    # no run saw a test cell during training: test cells are disjoint from fit/val/cal
    meta = json.load(open(next(runs.glob("s0_f0_mafl.json"))))
    for site, d in meta["split"].items():
        assert not set(d["test"]) & (set(d["fit"]) | set(d["val"]) | set(d["cal"]))
    subprocess.run([sys.executable, "-I", os.path.join(ROOT, "battery", "analyze.py"), str(proc), str(runs), str(out)],
                   check=True, capture_output=True, text=True)
    res = json.load(open(out / "hypotheses.json"))
    assert {"H1", "H2a", "H2b", "H3a", "H3b", "H4"} <= set(res)
    for k in ("H1", "H2a", "H3b", "H4"):
        assert 0 <= res[k]["p_holm"] <= 1
    cr = pd.read_parquet(out / "cell_results.parquet")
    # every seed tests every cell exactly once per (method, policy, cf)
    n = cr.groupby(["seed", "method", "policy", "cf"]).cell.nunique()
    assert (n == len(SITES) * 6).all()
