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
