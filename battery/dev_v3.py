"""v3 DEVELOPMENT analysis on v2 data (MIT + HUST only; these cells are already seen).

    python -I battery/dev_v3.py planner  <processed> <runs> <out_csv>
    python -I battery/dev_v3.py features <processed_v2> <processed_v3> <runs_v2> <runs_v3_fedavg> <out_dir>

planner   re-plans every stored v2 run with the four policies (point, conformal, tuned,
          floored) at c_f = 10 and reports seed-level regret / failure, plus the paired SDs
          used for the v3 power calculation.
features  ridge / 1-NN with and without the discharge-curve features on the v2 splits, and
          FedAvg RMSE / regret with and without them.
Nothing here touches the Attia or Tongji data.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import numpy as np
import pandas as pd

from battery.analyze import ALPHA, TAU, paired
from battery.planner import (apply_margin, conformal_by_lab, fleet_cost, floored_by_lab, lab_of,
                             tuned_by_lab)

CF = 10


def plan_run(pr, meta, eol, cf=CF):
    pr = pr.assign(T=pr.cell.astype(str).map(eol).astype(float), site=pr.site.astype(str),
                   cell=pr.cell.astype(str))
    tbar = meta["tbar"]
    cal, test = pr[pr.part == "cal"], pr[pr.part == "test"]
    pols = {"point": 0.0, "conformal": conformal_by_lab(cal, TAU, tbar, ALPHA),
            "tuned": tuned_by_lab(cal, TAU, cf, tbar), "floored": floored_by_lab(cal, TAU, cf, tbar, ALPHA)}
    out = []
    for pol, g in pols.items():
        fc = fleet_cost(test.assign(z=apply_margin(test, g, tbar)), "z", TAU, cf)
        fc["lab"] = fc.cell.map(test.drop_duplicates("cell").set_index("cell").site).map(lab_of)
        out.append(fc.assign(policy=pol, regret=fc.cost - fc.oracle))
    err = test.assign(se=(test.yhat - test.y) ** 2)
    rmse = float(err.groupby("site").se.mean().pow(.5).mean())
    return pd.concat(out, ignore_index=True), rmse


def planner(processed, runs, out_csv, methods=None):
    eol = pd.read_csv(f"{processed}/cells.csv").set_index("cell").eol.to_dict()
    rows, rm = [], []
    for f in sorted(glob.glob(f"{runs}/s*_f*_*.parquet")):
        meta = json.load(open(f.replace(".parquet", ".json")))
        if methods and meta["method"] not in methods:
            continue
        c, r = plan_run(pd.read_parquet(f), meta, eol)
        rows.append(c.assign(seed=meta["seed"], method=meta["method"]))
        rm.append(dict(seed=meta["seed"], fold=meta["fold"], method=meta["method"], rmse=r))
    C = pd.concat(rows, ignore_index=True)
    S = C.groupby(["method", "policy", "seed"]).agg(regret=("regret", "mean"), fail=("failed", "mean")).reset_index()
    SL = C.groupby(["method", "policy", "lab", "seed"]).agg(regret=("regret", "mean"), fail=("failed", "mean")).reset_index()
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    S.to_csv(out_csv, index=False)
    SL.to_csv(out_csv.replace(".csv", "_by_lab.csv"), index=False)
    pd.DataFrame(rm).to_csv(out_csv.replace(".csv", "_rmse.csv"), index=False)
    return S, SL


def summary(S, SL):
    print(S.groupby(["method", "policy"])[["regret", "fail"]].mean().unstack("policy").round(3).to_string())
    print(SL.groupby(["policy", "lab"])[["regret", "fail"]].mean().unstack("lab").round(3).to_string())
    v = lambda m, p: S[(S.method == m) & (S.policy == p)].set_index("seed").regret.sort_index()
    for name, a, b in [("floored - conformal (mafl)", v("mafl", "floored"), v("mafl", "conformal")),
                       ("floored - tuned (mafl)", v("mafl", "floored"), v("mafl", "tuned")),
                       ("mafl - fedavg (floored)", v("mafl", "floored"), v("fedavg", "floored")),
                       ("mafl - learned_group (floored)", v("mafl", "floored"), v("learned_group", "floored")),
                       ("mafl - learned_group (conformal)", v("mafl", "conformal"), v("learned_group", "conformal"))]:
        d = (a - b).dropna()
        r = paired(d)
        print(f"{name:36s} mean {r['mean']:+.3f}  CI [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]  SD {d.std(ddof=1):.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "planner":
        S, SL = planner(*sys.argv[2:5])
        summary(S, SL)
