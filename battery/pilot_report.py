"""Summarise pilot runs: budget curves (val RMSE) and planner cost on the plan cells.

    python -I battery/pilot_report.py <processed_dir> <pilot_dir>

Calibration (conformal and tuned margins) uses the pooled validation cells; planner cost is
measured on the plan cells. Tbar_site = mean EOL of the site's fit cells.
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import numpy as np
import pandas as pd

from battery.pilot import pilot_split
from battery.planner import apply_margin, conformal_by_lab, fleet_cost, tuned_by_lab

TAUS, CFS, ALPHA = (25, 50, 100), (5, 10, 20), 0.1


def rmse(g):
    return float(np.sqrt(((g.yhat - g.y) ** 2).mean()))


def site_mean(v):
    return v.groupby("site").apply(rmse, include_groups=False).mean() if len(v) else np.nan


def planner_rows(pr, tbar):
    val, plan = pr[pr.part == "val"], pr[pr.part == "plan"].copy()
    rows = []
    for tau in TAUS:
        g_conf = conformal_by_lab(val, tau, tbar, ALPHA)
        for cf in CFS:
            g_tuned = tuned_by_lab(val, tau, cf, tbar)
            for pol, g in (("point", 0.0), ("tuned", g_tuned), ("conformal", g_conf)):
                fc = fleet_cost(plan.assign(z=apply_margin(plan, g, tbar)), "z", tau, cf)
                fc["lab"] = np.where(fc.cell.str.startswith("h"), "hust", "mit")
                gm = g if not isinstance(g, dict) else np.mean([v for k, v in g.items() if k.startswith("mit")])
                gh = g if not isinstance(g, dict) else np.mean([v for k, v in g.items() if k.startswith("hust")])
                rows.append(dict(tau=tau, cf=cf, policy=pol, g=gm, g_hust=gh, regret=(fc.cost - fc.oracle).mean(),
                                 fail=fc.failed.mean(), fail_mit=fc[fc.lab == "mit"].failed.mean(),
                                 fail_hust=fc[fc.lab == "hust"].failed.mean(), cells=len(fc)))
    return rows


def main(processed, d):
    cells = pd.read_csv(f"{processed}/cells.csv")
    eol = cells.set_index("cell").eol
    runs = []
    for f in sorted(glob.glob(f"{d}/s*.parquet")):
        pr = pd.read_parquet(f)
        key = pr.iloc[0][["seed", "method", "E", "e"]].to_dict()
        val = pr[pr.part == "val"]
        key["val_rmse"] = site_mean(val)
        key["val_rmse_mit"] = site_mean(val[val.site.str.startswith("mit")])
        key["val_rmse_hust"] = site_mean(val[val.site.str.startswith("hust")])
        key["val_rmse_rul300"] = site_mean(val[val.y <= 300])
        runs.append((key, pr))
    budget = pd.DataFrame([k for k, _ in runs])
    pd.set_option("display.width", 220)
    print("Validation RUL RMSE (cycles), mean over sites, mean over pilot seeds")
    print(budget.groupby(["method", "e", "E"])[["val_rmse", "val_rmse_mit", "val_rmse_hust", "val_rmse_rul300"]]
          .mean().round(0).to_string())
    budget.to_csv(f"{d}/budget_summary.csv", index=False)

    tbars = {}
    for seed in budget.seed.unique():
        sp = pilot_split(cells, int(seed))
        tbars[seed] = {s: float(eol[v["fit"]].mean()) for s, v in sp.items()}
    rows = []
    for k, pr in runs:
        rows += [{**k, **r} for r in planner_rows(pr, tbars[k["seed"]])]
    pl = pd.DataFrame(rows)
    pl.to_csv(f"{d}/planner_summary.csv", index=False)
    s = pl.groupby(["method", "E", "e", "tau", "cf", "policy"])[["regret", "fail", "fail_mit", "fail_hust", "g", "g_hust"]].mean()
    for tau in TAUS:
        print(f"\nLead time {tau}: regret per cell (cost - oracle) / failure % on plan cells, mean over seeds")
        x = s.xs(tau, level="tau").reset_index()
        x["v"] = x.regret.round(2).astype(str) + " / " + (100 * x.fail).round(0).astype(int).astype(str)
        print(x.pivot_table(index=["method", "E", "e"], columns=["cf", "policy"], values="v", aggfunc="first").to_string())
    print("\nConformal failure rate by lab (alpha = 0.10), mean over seeds; normalised margins g (MIT, HUST)")
    x = s.xs(("conformal", 10), level=("policy", "cf"))[["fail", "fail_mit", "fail_hust", "g", "g_hust"]]
    print(x.round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:3])
