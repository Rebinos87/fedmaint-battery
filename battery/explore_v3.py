"""EXPLORATORY analyses of the v3 study, added AFTER the confirmatory results were seen
(30 Nov 2026). Not pre-registered; no p-value here is part of the Holm family, and all are
reported as exploratory. Reads the frozen outputs and the stored predictions; changes nothing.

    python -I battery/explore_v3.py <processed_v3full> <runs_dir> <analysis_cnn_dir> <out_dir>

E1  federation vs local training, per confirmation source (seeds where local_only ran)
E2  lead-time sensitivity: tau in {25, 50, 100}, conformal and floored policies, c_f = 10
E3  how much regret each decision moves: planner policy vs learning method (figure data)
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import pandas as pd

from battery.analyze_v3 import ALPHA, paired
from battery.planner import (apply_margin, conformal_by_lab, fleet_cost, floored_by_lab)

CF = 10
TAUS = (25, 50, 100)
E2_METHODS = ("fedavg", "learned_group", "mafl", "known_group", "local_only")


def e1(C, out):
    d = C[(C.cf == CF) & (C.policy == "floored") & (C.role == "confirm")]
    sv = d.groupby(["source", "method", "seed"]).regret.mean()
    rows = []
    for src in ("attia", "tongji"):
        loc = sv.loc[(src, "local_only")]
        for m in ("fedavg", "known_group", "learned_group", "mafl"):
            j = pd.concat([sv.loc[(src, m)], loc], axis=1, join="inner")
            r = paired((j.iloc[:, 0] - j.iloc[:, 1]).to_numpy())
            rows.append(dict(source=src, method=m, regret=j.iloc[:, 0].mean(), local=j.iloc[:, 1].mean(),
                             diff=r["mean"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], p_two_sided=r["p"], n=r["n"]))
    res = pd.DataFrame(rows).round(4)
    res.to_csv(f"{out}/E1_federation_vs_local.csv", index=False)
    return res


def e2(processed, runs, out):
    cells = pd.read_csv(f"{processed}/cells.csv").set_index("cell")
    eol, role, source = cells.eol.to_dict(), cells.role.to_dict(), cells.source.to_dict()
    rows = []
    files = [f for f in sorted(glob.glob(f"{runs}/s*_f*_*.parquet"))
             if os.path.basename(f).split("_", 2)[2][:-8] in E2_METHODS]
    for f in files:
        meta = json.load(open(f.replace(".parquet", ".json")))
        pr = pd.read_parquet(f)
        pr = pr.assign(T=pr.cell.astype(str).map(eol).astype(float), site=pr.site.astype(str), cell=pr.cell.astype(str))
        cal, test, tbar = pr[pr.part == "cal"], pr[pr.part == "test"], meta["tbar"]
        for tau in TAUS:
            for pol, g in (("conformal", conformal_by_lab(cal, tau, tbar, ALPHA)),
                           ("floored", floored_by_lab(cal, tau, CF, tbar, ALPHA))):
                fc = fleet_cost(test.assign(z=apply_margin(test, g, tbar)), "z", tau, CF)
                rows.append(fc.assign(regret=fc.cost - fc.oracle, tau=tau, policy=pol, seed=meta["seed"],
                                      method=meta["method"])[["cell", "tau", "policy", "seed", "method", "regret", "failed"]])
    D = pd.concat(rows, ignore_index=True)
    D["role"], D["source"] = D.cell.map(role), D.cell.map(source)
    S = D[D.role == "confirm"].groupby(["tau", "policy", "method", "seed"]).agg(
        regret=("regret", "mean"), fail=("failed", "mean")).reset_index()
    res = S.groupby(["tau", "method", "policy"])[["regret", "fail"]].mean().unstack("policy").round(3)
    res.to_csv(f"{out}/E2_tau_sensitivity.csv")
    # does floored beat conformal at every tau? (mafl, exploratory)
    p1 = []
    for tau in TAUS:
        s = S[(S.tau == tau) & (S.method == "mafl")].pivot(index="seed", columns="policy", values="regret")
        r = paired((s.floored - s.conformal).to_numpy())
        p1.append(dict(tau=tau, diff=r["mean"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], p_two_sided=r["p"], n=r["n"]))
    pd.DataFrame(p1).round(4).to_csv(f"{out}/E2_floored_minus_conformal_mafl.csv", index=False)
    return res


def e3(C, out):
    d = C[(C.cf == CF) & (C.role == "confirm")]
    m = d.groupby(["method", "policy", "seed"]).regret.mean().groupby(["method", "policy"]).mean().unstack("policy")
    m.round(3).to_csv(f"{out}/E3_regret_method_by_policy.csv")
    return m


if __name__ == "__main__":
    processed, runs, an, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    C = pd.read_parquet(f"{an}/cell_results.parquet")
    print(e1(C, out).to_string(index=False))
    print(e3(C, out).round(3).to_string())
    print(e2(processed, runs, out).to_string())
