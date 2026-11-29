"""Frozen analysis for the v3 confirmatory study (PREREGISTRATION_v3.md). Do not change after
the pre-registration commit; later changes go under 'Deviations' there.

    python -I battery/analyze_v3.py <processed_v3full> <out_dir> <name>=<runs_dir> [<name>=<runs_dir> ...]

One runs directory per predictor (cnn: CNN on the 7 per-cycle features; linear: linear model on
those + 3 discharge-curve features). The hypotheses are tested for each predictor; Holm runs
over P1, G1, G2, M1 of ALL predictors together (8 tests for two predictors).

Planner: margins calibrated per lab (mit incl. Attia, hust, tongji) on each run's
calibration cells, applied to its test cells; policies point, conformal, tuned, floored
(= max(conformal, tuned)). Primary population: CONFIRMATION test cells (Attia + Tongji),
role == 'confirm' in cells.csv. Unit: study seed (each seed's 5 folds test every cell once).
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import numpy as np
import pandas as pd
from scipy import stats

from battery.analyze import holm
from battery.analyze import paired as _paired


def paired(d, alt="two-sided", null=0.0):
    """analyze.paired, but a test whose differences all equal the null (zero variance, t = 0/0)
    gets p = 1 (conservative) instead of NaN."""
    r = _paired(d, alt, null)
    if not np.isfinite(r["p"]):
        r["p"] = 1.0
    return r
from battery.planner import (apply_margin, conformal_by_lab, fleet_cost, floored_by_lab, lab_of,
                             tuned_by_lab)

TAU, ALPHA, CFS, CF_PRIMARY = 50, 0.10, (5, 10, 20), 10
ARI_MIN = 0.5
NI_MARGIN = 0.05
FAIL_UB = 0.15
HOLM_ALPHA = 0.05
PRIMARY = "floored"


def run_rows(pr, meta, eol):
    pr = pr.assign(T=pr.cell.astype(str).map(eol).astype(float), site=pr.site.astype(str),
                   cell=pr.cell.astype(str))
    tbar = meta["tbar"]
    cal, test = pr[pr.part == "cal"], pr[pr.part == "test"]
    g_conf = conformal_by_lab(cal, TAU, tbar, ALPHA)
    out = []
    for cf in CFS:
        pols = {"point": 0.0, "conformal": g_conf, "tuned": tuned_by_lab(cal, TAU, cf, tbar),
                "floored": floored_by_lab(cal, TAU, cf, tbar, ALPHA)}
        for pol, g in pols.items():
            fc = fleet_cost(test.assign(z=apply_margin(test, g, tbar)), "z", TAU, cf)
            fc["site"] = fc.cell.map(test.drop_duplicates("cell").set_index("cell").site)
            fc["regret"] = fc.cost - fc.oracle
            out.append(fc.assign(policy=pol, cf=cf)[["cell", "site", "policy", "cf", "regret", "failed"]])
    err = test.assign(se=(test.yhat - test.y) ** 2)
    return pd.concat(out, ignore_index=True), err[["cell", "site", "y", "se"]]


def rmse_by(err, cells_role):
    """Mean over sites of per-site RMSE, within each role."""
    e = err.assign(role=err.cell.map(cells_role))
    return {r: float(g.groupby("site").se.mean().pow(.5).mean()) for r, g in e.groupby("role")}


def analyse(processed, runs, out):
    os.makedirs(out, exist_ok=True)
    cells = pd.read_csv(f"{processed}/cells.csv").set_index("cell")
    eol, role, source = cells.eol.to_dict(), cells.role.to_dict(), cells.source.to_dict()
    rows, info = [], []
    for f in sorted(glob.glob(f"{runs}/s*_f*_*.parquet")):
        meta = json.load(open(f.replace(".parquet", ".json")))
        c, err = run_rows(pd.read_parquet(f), meta, eol)
        key = {k: meta[k] for k in ("seed", "fold", "method")}
        rows.append(c.assign(**key))
        rm = rmse_by(err, role)
        joins = sum(sum(v) for v in meta["joined"].values()) if meta.get("joined") else np.nan
        info.append(dict(**key, rmse_confirm=rm.get("confirm"), rmse_dev=rm.get("dev"),
                         bytes_up=meta.get("bytes_up", 0), ari=meta.get("ari", np.nan), joins=joins,
                         n_groups=len(set(meta["groups"].values())) if meta.get("groups") else np.nan))
    C = pd.concat(rows, ignore_index=True)
    C["role"], C["source"], C["lab"] = C.cell.map(role), C.cell.map(source), C.site.map(lab_of)
    I = pd.DataFrame(info)
    C.to_parquet(f"{out}/cell_results.parquet", index=False)
    I.to_csv(f"{out}/run_info.csv", index=False)

    def seedvec(method, policy=PRIMARY, cf=CF_PRIMARY, col="regret", role_="confirm", source_=None):
        d = C[(C.method == method) & (C.policy == policy) & (C.cf == cf) & (C.role == role_)]
        if source_:
            d = d[d.source == source_]
        return d.groupby("seed")[{"regret": "regret", "fail": "failed"}[col]].mean().sort_index()

    def diff(a, b):
        j = pd.concat([a, b], axis=1, join="inner")
        return (j.iloc[:, 0] - j.iloc[:, 1]).to_numpy()

    res = {}
    res["P1"] = dict(test="mafl: floored - conformal regret, confirm cells, cf 10, one-sided less",
                     **paired(diff(seedvec("mafl", "floored"), seedvec("mafl", "conformal")), "less"))
    ari = I[I.method == "learned_group"].groupby("seed").ari.mean().sort_index()
    res["G1"] = dict(test=f"learned_group ARI vs lab > {ARI_MIN}, one-sided", **paired(ari, "greater", ARI_MIN))
    res["G2"] = dict(test="learned_group - fedavg regret, Tongji test cells, floored, cf 10, one-sided less",
                     **paired(diff(seedvec("learned_group", source_="tongji"), seedvec("fedavg", source_="tongji")), "less"))
    res["M1"] = dict(test="mafl - fedavg regret, confirm cells, floored, cf 10, one-sided less",
                     **paired(diff(seedvec("mafl"), seedvec("fedavg")), "less"))

    # P2 criterion: floored planner failure per confirmation source (mafl)
    p2 = {}
    for src in ("attia", "tongji"):
        r = paired(seedvec("mafl", col="fail", source_=src), "less", ALPHA)
        r["upper95_one_sided"] = r["mean"] + stats.t.ppf(0.95, r["n"] - 1) * (r["ci_hi"] - r["mean"]) / stats.t.ppf(0.975, r["n"] - 1)
        p2[src] = r
    res["P2"] = dict(criterion=f"per-source mean failure <= {ALPHA} and one-sided 95% upper bound <= {FAIL_UB}",
                     by_source=p2, supported=all(v["mean"] <= ALPHA and v["upper95_one_sided"] <= FAIL_UB for v in p2.values()))
    # M2 secondary (not in Holm family): participation non-inferiority
    r = paired(diff(seedvec("mafl"), seedvec("learned_group")), "less", NI_MARGIN)
    up = I.groupby("method").bytes_up.mean()
    res["M2"] = dict(test=f"mafl - learned_group regret < {NI_MARGIN} (non-inferiority), secondary", **r,
                     supported=bool(r["p"] < HOLM_ALPHA), bytes_up_mafl=float(up.get("mafl", np.nan)),
                     bytes_up_learned_group=float(up.get("learned_group", np.nan)))
    # Sanity (reported): ridge / 1-NN computed by battery/sanity_v3.py on the same splits
    S = C.groupby(["role", "source", "method", "policy", "cf", "seed"]).agg(
        regret=("regret", "mean"), fail=("failed", "mean")).reset_index()
    S.groupby(["role", "source", "method", "policy", "cf"])[["regret", "fail"]].mean().round(3).to_csv(f"{out}/regret_by_source.csv")
    S[S.cf == CF_PRIMARY].groupby(["role", "method", "policy"])[["regret", "fail"]].mean().unstack("policy").round(3).to_csv(f"{out}/regret_by_method_cf10.csv")
    I.groupby("method").mean(numeric_only=True).drop(columns=["seed", "fold"]).round(3).to_csv(f"{out}/secondary_by_method.csv")
    return res


FAMILY = ["P1", "G1", "G2", "M1"]


def main(processed, out, runs_by_name):
    res = {name: analyse(processed, runs, os.path.join(out, name)) for name, runs in runs_by_name.items()}
    keys = [(n, k) for n in res for k in FAMILY]
    for (n, k), p in zip(keys, holm([res[n][k]["p"] for n, k in keys])):
        res[n][k]["p_holm"] = float(p)
        res[n][k]["supported"] = bool(p < HOLM_ALPHA)
    with open(os.path.join(out, "hypotheses.json"), "w") as fh:
        json.dump(res, fh, indent=2, default=float)
    print(json.dumps({n: {k: {kk: vv for kk, vv in v.items() if kk in ("mean", "ci_lo", "ci_hi", "p", "p_holm", "supported")}
                          for k, v in r.items()} for n, r in res.items()}, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:]))
