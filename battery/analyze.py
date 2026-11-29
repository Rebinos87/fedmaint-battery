"""Frozen analysis for the pre-registered study (do not change after the pre-registration commit;
any later change is logged in PREREGISTRATION.md section 'Deviations').

    python -I battery/analyze.py <processed_dir> <runs_dir> <out_dir>

Planner: lead time TAU; margins calibrated per lab on each run's CALIBRATION cells and
applied to its TEST cells. Unit of inference: the study seed (each seed's 5 folds test every
cell exactly once). Paired t-tests over seeds; Holm correction over the four primary tests.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import numpy as np
import pandas as pd
from scipy import stats

from battery.planner import apply_margin, conformal_by_lab, fleet_cost, lab_of, tuned_by_lab

TAU, ALPHA, CFS, CF_PRIMARY = 50, 0.10, (5, 10, 20), 10
ARI_MIN = 0.5           # H2a: learned groups recover the lab grouping
NI_MARGIN = 0.05        # H4: non-inferiority margin, regret per cell (cost units of c_p)
FAIL_UB = 0.15          # H3a: one-sided 95 % upper bound on per-lab failure rate
HOLM_ALPHA = 0.05


def run_rows(pr, meta, eol):
    pr = pr.assign(T=pr.cell.astype(str).map(eol).astype(float), site=pr.site.astype(str),
                   cell=pr.cell.astype(str))
    tbar = meta["tbar"]
    cal, test = pr[pr.part == "cal"], pr[pr.part == "test"]
    out = []
    g_conf = conformal_by_lab(cal, TAU, tbar, ALPHA)
    for cf in CFS:
        g_tuned = tuned_by_lab(cal, TAU, cf, tbar)
        for pol, g in (("point", 0.0), ("tuned", g_tuned), ("conformal", g_conf)):
            fc = fleet_cost(test.assign(z=apply_margin(test, g, tbar)), "z", TAU, cf)
            fc["site"] = fc.cell.map(test.drop_duplicates("cell").set_index("cell").site)
            fc["lab"] = fc.site.map(lab_of)
            fc["regret"] = fc.cost - fc.oracle
            fc = fc.assign(policy=pol, cf=cf)
            out.append(fc[["cell", "site", "lab", "policy", "cf", "regret", "failed"]])
    cells = pd.concat(out, ignore_index=True)
    err = test.assign(se=(test.yhat - test.y) ** 2)
    rm = dict(rmse=float(err.groupby("site").se.mean().pow(.5).mean()),
              rmse_rul300=float(err[err.y <= 300].groupby("site").se.mean().pow(.5).mean()))
    return cells, rm


def paired(d, alt="two-sided", null=0.0):
    d = np.asarray(d, float)
    n = len(d)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    t = (m - null) / se if se > 0 else np.inf * np.sign(m - null)
    if alt == "less":
        p = stats.t.cdf(t, n - 1)
    elif alt == "greater":
        p = stats.t.sf(t, n - 1)
    else:
        p = 2 * stats.t.sf(abs(t), n - 1)
    h = stats.t.ppf(0.975, n - 1) * se
    return dict(mean=m, ci_lo=m - h, ci_hi=m + h, t=t, p=float(p), n=n)


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def main(processed, runs, out):
    os.makedirs(out, exist_ok=True)
    eol = pd.read_csv(f"{processed}/cells.csv").set_index("cell").eol.to_dict()
    cell_rows, run_info = [], []
    for f in sorted(glob.glob(f"{runs}/s*_f*_*.parquet")):
        meta = json.load(open(f.replace(".parquet", ".json")))
        cells, rm = run_rows(pd.read_parquet(f), meta, eol)
        key = {k: meta[k] for k in ("seed", "fold", "method")}
        cell_rows.append(cells.assign(**key))
        joins = sum(sum(v) for v in meta["joined"].values()) if meta.get("joined") else np.nan
        run_info.append(dict(**key, **rm, bytes_up=meta.get("bytes_up", 0), ari=meta.get("ari", np.nan),
                             silhouette=meta.get("silhouette", np.nan), joins=joins,
                             n_groups=len(set(meta["groups"].values())) if meta.get("groups") else np.nan))
    C = pd.concat(cell_rows, ignore_index=True)
    I = pd.DataFrame(run_info)
    C.to_parquet(f"{out}/cell_results.parquet", index=False)
    I.to_csv(f"{out}/run_info.csv", index=False)

    # seed-level outcomes (mean over every cell once)
    S = C.groupby(["method", "policy", "cf", "seed"]).agg(regret=("regret", "mean"), fail=("failed", "mean")).reset_index()
    SL = C.groupby(["method", "policy", "cf", "lab", "seed"]).agg(regret=("regret", "mean"), fail=("failed", "mean")).reset_index()
    SI = I.groupby(["method", "seed"])[["rmse", "rmse_rul300", "bytes_up", "ari", "joins", "n_groups"]].mean().reset_index()

    def seedvec(method, policy="conformal", cf=CF_PRIMARY, col="regret", lab=None):
        src = S if lab is None else SL[SL.lab == lab]
        x = src[(src.method == method) & (src.policy == policy) & (src.cf == cf)].set_index("seed")[col]
        return x.sort_index()

    res = {}
    a, b = seedvec("mafl"), seedvec("fedavg")
    res["H1"] = dict(test="mafl - fedavg regret (conformal, cf 10), one-sided less", **paired((a - b).dropna(), "less"))
    ari = SI[SI.method == "learned_group"].set_index("seed").ari.sort_index()
    res["H2a"] = dict(test=f"learned_group ARI vs lab > {ARI_MIN}, one-sided", **paired(ari, "greater", ARI_MIN))
    a, b = seedvec("mafl", "conformal"), seedvec("mafl", "tuned")
    res["H3b"] = dict(test="mafl conformal - tuned regret (cf 10), two-sided", **paired((a - b).dropna()))
    a, b = seedvec("mafl"), seedvec("learned_group")
    res["H4"] = dict(test=f"mafl - learned_group regret < {NI_MARGIN} (non-inferiority)",
                     **paired((a - b).dropna(), "less", NI_MARGIN))
    keys = ["H1", "H2a", "H3b", "H4"]
    for k, p in zip(keys, holm([res[k]["p"] for k in keys])):
        res[k]["p_holm"] = float(p)
        res[k]["supported"] = bool(p < HOLM_ALPHA)

    # H2b: in each lab, learned grouping helps/hurts where the known grouping does
    h2b = {}
    for lab in ("mit", "hust"):
        dk = paired((seedvec("known_group", lab=lab) - seedvec("fedavg", lab=lab)).dropna())
        dl = paired((seedvec("learned_group", lab=lab) - seedvec("fedavg", lab=lab)).dropna())
        sign = lambda r: -1 if r["ci_hi"] < 0 else (1 if r["ci_lo"] > 0 else 0)
        h2b[lab] = dict(known_minus_fedavg=dk, learned_minus_fedavg=dl, agree=sign(dk) == sign(dl))
    res["H2b"] = dict(criterion="same sign class of 95% CIs in each lab", by_lab=h2b,
                      supported=all(v["agree"] for v in h2b.values()))
    # H3a: per-lab failure rate of the conformal planner, full system
    h3a = {}
    for lab in ("mit", "hust"):
        r = paired(seedvec("mafl", col="fail", lab=lab), "less", ALPHA)
        r["upper95_one_sided"] = r["mean"] + stats.t.ppf(0.95, r["n"] - 1) * (r["ci_hi"] - r["mean"]) / stats.t.ppf(0.975, r["n"] - 1)
        h3a[lab] = r
    res["H3a"] = dict(criterion=f"per-lab mean failure <= {ALPHA} and one-sided 95% upper bound <= {FAIL_UB}",
                      by_lab=h3a, supported=all(v["mean"] <= ALPHA and v["upper95_one_sided"] <= FAIL_UB for v in h3a.values()))
    up = SI.groupby("method").bytes_up.mean()
    res["H4"]["bytes_up_mafl"] = float(up.get("mafl", np.nan))
    res["H4"]["bytes_up_learned_group"] = float(up.get("learned_group", np.nan))
    with open(f"{out}/hypotheses.json", "w") as fh:
        json.dump(res, fh, indent=2, default=float)

    # secondary tables
    tab = S.groupby(["method", "policy", "cf"])[["regret", "fail"]].mean().unstack(["cf", "policy"])
    tab.round(3).to_csv(f"{out}/regret_by_method.csv")
    lab_tab = SL[(SL.cf == CF_PRIMARY)].groupby(["method", "policy", "lab"])[["regret", "fail"]].mean().unstack("lab")
    lab_tab.round(3).to_csv(f"{out}/regret_by_lab.csv")
    SI.groupby("method").mean(numeric_only=True).drop(columns="seed").round(3).to_csv(f"{out}/secondary_by_method.csv")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("mean", "ci_lo", "ci_hi", "p", "p_holm", "supported")}
                      for k, v in res.items()}, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:4])
