"""EXPLORATORY analyses added in response to an external review (2 Dec 2026), after the
confirmatory results were seen. Not pre-registered; no p-value here is in the Holm family.
Frozen outputs are read, never changed. Floored margin, c_f = 10, tau = 50, confirmation cells.

    python -I battery/explore_review.py classic <processed_v3full> <runs_out> <seed> [...]
        ridge and 1-NN, trained per fleet (local) on the same fit cells and scalers as the CNN
        arms; writes run files (cal + test predictions) that the planner can read
    python -I battery/explore_review.py analyse <processed_v3full> <frozen_cnn_dir> <out_dir> \
        <runs_v3> <runs_v3_review> <runs_v3_classic> frac50=<dir> frac25=<dir>

R1  classic predictors through the planner (regret, failure) vs the CNN arms
R2  failure rate per confirmation fleet (does the per-organisation guarantee hold per fleet?)
R3  constrained margin argmin_{g >= g_c} C(g) vs the floored max(g_c, g_t)
R4  control arms: random grouping, random participation, FedProx
R5  data scarcity: federated minus local at 100 %, 50 %, 25 % of fit cells
R6  per-fleet effects: learned_group - fedavg and mafl - local_only
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")

import numpy as np
import pandas as pd

from battery.analyze_v3 import ALPHA, TAU, paired, run_rows
from battery.planner import (_costs_over_grid, apply_margin, conformal_by_lab, fleet_cost,
                             floored_by_lab, lab_of)

CF = 10
GRID = np.arange(0, 0.6001, 0.0025)


# ---------------------------------------------------------------- classic predictors (runs)
def classic(processed, runs_out, seeds):
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from battery.features import DQ_FEATURES
    from battery.splits import inner_split, make_fold
    from battery.study import SETTINGS as st, build
    os.makedirs(runs_out, exist_ok=True)
    cyc = pd.read_parquet(f"{processed}/cycles.parquet").drop(columns=DQ_FEATURES, errors="ignore")
    cells = pd.read_csv(f"{processed}/cells.csv")
    for seed in seeds:
        for fold in range(st["k_folds"]):
            if all(os.path.exists(f"{runs_out}/s{seed}_f{fold}_{m}.parquet") for m in ("ridge_local", "knn1_local")):
                continue
            sp = inner_split(make_fold(cells, fold, k=st["k_folds"], seed=seed), seed, st["val_frac"])
            data = build(cyc, sp, st["L"], st["train_stride"])
            rows = {"ridge_local": [], "knn1_local": []}
            for site, d in data.items():
                Xtr, ytr, _ = d["train"]
                ftr = Xtr.reshape(len(Xtr), -1)
                models = {"ridge_local": Ridge(1.0).fit(ftr, ytr), "knn1_local": KNeighborsRegressor(1).fit(ftr, ytr)}
                for part in ("cal", "test"):
                    X, y, meta = d[part]
                    f = X.reshape(len(X), -1)
                    for name, m in models.items():
                        rows[name].append(pd.DataFrame({
                            "site": site, "part": part, "cell": meta.cell.to_numpy(),
                            "cycle": meta.cycle.to_numpy(np.int32), "y": y.astype(np.float32),
                            "yhat": np.clip(m.predict(f), 0, None).astype(np.float32)}))
            tbar = {s: float(cells.set_index("cell").eol[d["fit"]].mean()) for s, d in sp.items()}
            for name, r in rows.items():
                tag = f"s{seed}_f{fold}_{name}"
                json.dump(dict(seed=seed, fold=fold, method=name, tbar=tbar, bytes_up=0),
                          open(f"{runs_out}/{tag}.json", "w"))
                pd.concat(r, ignore_index=True).to_parquet(f"{runs_out}/{tag}.parquet", index=False)
            print(f"seed {seed} fold {fold} done", flush=True)


# ---------------------------------------------------------------- analysis helpers
def load(runs, eol, methods=None, cf=CF):
    """Cell rows (floored + conformal, one c_f) and run info for every run file in a directory."""
    rows, info = [], []
    for f in sorted(glob.glob(f"{runs}/s*_f*_*.parquet")):
        meta = json.load(open(f.replace(".parquet", ".json")))
        if methods and meta["method"] not in methods:
            continue
        c, _ = run_rows(pd.read_parquet(f), meta, eol)
        key = {k: meta[k] for k in ("seed", "fold", "method")}
        rows.append(c[(c.cf == cf) & c.policy.isin(["floored", "conformal"])].assign(**key))
        joins = sum(sum(v) for v in meta["joined"].values()) if meta.get("joined") else np.nan
        info.append(dict(**key, bytes_up=meta.get("bytes_up", 0), ari=meta.get("ari", np.nan), joins=joins))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(info)


def seedvec(C, method, source=None, col="regret", policy="floored"):
    d = C[(C.method == method) & (C.policy == policy) & (C.role == "confirm")]
    if source:
        d = d[d.source == source]
    return d.groupby("seed")[col].mean()


def cmp(C, a, b, source=None, col="regret"):
    j = pd.concat([seedvec(C, a, source, col), seedvec(C, b, source, col)], axis=1, join="inner").dropna()
    r = paired((j.iloc[:, 0] - j.iloc[:, 1]).to_numpy())
    return dict(a=a, b=b, source=source or "all", a_mean=j.iloc[:, 0].mean(), b_mean=j.iloc[:, 1].mean(),
                diff=r["mean"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], p_two_sided=r["p"], n=r["n"])


def summary(C):
    d = C[(C.policy == "floored") & (C.role == "confirm")]
    s = d.groupby(["method", "seed"]).agg(regret=("regret", "mean"), fail=("failed", "mean")).reset_index()
    return s.groupby("method")[["regret", "fail"]].mean()


def r2_fleet_failure(C, out):
    d = C[(C.policy == "floored") & (C.role == "confirm")]
    t = d.groupby(["site", "method"]).failed.mean().unstack()
    t.insert(0, "cells", d.groupby("site").cell.nunique())
    t.round(3).to_csv(f"{out}/R2_failure_by_fleet.csv")
    return t


def r3_constrained(runs, eol, role, out, methods=("fedavg", "ifca", "known_group", "learned_group", "mafl")):
    rows, gd = [], []
    for f in sorted(glob.glob(f"{runs}/s*_f*_*.parquet")):
        meta = json.load(open(f.replace(".parquet", ".json")))
        if meta["method"] not in methods:
            continue
        pr = pd.read_parquet(f)
        pr = pr.assign(T=pr.cell.astype(str).map(eol).astype(float), site=pr.site.astype(str), cell=pr.cell.astype(str))
        cal, test, tbar = pr[pr.part == "cal"], pr[pr.part == "test"], meta["tbar"]
        gc = conformal_by_lab(cal, TAU, tbar, ALPHA)
        gf = floored_by_lab(cal, TAU, CF, tbar, ALPHA)
        labs = cal.site.map(lab_of)
        gstar = {}
        for l in labs.unique():
            gcl = gc[next(s for s in tbar if lab_of(s) == l)]
            cand = np.unique(np.append(GRID[GRID >= gcl], gcl)) if np.isfinite(gcl) else np.array([gcl])
            gstar[l] = float(cand[np.argmin(_costs_over_grid(cal[labs == l], TAU, CF, tbar, cand))])
            s0 = next(s for s in tbar if lab_of(s) == l)
            gd.append(dict(method=meta["method"], seed=meta["seed"], lab=l, g_floored=gf[s0], g_constrained=gstar[l]))
        gs = {s: gstar[lab_of(s)] for s in tbar}
        for pol, g in (("floored", gf), ("constrained", gs)):
            fc = fleet_cost(test.assign(z=apply_margin(test, g, tbar)), "z", TAU, CF)
            rows.append(fc.assign(regret=fc.cost - fc.oracle, policy=pol, seed=meta["seed"], method=meta["method"]))
    G = pd.DataFrame(gd)
    G["abs_diff"] = (G.g_constrained - G.g_floored).abs()
    D = pd.concat(rows, ignore_index=True)
    D = D[D.cell.map(role) == "confirm"]
    S = D.groupby(["method", "policy", "seed"]).agg(regret=("regret", "mean"), fail=("failed", "mean")).reset_index()
    res = S.groupby(["method", "policy"])[["regret", "fail"]].mean().unstack("policy")
    res[("max_abs_g_diff", "")] = G.groupby("method").abs_diff.max()
    res.round(4).to_csv(f"{out}/R3_constrained_vs_floored.csv")
    return res


def analyse(processed, frozen, out, runs_v3, runs_review, runs_classic, fracs):
    os.makedirs(out, exist_ok=True)
    cells = pd.read_csv(f"{processed}/cells.csv").set_index("cell")
    eol, role, source = cells.eol.to_dict(), cells.role.to_dict(), cells.source.to_dict()

    def tag(C):
        C["role"], C["source"] = C.cell.map(role), C.cell.map(source)
        return C

    F = pd.read_parquet(f"{frozen}/cell_results.parquet")
    F = F[(F.cf == CF) & F.policy.isin(["floored", "conformal"])]
    Rv, Iv = load(runs_review, eol)
    Rc, _ = load(runs_classic, eol)
    C = pd.concat([F, tag(Rv), tag(Rc)], ignore_index=True)
    I = pd.concat([pd.read_csv(f"{frozen}/run_info.csv"), Iv], ignore_index=True)

    summary(C).round(3).join(I.groupby("method").bytes_up.mean()).to_csv(f"{out}/R0_regret_by_method.csv")
    print(summary(C).round(3).to_string())

    r1 = [cmp(C, m, b) for m in ("ridge_local", "knn1_local") for b in ("local_only", "learned_group", "fedavg")]
    pd.DataFrame(r1).round(4).to_csv(f"{out}/R1_classic_vs_cnn.csv", index=False)
    print(r2_fleet_failure(C, out).to_string())
    r4 = [cmp(C, "random_group", "learned_group"), cmp(C, "random_group", "fedavg"),
          cmp(C, "random_group", "learned_group", "tongji"), cmp(C, "random_group", "fedavg", "tongji"),
          cmp(C, "mafl", "mafl_random_join"), cmp(C, "mafl_random_join", "learned_group"),
          cmp(C, "fedprox", "fedavg"), cmp(C, "learned_group", "fedprox"), cmp(C, "mafl", "fedprox"),
          cmp(C, "learned_group", "fedprox", "tongji")]
    pd.DataFrame(r4).round(4).to_csv(f"{out}/R4_controls.csv", index=False)
    print(pd.DataFrame(r4).round(3).to_string(index=False))

    r5 = []
    levels = [("100", C)] + [(k, tag(load(v, eol)[0])) for k, v in fracs.items()]
    for lvl, D in levels:
        for m in ("fedavg", "known_group", "learned_group", "mafl"):
            for src in (None, "attia", "tongji"):
                r5.append(dict(fit_pct=lvl, **cmp(D, m, "local_only", src)))
    r5 = pd.DataFrame(r5)
    r5.round(4).to_csv(f"{out}/R5_scarcity_federated_minus_local.csv", index=False)
    print(r5[r5.source == "all"].round(3).to_string(index=False))

    r6 = []
    d = C[(C.policy == "floored") & (C.role == "confirm")]
    sv = d.groupby(["site", "method", "seed"]).regret.mean()
    for site in sorted(d.site.unique()):
        for a, b in (("learned_group", "fedavg"), ("mafl", "local_only"), ("mafl", "fedavg")):
            j = pd.concat([sv.loc[(site, a)], sv.loc[(site, b)]], axis=1, join="inner")
            r = paired((j.iloc[:, 0] - j.iloc[:, 1]).to_numpy())
            r6.append(dict(site=site, a=a, b=b, diff=r["mean"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], n=r["n"]))
    pd.DataFrame(r6).round(4).to_csv(f"{out}/R6_effects_by_fleet.csv", index=False)
    print(r3_constrained(runs_v3, eol, role, out).to_string())


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "classic":
        classic(sys.argv[2], sys.argv[3], [int(s) for s in sys.argv[4:]])
    else:
        a = sys.argv[2:]
        fracs = dict(x.split("=", 1) for x in a[6:])
        analyse(*a[:6], fracs)
