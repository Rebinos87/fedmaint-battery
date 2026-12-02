"""EXPLORATORY (review, 2 Dec 2026): the 'Exploratory controls' rows of the paper's
configuration table: RMSE, regret at c_f = 5/10/20 (risk-floored), failure rate (c_f 10), MB;
plus paired comparisons of chem_group (all confirmation cells and Tongji cells).

    python -I battery/explore_review_table.py <processed_dir> <runs_dir> [<runs_dir> ...] [only=m1,m2,...]
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import pandas as pd

from battery.analyze_v3 import paired, rmse_by, run_rows

args = sys.argv[1:]
only = next((a[5:].split(",") for a in args if a.startswith("only=")), None)
processed, runs = args[0], [a for a in args[1:] if not a.startswith("only=")]
cells = pd.read_csv(f"{processed}/cells.csv").set_index("cell")
eol, role, source = cells.eol.to_dict(), cells.role.to_dict(), cells.source.to_dict()
out, per_src = [], []
for d in runs:
    for f in sorted(glob.glob(f"{d}/s*_f*_*.parquet")):
        meta = json.load(open(f.replace(".parquet", ".json")))
        if only and meta["method"] not in only:
            continue
        c, err = run_rows(pd.read_parquet(f), meta, eol)
        c = c[(c.policy == "floored") & (c.cell.map(role) == "confirm")]
        row = dict(method=meta["method"], seed=meta["seed"], rmse=rmse_by(err, role).get("confirm"),
                   mb=meta.get("bytes_up", 0) / 1e6, n=len(c[c.cf == 10]), fails=c[c.cf == 10].failed.sum())
        for cf in (5, 10, 20):
            row[f"r{cf}"] = c[c.cf == cf].regret.sum()
        out.append(row)
        c10 = c[c.cf == 10]
        per_src.append(c10.assign(method=meta["method"], seed=meta["seed"], source=c10.cell.map(source)))
D = pd.DataFrame(out)
S = D.groupby(["method", "seed"]).agg(rmse=("rmse", "mean"), mb=("mb", "mean"), n=("n", "sum"),
                                      r5=("r5", "sum"), r10=("r10", "sum"), r20=("r20", "sum"), fails=("fails", "sum"))
for k in ("r5", "r10", "r20", "fails"):
    S[k] = S[k] / S.n
print(S.groupby("method")[["rmse", "r5", "r10", "r20", "fails", "mb"]].mean().round(3).to_string())

P = pd.concat(per_src, ignore_index=True)
if "chem_group" in set(P.method):
    rows = []
    for src in (None, "tongji"):
        d = P if src is None else P[P.source == src]
        sv = d.groupby(["method", "seed"]).regret.mean()
        for b in ("learned_group", "known_group", "fedavg"):
            if b not in sv.index.get_level_values(0):
                continue
            j = pd.concat([sv.loc["chem_group"], sv.loc[b]], axis=1, join="inner")
            r = paired((j.iloc[:, 0] - j.iloc[:, 1]).to_numpy())
            rows.append(dict(a="chem_group", b=b, source=src or "all", a_mean=j.iloc[:, 0].mean(),
                             b_mean=j.iloc[:, 1].mean(), diff=r["mean"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"],
                             p_two_sided=r["p"], n=r["n"]))
    R = pd.DataFrame(rows).round(4)
    print(R.to_string(index=False))
    if len(sys.argv) and os.path.isdir("results_battery/study_v3/exploratory_review"):
        R.to_csv("results_battery/study_v3/exploratory_review/R8_chemistry_grouping.csv", index=False)
