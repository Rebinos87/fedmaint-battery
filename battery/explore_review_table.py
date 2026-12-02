"""EXPLORATORY (review, 2 Dec 2026): the 'Exploratory controls' rows of the paper's
configuration table: RMSE, regret at c_f = 5/10/20 (risk-floored), failure rate (c_f 10), MB.

    python -I battery/explore_review_table.py <processed_dir> <runs_dir> [<runs_dir> ...]
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import pandas as pd

from battery.analyze_v3 import rmse_by, run_rows

processed, runs = sys.argv[1], sys.argv[2:]
cells = pd.read_csv(f"{processed}/cells.csv").set_index("cell")
eol, role = cells.eol.to_dict(), cells.role.to_dict()
out = []
for d in runs:
    for f in sorted(glob.glob(f"{d}/s*_f*_*.parquet")):
        meta = json.load(open(f.replace(".parquet", ".json")))
        c, err = run_rows(pd.read_parquet(f), meta, eol)
        c = c[(c.policy == "floored") & (c.cell.map(role) == "confirm")]
        row = dict(method=meta["method"], seed=meta["seed"], rmse=rmse_by(err, role).get("confirm"),
                   mb=meta.get("bytes_up", 0) / 1e6, n=len(c[c.cf == 10]), fails=c[c.cf == 10].failed.sum())
        for cf in (5, 10, 20):
            row[f"r{cf}"] = c[c.cf == cf].regret.sum()
        out.append(row)
D = pd.DataFrame(out)
S = D.groupby(["method", "seed"]).agg(rmse=("rmse", "mean"), mb=("mb", "mean"), n=("n", "sum"),
                                      r5=("r5", "sum"), r10=("r10", "sum"), r20=("r20", "sum"), fails=("fails", "sum"))
for k in ("r5", "r10", "r20", "fails"):
    S[k] = S[k] / S.n
print(S.groupby("method")[["rmse", "r5", "r10", "r20", "fails", "mb"]].mean().round(3).to_string())
