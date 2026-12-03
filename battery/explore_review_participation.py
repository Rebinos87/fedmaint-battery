"""EXPLORATORY (review, 2 Dec 2026): upload / cost trade-off of participation.

    python -I battery/explore_review_participation.py <processed_dir> <runs_v3> <runs_v3_review> <out_dir>

Orchestrator grouping with participation after warm-up: always (learned_group, p = 1),
random with p = 3/4, 1/2, 1/4 (mafl_join75, mafl_random_join, mafl_join25), and the operator
agent's rule (mafl). Per configuration: uploads per run (MB) and mean regret per confirmation
cell (risk-floored, c_f 10) with a 95 % CI over seeds; paired differences against p = 1.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import pandas as pd

from battery.analyze_v3 import paired, run_rows

ARMS = {"learned_group": 1.0, "mafl_join75": 0.75, "mafl_random_join": 0.5, "mafl_join25": 0.25, "mafl": None}
processed, runs_v3, runs_rev, out = sys.argv[1:5]
cells = pd.read_csv(f"{processed}/cells.csv").set_index("cell")
eol, role = cells.eol.to_dict(), cells.role.to_dict()
rows = []
for d in (runs_v3, runs_rev):
    for f in sorted(glob.glob(f"{d}/s*_f*_*.parquet")):
        meta = json.load(open(f.replace(".parquet", ".json")))
        if meta["method"] not in ARMS:
            continue
        c, _ = run_rows(pd.read_parquet(f), meta, eol)
        c = c[(c.policy == "floored") & (c.cf == 10) & (c.cell.map(role) == "confirm")]
        rows.append(dict(method=meta["method"], seed=meta["seed"], mb=meta["bytes_up"] / 1e6,
                         regret_sum=c.regret.sum(), n=len(c)))
D = pd.DataFrame(rows)
S = D.groupby(["method", "seed"]).agg(mb=("mb", "mean"), regret_sum=("regret_sum", "sum"), n=("n", "sum"))
S["regret"] = S.regret_sum / S.n
res = []
ref = S.loc["learned_group"].regret
for m, p in ARMS.items():
    s = S.loc[m]
    r = paired(s.regret.to_numpy() - s.regret.mean())          # CI of the mean regret
    j = pd.concat([s.regret, ref], axis=1, join="inner")
    dlt = paired((j.iloc[:, 0] - j.iloc[:, 1]).to_numpy()) if m != "learned_group" else None
    res.append(dict(method=m, join_p=p, mb=s.mb.mean(), regret=s.regret.mean(),
                    ci_half=(r["ci_hi"] - r["ci_lo"]) / 2, seeds=len(s),
                    diff_vs_always=dlt["mean"] if dlt else 0.0, d_lo=dlt["ci_lo"] if dlt else 0.0,
                    d_hi=dlt["ci_hi"] if dlt else 0.0, p_two_sided=dlt["p"] if dlt else 1.0))
R = pd.DataFrame(res).round(4)
os.makedirs(out, exist_ok=True)
R.to_csv(f"{out}/R9_participation_tradeoff.csv", index=False)
print(R.to_string(index=False))
