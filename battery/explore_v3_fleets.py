"""EXPLORATORY (added after the confirmatory results, for the manuscript revision, 30 Nov 2026).

    python -I battery/explore_v3_fleets.py <analysis_cnn_dir> <out_dir>

E4  fleet-level view: mean regret per confirmation fleet (risk-floored, c_f 10), and how many of
    the 7 fleets favour each comparison.
E5  all confirmation cells: federated configurations vs local training (seeds 200-209).
E6  cost sensitivity: regret per configuration at c_f = 5, 10, 20 (risk-floored).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import pandas as pd

from battery.analyze_v3 import paired

an, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
C = pd.read_parquet(f"{an}/cell_results.parquet")
C = C[(C.role == "confirm") & (C.policy == "floored")]
d10 = C[C.cf == 10]

# E4: per fleet, mean over seeds of per-seed mean regret
F = d10.groupby(["site", "method", "seed"]).regret.mean().groupby(["site", "method"]).mean().unstack("method")
F.round(3).to_csv(f"{out}/E4_regret_by_fleet.csv")
rows = []
for a, b in [("learned_group", "fedavg"), ("mafl", "fedavg"), ("known_group", "fedavg"),
             ("mafl", "local_only"), ("learned_group", "local_only"), ("mafl", "learned_group")]:
    diff = F[a] - F[b]
    rows.append(dict(comparison=f"{a} - {b}", fleets_favouring_first=int((diff < 0).sum()), n_fleets=len(diff),
                     mean_diff=diff.mean()))
pd.DataFrame(rows).round(3).to_csv(f"{out}/E4_fleet_counts.csv", index=False)
print(F.round(2).to_string())
print(pd.DataFrame(rows).round(3).to_string(index=False))

# E5: federated vs local on all confirmation cells (paired over seeds where local ran)
sv = d10.groupby(["method", "seed"]).regret.mean()
res = []
for m in ("fedavg", "learned_group", "mafl", "known_group", "ifca"):
    j = pd.concat([sv.loc[m], sv.loc["local_only"]], axis=1, join="inner")
    r = paired((j.iloc[:, 0] - j.iloc[:, 1]).to_numpy())
    res.append(dict(method=m, diff_vs_local=r["mean"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], p_two_sided=r["p"], n=r["n"]))
res = pd.DataFrame(res).round(4)
res.to_csv(f"{out}/E5_federated_vs_local_all.csv", index=False)
print(res.to_string(index=False))

# E6: cost sensitivity
S = C.groupby(["cf", "method", "seed"]).regret.mean().groupby(["cf", "method"]).mean().unstack("cf")
S.round(3).to_csv(f"{out}/E6_cost_sensitivity.csv")
print(S.round(3).to_string())
