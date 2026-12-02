"""EXPLORATORY (review, 2 Dec 2026): what do the orchestrator's learned groups follow?

    python -I battery/explore_review_groups.py <processed_dir> <runs_dir> <out_dir>

For every learned_group and mafl run, the adjusted Rand index (ARI) between the learned groups
and each candidate grouping by metadata, over all sites and within subsets:
    all sites   laboratory, data source, chemistry
    LFP sites   laboratory (MIT vs HUST), charging stress (low / mid / high)
    Tongji      chemistry (NCA / NCM / NCM+NCA), temperature (25 C vs 35/45 C)
Reported as the mean and a 95 % CI over seeds (runs averaged within a seed first).
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from battery.analyze_v3 import paired
from battery.federated import chem_of
from battery.planner import lab_of

processed, runs, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
source = pd.read_csv(f"{processed}/cells.csv").groupby("site").source.first().to_dict()


def stress(s):
    return s.rsplit("_", 1)[1]                    # low / mid / high (LFP sites)


def temp(s):
    return "25" if s.endswith("_25") else "warm"  # tongji_ncmnca: cycled warm


META = {"laboratory": lab_of, "source": source.get, "chemistry": chem_of, "stress": stress, "temperature": temp}
SUBSETS = [("all", lambda s: True, ["laboratory", "source", "chemistry"]),
           ("LFP", lambda s: chem_of(s) == "lfp", ["laboratory", "stress"]),
           ("Tongji", lambda s: s.startswith("tongji"), ["chemistry", "temperature"])]

rows = []
for f in sorted(glob.glob(f"{runs}/s*_f*_*.json")):
    m = json.load(open(f))
    if m["method"] not in ("learned_group", "mafl") or not m.get("groups"):
        continue
    g = m["groups"]
    for name, keep, metas in SUBSETS:
        sites = sorted(s for s in g if keep(s))
        for meta in metas:
            rows.append(dict(method=m["method"], seed=m["seed"], fold=m["fold"], subset=name, meta=meta,
                             n_groups=len({g[s] for s in sites}),
                             ari=adjusted_rand_score([META[meta](s) for s in sites], [g[s] for s in sites])))
D = pd.DataFrame(rows)
res = []
for (method, subset, meta), d in D.groupby(["method", "subset", "meta"], sort=False):
    v = d.groupby("seed").ari.mean().to_numpy()
    r = paired(v)
    res.append(dict(method=method, subset=subset, meta=meta, ari=r["mean"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"],
                    groups_in_subset=d.n_groups.mean(), seeds=len(v)))
R = pd.DataFrame(res).round(3)
R.to_csv(f"{out}/R7_group_agreement.csv", index=False)
print(R.to_string(index=False))

# how often each pair of Tongji fleets was put in the same group (learned_group)
L = [json.load(open(f)) for f in sorted(glob.glob(f"{runs}/s*_f*_learned_group.json"))]
T = sorted(s for s in L[0]["groups"] if s.startswith("tongji"))
co = pd.DataFrame(0.0, index=T, columns=T)
for m in L:
    for a in T:
        for b in T:
            co.loc[a, b] += m["groups"][a] == m["groups"][b]
co = (co / len(L)).round(2)
co.to_csv(f"{out}/R7_tongji_cogrouping.csv")
print(co.to_string())
lfp_with_tongji = np.mean([np.mean([m["groups"][t] == m["groups"][s] for t in T for s in m["groups"]
                                    if chem_of(s) == "lfp"]) for m in L])
print("share of LFP-Tongji site pairs grouped together:", round(float(lfp_with_tongji), 3))
