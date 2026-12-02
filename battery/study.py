"""Main study runner (pre-registered). Study seeds 0-9 x cell-level folds 0-4.

    python -I battery/study.py <processed_dir> <runs_dir> [--seeds 0 1 ...] [--folds 0 1 2 3 4]
                               [--methods ...] [--shard i n] [--threads 4]

Per (seed, fold): make_fold -> inner_split (fit / val / cal / test cells per site); scalers
on fit cells per site; windows built after the split. Every method trains on fit windows;
the operator agent also reads its site's val cells; nothing reads cal or test during
training. Predictions on cal and test windows (every cycle) are saved, one file per run;
the planner and all statistics are computed afterwards by battery/analyze.py.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import numpy as np
import pandas as pd
import torch

from battery.federated import SHARED_ONLY, all_methods
from battery.model import CONFIG, predict
from battery.features import DQ_FEATURES
from battery.splits import inner_split, make_fold, site_seed
from battery.windows import Scaler, make_windows

SETTINGS = dict(E=20, P=4, local_epochs=2, L=30, train_stride=2, k_folds=5, val_frac=0.25,
                model="cnn", features="v2", lr_scale=1.0, fit_frac=1.0)
# fit_frac < 1 (data-scarcity experiment, added 2 Dec 2026): each site keeps a random
# fraction of its fit cells (at least one); val, cal and test cells are unchanged.
# v3 predictors: model "cnn" (features "v2": the 7 per-cycle features) or "linear" (features
# "v3": + the 3 discharge-curve features); lr_scale multiplies both learning rates.
STUDY_METHODS = ["local_only", "centralised", "fedavg", "ifca", "known_group", "random_group",
                 "learned_group", "participation_only", "mafl", "mafl_random_join"]


def thin_fit(sp, frac, seed):
    """Keep a random fraction of every site's fit cells (at least one)."""
    if frac >= 1.0:
        return sp
    out = {}
    for site, d in sp.items():
        fit = np.array(d["fit"])
        rng = np.random.default_rng(site_seed(seed + 104729, site))
        keep = max(1, int(round(frac * len(fit))))
        out[site] = dict(d, fit=sorted(fit[rng.permutation(len(fit))[:keep]]))
    return out


def build(cyc, sp, L, train_stride):
    data = {}
    for site, d in sp.items():
        sc = Scaler.fit(cyc, d["fit"])
        data[site] = dict(train=make_windows(cyc, d["fit"], L, train_stride, sc),
                          val=make_windows(cyc, d["val"], L, 1, sc),
                          cal=make_windows(cyc, d["cal"], L, 1, sc),
                          test=make_windows(cyc, d["test"], L, 1, sc))
    return data


def jobs(seeds, folds, methods):
    return [(s, f, m) for s in seeds for f in folds for m in methods]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("processed"); ap.add_argument("runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(5)))
    ap.add_argument("--methods", nargs="+", default=STUDY_METHODS)
    ap.add_argument("--shard", type=int, nargs=2, default=[0, 1])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--settings", default=None, help="JSON overriding SETTINGS (tests; fit_frac)")
    a = ap.parse_args()
    st = dict(SETTINGS, **(json.loads(a.settings) if a.settings else {}))
    assert all(0 <= s < 100 or 200 <= s < 300 for s in a.seeds), "study seeds: v2 0-99, v3 200-299; pilot seeds 100-199"
    torch.set_num_threads(a.threads)
    os.makedirs(a.runs, exist_ok=True)
    cyc = pd.read_parquet(f"{a.processed}/cycles.parquet")
    cells = pd.read_csv(f"{a.processed}/cells.csv")
    if st["features"] == "v2":
        cyc = cyc.drop(columns=[c for c in DQ_FEATURES if c in cyc])
    CONFIG.update(model=st["model"], L=st["L"], lr_scale=st["lr_scale"])

    i, n = a.shard
    mine = [j for k, j in enumerate(jobs(a.seeds, a.folds, a.methods)) if k % n == i]
    cache = {}
    for seed, fold, name in mine:
        tag = f"s{seed}_f{fold}_{name}"
        if os.path.exists(f"{a.runs}/{tag}.parquet"):
            continue
        if (seed, fold) not in cache:
            cache.clear()
            sp = inner_split(make_fold(cells, fold, k=st["k_folds"], seed=seed), seed, st["val_frac"])
            sp = thin_fit(sp, st["fit_frac"], seed)
            cache[(seed, fold)] = (sp, build(cyc, sp, st["L"], st["train_stride"]))
        sp, data = cache[(seed, fold)]
        t0 = time.time()
        kw = {} if name in SHARED_ONLY else dict(local_epochs=st["local_epochs"])
        models, info = all_methods()[name](data, st["E"], st["P"], seed, **kw)
        rows = []
        for site, m in models.items():
            for part in ("cal", "test"):
                X, y, meta = data[site][part]
                rows.append(pd.DataFrame({"site": site, "part": part, "cell": meta.cell.to_numpy(),
                                          "cycle": meta.cycle.to_numpy(np.int32), "y": y.astype(np.float32),
                                          "yhat": predict(m, X).astype(np.float32)}))
        pr = pd.concat(rows, ignore_index=True)
        for c in ("site", "part", "cell"):
            pr[c] = pr[c].astype("category")
        meta = dict(seed=seed, fold=fold, method=name, seconds=round(time.time() - t0, 1),
                    model=st["model"], features=st["features"], lr_scale=st["lr_scale"], fit_frac=st["fit_frac"],
                    tbar={s: float(cells.set_index("cell").eol[d["fit"]].mean()) for s, d in sp.items()},
                    **{k: v for k, v in info.items() if k in ("rounds", "bytes_up", "bytes_down", "ari", "silhouette")},
                    groups=info.get("groups"), joined=info.get("joined"),
                    split={s: {k: list(map(str, v)) for k, v in d.items()} for s, d in sp.items()})
        with open(f"{a.runs}/{tag}.json", "w") as fh:
            json.dump(meta, fh, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        pr.to_parquet(f"{a.runs}/{tag}.parquet", index=False)   # written last: marks completion
        print(f"{tag}: {meta['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
