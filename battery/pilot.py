"""Pilot (pre-registration stage). Uses PILOT seeds only and never loads a test cell.

    python -I battery/pilot.py <processed_dir> <out_dir> --seeds 100 101 --E 20 40 80

Per pilot seed, fold 0 of the cell-level split; within every site
    fit   = training cells minus an inner validation share      (model training)
    val   = inner validation cells   (budget choice, conformal calibration, margin tuning)
    plan  = the fold's calibration cells   (planner cost in the pilot)
The fold's test cells are excluded and asserted absent. Pilot seeds (100+) are disjoint
from the study seeds (0-9).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import numpy as np
import pandas as pd
import torch

from battery.federated import SHARED_ONLY, all_methods
from battery.splits import inner_split, make_fold
from battery.windows import Scaler, make_windows


def pilot_split(cells, seed, val_frac=0.25):
    inner = inner_split(make_fold(cells, 0, seed=seed), seed, val_frac)
    return {site: dict(fit=d["fit"], val=d["val"], plan=sorted(d["cal"]), _test=sorted(d["test"]))
            for site, d in inner.items()}


def build(cyc, sp, L, train_stride, pooled):
    fit_all = [c for d in sp.values() for c in d["fit"]]
    pooled_sc = Scaler.fit(cyc, fit_all) if pooled else None
    data = {}
    for site, d in sp.items():
        sc = pooled_sc or Scaler.fit(cyc, d["fit"])
        data[site] = dict(train=make_windows(cyc, d["fit"], L, train_stride, sc),
                          val=make_windows(cyc, d["val"], L, 1, sc),
                          plan=make_windows(cyc, d["plan"], L, 1, sc))
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("processed"); ap.add_argument("out")
    ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101])
    ap.add_argument("--E", type=int, nargs="+", default=[20, 40, 80])
    ap.add_argument("--P", type=int, default=4)
    ap.add_argument("--local-epochs", type=int, nargs="+", default=[2])
    ap.add_argument("--methods", nargs="+", default=["local_only", "centralised", "fedavg"])
    ap.add_argument("--L", type=int, default=30)
    ap.add_argument("--train-stride", type=int, default=2)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    assert all(s >= 100 for s in a.seeds), "pilot seeds must be >= 100 (study seeds are 0-9)"
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)

    cyc = pd.read_parquet(f"{a.processed}/cycles.parquet")
    cells = pd.read_csv(f"{a.processed}/cells.csv")
    T = cells.set_index("cell").eol
    for seed in a.seeds:
        sp = pilot_split(cells, seed)
        test = {c for d in sp.values() for c in d["_test"]}
        used = {c for d in sp.values() for k in ("fit", "val", "plan") for c in d[k]}
        assert not test & used, "pilot touched a test cell"
        cyc_p = cyc[cyc.cell.isin(used)]              # test cells physically removed
        data = build(cyc_p, sp, a.L, a.train_stride, pooled=False)
        for E in a.E:
            for name in a.methods:
                for le in ([None] if name in SHARED_ONLY else a.local_epochs):
                    tag = f"s{seed}_{name}_E{E}" + (f"_e{le}" if le else "")
                    path = f"{a.out}/{tag}.parquet"
                    if os.path.exists(path):
                        continue
                    if le and (E - a.P) % le:
                        continue
                    t0 = time.time()
                    models, info = all_methods()[name](data, E, a.P, seed, local_epochs=le)
                    src = data
                    rows = []
                    from battery.model import predict
                    for site, m in models.items():
                        for part in ("val", "plan"):
                            X, y, meta = src[site][part]
                            rows.append(pd.DataFrame({"seed": seed, "method": name, "E": E, "e": le or 0,
                                                      "site": site, "part": part, "cell": meta.cell,
                                                      "cycle": meta.cycle, "y": y, "yhat": predict(m, X)}))
                    pr = pd.concat(rows, ignore_index=True)
                    pr["T"] = pr.cell.map(T)
                    pr.to_parquet(path, index=False)
                    v = pr[pr.part == "val"]
                    rmse = v.groupby("site").apply(lambda g: np.sqrt(((g.yhat - g.y) ** 2).mean()),
                                                   include_groups=False).mean()
                    extra = ""
                    if "groups" in info:
                        joins = sum(sum(v) for v in info["joined"].values())
                        extra = (f"  groups {info['groups']}  ARI {info['ari']:.2f}  sil {info['silhouette']:.2f}"
                                 f"  joins {joins}/{info['rounds'] * len(info['joined'])}")
                    print(f"{tag}: val RMSE (site mean) {rmse:.1f}  rounds {info['rounds']}  "
                          f"{time.time() - t0:.0f}s{extra}", flush=True)


if __name__ == "__main__":
    main()
