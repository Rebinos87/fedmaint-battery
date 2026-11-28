"""Sanity baselines on cell-level folds (each site uses only its own training cells).

    python -I battery/baselines.py <processed_dir> <out_csv> [L] [k_folds] [seed]

naive_mean   site's mean training RUL, ignoring the input
cycle_only   site's mean training EOL minus the current cycle number (no sensor data)
knn1         1-NN on the flattened, scaled window
ridge        ridge regression on the flattened, scaled window
knn1_leaky   DIAGNOSTIC ONLY: 1-NN with a random split of WINDOWS (cells shared by
             train and test), i.e. the v1 protocol. Shows how much a window split inflates.
Any federated model must beat cycle_only and knn1 to claim it learned degradation.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))  # no wmic on this machine

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

from battery.splits import make_fold
from battery.windows import make_windows, site_datasets


def run(processed, L=30, k=5, seed=0, train_stride=5):
    cyc = pd.read_parquet(f"{processed}/cycles.parquet")
    cells = pd.read_csv(f"{processed}/cells.csv")
    eol = cells.set_index("cell").eol
    preds = []
    for fold in range(k):
        t0 = time.time()
        split = make_fold(cells, fold, k=k, seed=seed)
        ds = site_datasets(cyc, split, L, train_stride=train_stride)
        for site, d in split.items():
            Xtr, ytr, mtr = ds[site]["train"]
            Xte, yte, mte = ds[site]["test"]
            ftr, fte = Xtr.reshape(len(Xtr), -1), Xte.reshape(len(Xte), -1)
            p = {
                "naive_mean": np.full(len(yte), ytr.mean()),
                "cycle_only": np.clip(eol[d["train"]].mean() - mte.cycle.to_numpy(), 0, None),
                "knn1": KNeighborsRegressor(1).fit(ftr, ytr).predict(fte),
                "ridge": np.clip(Ridge(1.0).fit(ftr, ytr).predict(fte), 0, None),
            }
            for name, yhat in p.items():
                preds.append(pd.DataFrame({"fold": fold, "site": site, "method": name,
                                           "cell": mte.cell, "cycle": mte.cycle, "y": yte, "yhat": yhat}))
            # leaky diagnostic: random 80/20 split of this site's windows
            site_cells = d["train"] + d["cal"] + d["test"]
            Xa, ya, ma = make_windows(cyc, site_cells, L, train_stride, ds[site]["scaler"])
            rng = np.random.default_rng(seed * 100 + fold)
            perm = rng.permutation(len(ya))
            cut = int(0.8 * len(ya))
            tr, te = perm[:cut], perm[cut:]
            yhat = KNeighborsRegressor(1).fit(Xa[tr].reshape(len(tr), -1), ya[tr]).predict(
                Xa[te].reshape(len(te), -1))
            preds.append(pd.DataFrame({"fold": fold, "site": site, "method": "knn1_leaky",
                                       "cell": ma.cell.iloc[te].to_numpy(), "cycle": ma.cycle.iloc[te].to_numpy(),
                                       "y": ya[te], "yhat": yhat}))
        print(f"fold {fold} done in {time.time() - t0:.0f}s", flush=True)
    return pd.concat(preds, ignore_index=True)


def summarise(pr):
    pr = pr.assign(se=(pr.yhat - pr.y) ** 2, ae=(pr.yhat - pr.y).abs())
    # per site: pool test windows over folds; overall: mean over sites (each site weighs equally)
    per_site = pr.groupby(["method", "site"]).agg(rmse=("se", lambda s: np.sqrt(s.mean())), mae=("ae", "mean"))
    fold_rmse = pr.groupby(["method", "fold", "site"]).se.mean().pow(0.5).groupby(["method", "fold"]).mean()
    overall = pd.DataFrame({"rmse_site_mean": per_site.rmse.groupby("method").mean(),
                            "mae_site_mean": per_site.mae.groupby("method").mean(),
                            "rmse_fold_sd": fold_rmse.groupby("method").std()})
    return per_site, overall


if __name__ == "__main__":
    processed, out = sys.argv[1], sys.argv[2]
    L, k, seed = (int(x) for x in (sys.argv[3:6] + ["30", "5", "0"][len(sys.argv[3:6]):]))
    pr = run(processed, L, k, seed)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    per_site, overall = summarise(pr)
    per_site.round(1).to_csv(out)
    overall.round(1).to_csv(out.replace(".csv", "_overall.csv"))
    order = ["naive_mean", "cycle_only", "ridge", "knn1", "knn1_leaky"]
    print("\nRUL error in cycles, mean over 9 sites (5 cell-level folds):")
    print(overall.loc[order].round(1).to_string())
    print("\nRMSE per site:")
    print(per_site.rmse.unstack("method")[order].round(0).to_string())
