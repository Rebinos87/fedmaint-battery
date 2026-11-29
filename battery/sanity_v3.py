"""v3 sanity requirement: ridge (7 features, and + 3 discharge-curve features) and 1-NN on the same seeds, folds, inner splits, fit cells and
per-site scalers as the CNN arms; RMSE = mean over sites of per-site RMSE, per role
(confirm / dev), then mean over folds per seed; paired with the CNN arms' rmse_confirm.

    python -I battery/sanity_v3.py <processed_v3full> <analysis_out_dir> <seed> [<seed> ...]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

from battery.analyze import paired
from battery.splits import inner_split, make_fold
from battery.features import DQ_FEATURES
from battery.study import SETTINGS, build


def main(processed, out, seeds):
    st = SETTINGS
    cyc = pd.read_parquet(f"{processed}/cycles.parquet")
    cells = pd.read_csv(f"{processed}/cells.csv")
    site_role = cells.groupby("site").role.first()
    rows = []
    for seed in seeds:
        for fold in range(st["k_folds"]):
            sp = inner_split(make_fold(cells, fold, k=st["k_folds"], seed=seed), seed, st["val_frac"])
            for fs, c in (("", cyc.drop(columns=DQ_FEATURES)), ("_dq", cyc)):   # 7 features; + curve features
                data = build(c, sp, st["L"], st["train_stride"])
                for site, d in data.items():
                    Xtr, ytr, _ = d["train"]
                    Xte, yte, _ = d["test"]
                    ftr, fte = Xtr.reshape(len(Xtr), -1), Xte.reshape(len(Xte), -1)
                    fits = [("ridge" + fs, np.clip(Ridge(1.0).fit(ftr, ytr).predict(fte), 0, None))]
                    if not fs:
                        fits.append(("knn1", KNeighborsRegressor(1).fit(ftr, ytr).predict(fte)))
                    for name, yhat in fits:
                        rows.append(dict(seed=seed, fold=fold, site=site, role=site_role[site], method=name,
                                         rmse=float(np.sqrt(np.mean((yhat - yte) ** 2)))))
            print(f"seed {seed} fold {fold} done", flush=True)
    B = pd.DataFrame(rows).groupby(["method", "role", "seed", "fold"]).rmse.mean().groupby(["method", "role", "seed"]).mean()
    B.to_csv(f"{out}/sanity_baselines_by_seed.csv")
    info = pd.read_csv(f"{out}/run_info.csv")
    cnn = info.groupby(["method", "seed"]).rmse_confirm.mean()
    res = []
    for m in sorted(info.method.unique()):
        for b in ("ridge", "ridge_dq", "knn1"):
            base = B.loc[(b, "confirm")]
            j = pd.concat([cnn.loc[m], base], axis=1, join="inner")
            r = paired((j.iloc[:, 0] - j.iloc[:, 1]).to_numpy())
            res.append(dict(method=m, baseline=b, cnn_rmse=j.iloc[:, 0].mean(), base_rmse=j.iloc[:, 1].mean(),
                            diff=r["mean"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], p=r["p"], n=r["n"]))
    res = pd.DataFrame(res)
    res.round(4).to_csv(f"{out}/sanity_vs_cnn.csv", index=False)
    print(res.round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]])
