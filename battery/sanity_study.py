"""Pre-registered sanity requirement (PREREGISTRATION.md §6): ridge and 1-NN on the SAME
seeds, folds and inner splits as the study, trained on the same fit cells with the same
per-site scalers and training stride; test windows stride 1. RMSE is computed exactly as in
battery/analyze.py: per run, mean over sites of the per-site RMSE; then per seed, mean over folds.

    python -I battery/sanity_study.py <processed> <analysis_out_dir>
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
from battery.study import SETTINGS, build


def main(processed, out):
    st = SETTINGS
    cyc = pd.read_parquet(f"{processed}/cycles.parquet")
    cells = pd.read_csv(f"{processed}/cells.csv")
    rows = []
    for seed in range(10):
        for fold in range(st["k_folds"]):
            sp = inner_split(make_fold(cells, fold, k=st["k_folds"], seed=seed), seed, st["val_frac"])
            data = build(cyc, sp, st["L"], st["train_stride"])
            per = {"ridge": [], "knn1": [], "ridge300": [], "knn1300": []}
            for site, d in data.items():
                Xtr, ytr, _ = d["train"]
                Xte, yte, _ = d["test"]
                ftr, fte = Xtr.reshape(len(Xtr), -1), Xte.reshape(len(Xte), -1)
                for name, yhat in (("ridge", np.clip(Ridge(1.0).fit(ftr, ytr).predict(fte), 0, None)),
                                   ("knn1", KNeighborsRegressor(1).fit(ftr, ytr).predict(fte))):
                    se = (yhat - yte) ** 2
                    per[name].append(np.sqrt(se.mean()))
                    per[name + "300"].append(np.sqrt(se[yte <= 300].mean()))
            rows.append(dict(seed=seed, fold=fold, **{k: float(np.mean(v)) for k, v in per.items()}))
            print(f"seed {seed} fold {fold} done", flush=True)
    base = pd.DataFrame(rows).groupby("seed").mean().drop(columns="fold")
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(f"{out}/run_info.csv"):   # baselines only (v3 development)
        base.to_csv(f"{out}/sanity_baselines_by_seed.csv")
        print(base.mean().round(2).to_string())
        return

    info = pd.read_csv(f"{out}/run_info.csv")
    cnn = info.groupby(["method", "seed"])[["rmse", "rmse_rul300"]].mean()
    lines = []
    for m in sorted(info.method.unique()):
        c = cnn.loc[m]
        for b in ("ridge", "knn1"):
            r = paired((c.rmse - base[b]).to_numpy())
            lines.append(dict(method=m, baseline=b, cnn_rmse=c.rmse.mean(), base_rmse=base[b].mean(),
                              diff=r["mean"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], p=r["p"],
                              cnn_rmse300=c.rmse_rul300.mean(), base_rmse300=base[b + "300"].mean()))
    res = pd.DataFrame(lines)
    base.to_csv(f"{out}/sanity_baselines_by_seed.csv")
    res.round(4).to_csv(f"{out}/sanity_vs_cnn.csv", index=False)
    print(res.round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
