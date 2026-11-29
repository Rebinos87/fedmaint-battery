"""v3 development: FedAvg (and ridge / 1-NN) with vs without the discharge-curve features, on the
v2 seeds 0-9 and splits (MIT + HUST only). Paired over seeds.

    python -I battery/dev_v3_features_report.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from battery.analyze import paired

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results_battery")


def seed_mean(path, method="fedavg"):
    r = pd.read_csv(path)
    return r[r.method == method].groupby("seed").rmse.mean()


def main():
    old_p = pd.read_csv(f"{D}/dev_v3/planner_v2runs.csv")
    new_p = pd.read_csv(f"{D}/dev_v3/planner_fedavg_dq.csv")
    rows = []
    for pol in ("conformal", "floored", "point"):
        for col in ("regret", "fail"):
            a = new_p[(new_p.method == "fedavg") & (new_p.policy == pol)].set_index("seed")[col].sort_index()
            b = old_p[(old_p.method == "fedavg") & (old_p.policy == pol)].set_index("seed")[col].sort_index()
            r = paired(a - b)
            rows.append(dict(quantity=f"fedavg {col} ({pol}, cf 10)", without=b.mean(), with_dq=a.mean(),
                             diff=r["mean"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], p=r["p"]))
    a = seed_mean(f"{D}/dev_v3/planner_fedavg_dq_rmse.csv")
    b = seed_mean(f"{D}/dev_v3/planner_v2runs_rmse.csv")
    r = paired(a - b)
    rows.append(dict(quantity="fedavg RMSE (cycles)", without=b.mean(), with_dq=a.mean(), diff=r["mean"],
                     ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], p=r["p"]))
    bo = pd.read_csv(f"{D}/study/sanity_baselines_by_seed.csv").set_index("seed")
    bn = pd.read_csv(f"{D}/dev_v3/baselines_dq/sanity_baselines_by_seed.csv").set_index("seed")
    for m in ("ridge", "knn1", "ridge300", "knn1300"):
        r = paired(bn[m] - bo[m])
        rows.append(dict(quantity=f"{m} RMSE (cycles)", without=bo[m].mean(), with_dq=bn[m].mean(), diff=r["mean"],
                         ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], p=r["p"]))
    # does the CNN now beat ridge clearly?
    r = paired((a - bn["ridge"]).dropna())
    rows.append(dict(quantity="fedavg - ridge RMSE, both with dq", without=float("nan"), with_dq=float("nan"),
                     diff=r["mean"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], p=r["p"]))
    out = pd.DataFrame(rows)
    out.round(4).to_csv(f"{D}/dev_v3/features_comparison.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
