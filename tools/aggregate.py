"""Aggregate results/metrics_seed*.json into mean +/- std tables.

    python tools/aggregate.py

Prints the tables and writes results/aggregate.md. Also runs a paired
comparison of MAFL-PdM against the centralised baseline on RMSE, which is
the manuscript's headline claim.
"""
import glob
import json
import pathlib
import statistics

import numpy as np
from scipy.stats import wilcoxon

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULT_DIR = REPO_ROOT / "results"

paths = sorted(glob.glob(str(RESULT_DIR / "metrics_seed*.json")))
if not paths:
    raise SystemExit("no metrics_seed*.json in results/ -- run the experiment first")

runs = [json.load(open(p, encoding="utf8")) for p in paths]
seeds = [r["seed"] for r in runs]

METHODS = ["MAFL-PdM", "Centralized", "Vanilla FedAvg", "FedProx (no clust.)",
           "Static DP-FedAvg", "Local-Only"]
METRICS = ["rmse", "mae", "f1", "precision", "recall"]

out = []


def w(line=""):
    out.append(line)
    print(line)


def ms(values, places=4):
    """mean +/- sample standard deviation"""
    m = statistics.mean(values)
    s = statistics.stdev(values) if len(values) > 1 else 0.0
    return "%.*f ± %.*f" % (places, m, places, s)


w("# Aggregate over %d seeds: %s" % (len(runs), seeds))
w()

# ---- setup constants -------------------------------------------------------
w("## Setup")
w()
w("| Quantity | Value |")
w("|---|---|")
for key, label, places in [
        ("threshold", "Failure threshold tau", 4),
        ("naive_rmse", "Naive mean-predictor RMSE", 4),
        ("mean_train_rul", "Mean training RUL", 4),
        ("mafl_mean_epsilon", "MAFL-PdM mean epsilon", 2)]:
    w("| %s | %s |" % (label, ms([r[key] for r in runs], places)))
for key, label in [("n_train_total", "Training sequences"),
                   ("n_test_total", "Test sequences")]:
    vals = {r[key] for r in runs}
    w("| %s | %s |" % (label, vals.pop() if len(vals) == 1 else sorted(vals)))
w()

# ---- overall ---------------------------------------------------------------
w("## Overall (combined test set)")
w()
w("| Method | " + " | ".join(m.upper() for m in METRICS) + " |")
w("|---" * (len(METRICS) + 1) + "|")
for method in METHODS:
    cells = [ms([r["overall"][method][k] for r in runs]) for k in METRICS]
    w("| %s | %s |" % (method, " | ".join(cells)))
w()

# ---- headline claim --------------------------------------------------------
w("## Headline claim: does MAFL-PdM beat centralised on RMSE?")
w()
mafl = np.array([r["overall"]["MAFL-PdM"]["rmse"] for r in runs])
cent = np.array([r["overall"]["Centralized"]["rmse"] for r in runs])
diff = mafl - cent  # negative => MAFL better (lower RMSE)
w("| Seed | MAFL-PdM | Centralised | MAFL - Centralised |")
w("|---|---|---|---|")
for s, a, b in zip(seeds, mafl, cent):
    w("| %d | %.4f | %.4f | %+.4f |" % (s, a, b, a - b))
w("| **mean** | **%.4f** | **%.4f** | **%+.4f** |"
  % (mafl.mean(), cent.mean(), diff.mean()))
w()
wins = int((diff < 0).sum())
w("MAFL-PdM has the lower RMSE in %d of %d seeds." % (wins, len(runs)))
if len(runs) >= 5:
    try:
        stat, p2 = wilcoxon(mafl, cent)
        w("Wilcoxon signed-rank, two-sided: W=%.1f, p=%.4f" % (stat, p2))
        stat1, p1 = wilcoxon(mafl, cent, alternative="less")
        w("Wilcoxon signed-rank, one-sided (MAFL < centralised): W=%.1f, p=%.4f"
          % (stat1, p1))
        w()
        w("At n=%d the smallest attainable two-sided p is %.4f, so the two-sided"
          % (len(runs), 2.0 / 2 ** len(runs)))
        w("test cannot reach 0.05 however consistent the effect. The one-sided")
        w("test matches the manuscript's directional claim; report both.")
    except ValueError as exc:
        w("Wilcoxon not applicable: %s" % exc)
w()

# ---- per-dataset -----------------------------------------------------------
datasets = sorted(runs[0]["per_dataset"]["MAFL-PdM"])
for ds in datasets:
    w("## Per-dataset: %s" % ds)
    w()
    w("| Method | " + " | ".join(m.upper() for m in METRICS) + " |")
    w("|---" * (len(METRICS) + 1) + "|")
    for method in METHODS:
        vals = [r["per_dataset"][method].get(ds) for r in runs]
        if any(v is None for v in vals):
            continue
        cells = [ms([v[k] for v in vals]) for k in METRICS]
        w("| %s | %s |" % (method, " | ".join(cells)))
    w()

# ---- per-factory -----------------------------------------------------------
w("## MAFL-PdM per-factory (personalised models)")
w()
w("| Factory | Dataset | RMSE | MAE | F1 | Precision | Recall | epsilon |")
w("|---|---|---|---|---|---|---|---|")
for idx in sorted(runs[0]["mafl_per_factory"], key=int):
    rows = [r["mafl_per_factory"][idx] for r in runs]
    cells = [ms([x[k] for x in rows]) for k in METRICS]
    w("| Factory %s | %s | %s | %s |"
      % (idx, rows[0]["source"], " | ".join(cells),
         ms([x["epsilon"] for x in rows], 2)))
overall_cells = [ms([r["overall"]["MAFL-PdM"][k] for r in runs]) for k in METRICS]
w("| **Overall** | **Combined** | %s | — |" % " | ".join(overall_cells))
w()

path = RESULT_DIR / "aggregate.md"
path.write_text("\n".join(out) + "\n", encoding="utf8")
print("\nWrote", path)
