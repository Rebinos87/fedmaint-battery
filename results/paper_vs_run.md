# Manuscript values vs. the reference run

Source of the "paper" column: `Manuscript_Complete.tex` (5 July), which is what the
Discover Internet of Things submission was converted from.
Source of the "run" column: `results/run_seed42.log`, produced by
`python src/mafl_pdm.py` at `SEED = 42` on the code in `notebooks/MAFL_PdM_Fixed.ipynb`.

## Setup

| Quantity | Paper | Run |
|---|---|---|
| Failure threshold τ | 0.1517 | **0.1519** |
| Naive mean-predictor RMSE | 0.2479 | 0.2479 ✓ |
| Mean training RUL | 0.3918 | 0.3929 |
| Training sequences | 47,968 | **40,000** |
| Test sequences | 30,444 | **28,452** |

The sequence counts cannot both be right. With four factories and the paper's own
stated cap of 10,000 training sequences per factory (Table 1), the training set
cannot exceed 40,000 — which is exactly what the run produces. The four factories
yield 37,313 + 37,313 + 37,315 + 30,312 = 142,253 sequences, so the 20% test split
is 28,452.

The paper's 30,444 test sequences implies ~152,220 total, about 9,970 more. That is
the size of the AI4I subset (`ai4i2020.csv`, 10,000 rows → ~9,980 sequences), which
the current code loads in `MAFL_PdM_Fixed_run.py` and then excludes, and which the
notebook drops entirely. **The reported dataset sizes appear to come from an earlier
five-factory configuration that included AI4I, not the four-factory setup the paper
describes.**

## Table 2 — overall comparison (reproduces)

| Method | Metric | Paper | Run |
|---|---|---|---|
| MAFL-PdM | RMSE | 0.0507 | 0.0509 |
| | MAE | 0.0356 | 0.0358 |
| | F1 | 0.7944 | 0.7990 |
| | Precision | 0.8157 | 0.8157 |
| | Recall | 0.7742 | 0.7830 |
| Centralised | RMSE | 0.0531 | **0.0512** |
| | MAE | 0.0318 | 0.0328 |
| | F1 | 0.8246 | 0.8279 |
| | Precision | 0.9087 | 0.9421 |
| | Recall | 0.7547 | 0.7385 |
| Vanilla FedAvg | RMSE | 0.2432 | 0.2450 |
| | F1 | 0.3630 | 0.3601 |
| FedProx | RMSE | 0.2890 | 0.2907 |
| | F1 | 0.3548 | 0.3506 |
| Static DP-FedAvg | RMSE | 0.4605 | 0.4716 |
| | F1 | 0.3201 | 0.3204 |
| | Recall | 0.8219 | **0.7487** |
| Local-only | RMSE | 0.0441 | 0.0438 |
| | F1 | 0.8444 | 0.8455 |

Everything matches to within a few thousandths except two cells.

**The headline claim does not survive.** The manuscript states in the abstract, the
results, the discussion, and the conclusion that MAFL-PdM's RMSE (0.0507)
*surpasses* the centralised upper bound (0.0531). In this run centralised training
gets 0.0512 against MAFL-PdM's 0.0509 — a gap of 0.0003, which is noise at a single
seed. The claim rests entirely on a centralised RMSE that did not reproduce.

## Table 3 — per-dataset (reproduces)

| Dataset | Method | Metric | Paper | Run |
|---|---|---|---|---|
| Predictive maintenance | MAFL-PdM | RMSE | 0.0354 | 0.0357 |
| | | F1 | 0.8089 | 0.8126 |
| | Centralised | RMSE | 0.0433 | 0.0403 |
| | | F1 | 0.8433 | 0.8524 |
| | Local-only | F1 | 0.8653 | 0.8660 |
| Measures | MAFL-PdM | RMSE | 0.0862 | 0.0863 |
| | | F1 | 0.7328 | 0.7395 |
| | Centralised | F1 | 0.7516 | **0.7253** |
| | Local-only | F1 | 0.7604 | 0.7571 |

## Table 4 — per-factory (does NOT reproduce)

| Factory | Metric | Paper | Run |
|---|---|---|---|
| Factory 0 | RMSE | 0.038 | **0.032** |
| | F1 | 0.812 | **0.908** |
| | Recall | 0.796 | **0.898** |
| Factory 1 | RMSE | 0.033 | **0.030** |
| | F1 | 0.809 | **0.900** |
| | Recall | 0.810 | **0.885** |
| Factory 2 | RMSE | 0.035 | **0.044** |
| | F1 | 0.806 | **0.646** |
| | Recall | 0.830 | **0.679** |
| Factory 3 | RMSE | 0.086 | 0.086 ✓ |
| | F1 | 0.733 | 0.740 |
| | Recall | 0.634 | 0.645 |
| Overall | RMSE | 0.051 | 0.051 ✓ |
| | F1 | 0.794 | 0.799 ✓ |
| | Recall | 0.774 | 0.783 ✓ |

The Overall row reproduces; the per-factory rows do not. The real spread across the
three predictive maintenance factories is wide — 0.908, 0.900, 0.646 — whereas the
paper reports them as nearly identical (0.812, 0.809, 0.806). Factory 2 is the
outlier the manuscript does not mention, and the manuscript's claim that the three
predictive maintenance factories are "consistent and high" is not supported.

The scatter figures shipped with the manuscript show 0.898, 0.906, 0.633, 0.733 —
close to this run and *not* to Table 4. So the figures were right and Table 4's
per-factory rows are the anomaly.

## Not reproducible at all

Table 5 (ablation) is not produced by this code. The manuscript already marks four
of its five rows as indicative estimates rather than measured values; running a
real ablation requires re-running with each component disabled.

## Baseline configuration

The federated baselines are not trained under the setting Table 1 describes:

| | Rounds | Local epochs | Total |
|---|---|---|---|
| MAFL-PdM | 30 | 4 (+8 personalisation) | 128 epochs |
| FedAvg / FedProx / DP-FedAvg | 10 | 1 | 10 epochs |

Their loss weighting also uses a failure threshold of 0.3 rather than τ = 0.1519,
FedProx uses μ = 0.01 rather than 0.002, and they optimise with AdamW
(weight decay 0.01) rather than Adam. Static DP-FedAvg adds Gaussian noise of
σ = 0.5 to the weights after training, with no clipping and no accountant, so its
reported ε ≈ 5.0 is not computed anywhere.
