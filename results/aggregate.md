# Aggregate over 5 seeds: [42, 43, 44, 45, 46]

## Setup

| Quantity | Value |
|---|---|
| Failure threshold tau | 0.1538 ± 0.0035 |
| Naive mean-predictor RMSE | 0.2478 ± 0.0022 |
| Mean training RUL | 0.3939 ± 0.0026 |
| MAFL-PdM mean epsilon | 4.49 ± 0.00 |
| Training sequences | 40000 |
| Test sequences | 28452 |

## Overall (combined test set)

| Method | RMSE | MAE | F1 | PRECISION | RECALL |
|---|---|---|---|---|---|
| MAFL-PdM | 0.0498 ± 0.0012 | 0.0348 ± 0.0008 | 0.8189 ± 0.0163 | 0.8722 ± 0.0478 | 0.7731 ± 0.0121 |
| Centralized | 0.0595 ± 0.0104 | 0.0346 ± 0.0056 | 0.8188 ± 0.0265 | 0.9363 ± 0.0343 | 0.7302 ± 0.0535 |
| Vanilla FedAvg | 0.2444 ± 0.0042 | 0.1910 ± 0.0056 | 0.3552 ± 0.0178 | 0.3303 ± 0.0195 | 0.3844 ± 0.0189 |
| FedProx (no clust.) | 0.2983 ± 0.0063 | 0.2265 ± 0.0066 | 0.3438 ± 0.0184 | 0.2986 ± 0.0174 | 0.4052 ± 0.0192 |
| Static DP-FedAvg | 0.4434 ± 0.0613 | 0.3760 ± 0.0563 | 0.2559 ± 0.0970 | 0.1947 ± 0.0390 | 0.4734 ± 0.3192 |
| Local-Only | 0.0443 ± 0.0011 | 0.0300 ± 0.0012 | 0.8510 ± 0.0143 | 0.9209 ± 0.0280 | 0.7923 ± 0.0339 |

## Headline claim: does MAFL-PdM beat centralised on RMSE?

| Seed | MAFL-PdM | Centralised | MAFL - Centralised |
|---|---|---|---|
| 42 | 0.0508 | 0.0778 | -0.0270 |
| 43 | 0.0508 | 0.0568 | -0.0060 |
| 44 | 0.0504 | 0.0558 | -0.0054 |
| 45 | 0.0483 | 0.0553 | -0.0070 |
| 46 | 0.0486 | 0.0520 | -0.0034 |
| **mean** | **0.0498** | **0.0595** | **-0.0097** |

MAFL-PdM has the lower RMSE in 5 of 5 seeds.
Wilcoxon signed-rank, two-sided: W=0.0, p=0.0625
Wilcoxon signed-rank, one-sided (MAFL < centralised): W=0.0, p=0.0312

At n=5 the smallest attainable two-sided p is 0.0625, so the two-sided
test cannot reach 0.05 however consistent the effect. The one-sided
test matches the manuscript's directional claim; report both.

## Per-dataset: Measures

| Method | RMSE | MAE | F1 | PRECISION | RECALL |
|---|---|---|---|---|---|
| MAFL-PdM | 0.0843 ± 0.0021 | 0.0627 ± 0.0015 | 0.7373 ± 0.0096 | 0.8904 ± 0.0324 | 0.6301 ± 0.0229 |
| Centralized | 0.0840 ± 0.0024 | 0.0587 ± 0.0017 | 0.7480 ± 0.0233 | 0.9290 ± 0.0241 | 0.6274 ± 0.0386 |
| Vanilla FedAvg | 0.1354 ± 0.0062 | 0.0998 ± 0.0034 | 0.6257 ± 0.0130 | 0.6242 ± 0.0539 | 0.6332 ± 0.0443 |
| FedProx (no clust.) | 0.1535 ± 0.0056 | 0.1224 ± 0.0051 | 0.6130 ± 0.0157 | 0.5327 ± 0.0294 | 0.7238 ± 0.0183 |
| Static DP-FedAvg | 0.4362 ± 0.0731 | 0.3664 ± 0.0712 | 0.2913 ± 0.0791 | 0.3402 ± 0.2026 | 0.5561 ± 0.3856 |
| Local-Only | 0.0778 ± 0.0014 | 0.0559 ± 0.0009 | 0.7553 ± 0.0234 | 0.9083 ± 0.0383 | 0.6484 ± 0.0422 |

## Per-dataset: Predictive Maintenance

| Method | RMSE | MAE | F1 | PRECISION | RECALL |
|---|---|---|---|---|---|
| MAFL-PdM | 0.0350 ± 0.0014 | 0.0273 ± 0.0009 | 0.8378 ± 0.0204 | 0.8691 ± 0.0530 | 0.8102 ± 0.0132 |
| Centralized | 0.0505 ± 0.0140 | 0.0280 ± 0.0066 | 0.8360 ± 0.0285 | 0.9379 ± 0.0367 | 0.7575 ± 0.0602 |
| Vanilla FedAvg | 0.2663 ± 0.0053 | 0.2158 ± 0.0073 | 0.2903 ± 0.0235 | 0.2660 ± 0.0233 | 0.3197 ± 0.0241 |
| FedProx (no clust.) | 0.3266 ± 0.0068 | 0.2547 ± 0.0071 | 0.2735 ± 0.0235 | 0.2375 ± 0.0217 | 0.3223 ± 0.0258 |
| Static DP-FedAvg | 0.4453 ± 0.0585 | 0.3786 ± 0.0526 | 0.2477 ± 0.1066 | 0.1831 ± 0.0570 | 0.4542 ± 0.3117 |
| Local-Only | 0.0291 ± 0.0018 | 0.0230 ± 0.0014 | 0.8737 ± 0.0145 | 0.9238 ± 0.0274 | 0.8301 ± 0.0358 |

## MAFL-PdM per-factory (personalised models)

| Factory | Dataset | RMSE | MAE | F1 | Precision | Recall | epsilon |
|---|---|---|---|---|---|---|---|
| Factory 0 | Predictive Maintenance | 0.0317 ± 0.0018 | 0.0253 ± 0.0015 | 0.8956 ± 0.0122 | 0.8956 ± 0.0215 | 0.8961 ± 0.0180 | 3.03 ± 0.00 |
| Factory 1 | Predictive Maintenance | 0.0293 ± 0.0010 | 0.0231 ± 0.0007 | 0.9085 ± 0.0057 | 0.9141 ± 0.0163 | 0.9035 ± 0.0189 | 4.44 ± 0.00 |
| Factory 2 | Predictive Maintenance | 0.0425 ± 0.0025 | 0.0335 ± 0.0017 | 0.6904 ± 0.0329 | 0.8161 ± 0.1690 | 0.6180 ± 0.0635 | 5.52 ± 0.00 |
| Factory 3 | Measures | 0.0843 ± 0.0021 | 0.0627 ± 0.0015 | 0.7373 ± 0.0096 | 0.8904 ± 0.0324 | 0.6301 ± 0.0229 | 4.99 ± 0.00 |
| **Overall** | **Combined** | 0.0498 ± 0.0012 | 0.0348 ± 0.0008 | 0.8189 ± 0.0163 | 0.8722 ± 0.0478 | 0.7731 ± 0.0121 | — |

