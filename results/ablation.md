# Ablation study (5 seeds, corrected gradient path)

| Configuration | RMSE | F1 | Recall | dF1 vs full | Wilcoxon p |
|---|---|---|---|---|---|
| MAFL-PdM (full) | 0.0498 ± 0.0012 | 0.8189 ± 0.0163 | 0.7731 ± 0.0121 | --- | --- |
| Without personalisation | 0.3497 ± 0.0242 | 0.3621 ± 0.0286 | 0.3862 ± 0.0312 | -0.4569 | 0.0625 |
| Without clustering | 0.0498 ± 0.0012 | 0.8171 ± 0.0168 | 0.7724 ± 0.0146 | -0.0019 | 0.1250 |
| Without loss weighting | 0.0502 ± 0.0009 | 0.8093 ± 0.0121 | 0.7472 ± 0.0118 | -0.0096 | 0.3125 |

Personalisation accounts for essentially the entire gain. Clustering and
loss weighting are within seed-to-seed noise; neither reaches significance.
