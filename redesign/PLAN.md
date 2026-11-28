# MAFL-PdM v2 — redesign plan (draft for co-author review)

Status: draft, 28 Nov 2026, revised the same day so that nothing overlaps CertiFed-PdM.
Shared doc: https://claude.ai/artifact/P8NqtCQXbv2oKvXraKxhgj (this file mirrors it).
No code yet. Hypotheses are frozen in a pre-registration commit before the first real result.

## 1. Why v1 cannot be revised

| Problem | Evidence |
|---|---|
| Synthetic labels that encode only time: RUL = exp(-1.6 t/n) | `src/mafl_pdm.py:98`; no failure events in either dataset |
| Memorisation | 1-NN lookup, no training: RMSE 0.031 on Factory 0 vs MAFL-PdM 0.032 (random split) |
| Scaler fitted before the split, manuscript says otherwise | `src/mafl_pdm.py:121`, `:130` |
| Unequal training budgets | FedAvg/FedProx 10×1 epochs, MAFL-PdM 30×4 + 8 |
| Clustering, agents, privacy unsupported | ΔF1 −0.002; all clients every round; fixed-rule planner; no DP noise |

## 2. Question and hypotheses

Can operator agents that decide whether to join each training round, which partners to learn
with, and when to replace each battery lower a fleet's replacement cost compared with standard
federated learning, at the same training budget?

- **H1** Full system has lower fleet replacement cost than FedAvg at matched budget.
- **H2** Learned partner grouping recovers the known lab × stress grouping (ARI above a preset
  value) and lowers cost only where the known grouping does.
- **H3** Replacing on the lower bound of a site-calibrated (conformal) RUL interval lowers cost
  compared with replacing on the point prediction.
- **H4** Benefit-aware participation saves communication without raising cost, and an operator
  with a different chemistry learns to stay out.

## 3. Data: battery fleets run to end of life (80 % capacity, a measured event)

| | MIT–Stanford–TRI | HUST | Tongji (optional outsider) |
|---|---|---|---|
| Source | Severson et al., Nature Energy 4:383–391, 2019 | Ma et al., Energy Environ. Sci., 2022; Mendeley 10.17632/nsc7hnsg4s | Zhu et al., Nature Commun. 13, 2022; Zenodo 10.5281/zenodo.6379165 |
| Cells | 124 | 77 | 130 |
| Stress varied | 72 fast-charge protocols, 4C discharge | multi-stage discharge, 30 °C | temperature, C-rate |
| Chemistry | A123 APR18650M1A LFP | same cell | NCA, NCM, NCM+NCA |
| Sites | charge-protocol groups | discharge-protocol groups | one per chemistry |

About 8–12 LFP sites form the main federation; Tongji sites only test H4.

**Confirmed on download (28 Nov 2026, code in `battery/`, tests in `tests/test_battery_pipeline.py`).**
All CC BY 4.0. 124 MIT + 77 HUST = 201 cells, 245,356 cycles before end of life.
Five MIT cells stitched across batches 1→2 (EOL 1852, 2160, 2237, 1434, 1709); 11 cells
excluded as in Severson 2019. Nine sites with 18–27 cells each: MIT batch × first-step
charge C-rate (low/high; batches 2–3 all charge to 80 % in 10 min, so charge time cannot
separate them) and HUST mean discharge rate (tertiles). Same policy → same site.
HUST has no temperature or internal resistance, so the shared per-cycle features are:
discharge and charge capacity, coulombic efficiency, charge and discharge time, mean
charge and discharge voltage. Glitches (2,551 values) are cleaned using past cycles only.

Sanity baselines, RUL RMSE in cycles, mean over sites, 5 cell-level folds, window 30:
naive mean 398, cycle number only 291, ridge 169, 1-NN 196; 1-NN with a random
window split (the v1 protocol) 23.5, i.e. leakage inflates accuracy about 8×.

## 4. Agents

| Agent | Decision | Compared with | Measured by |
|---|---|---|---|
| Operator: participation | join a round or not from its own validation trend; communication charged | always join; random 50 % | cost, rounds joined, bytes |
| Orchestrator: partner grouping | group by update similarity, aggregate within groups | one global model; known grouping; random grouping | ARI, cost |
| Maintenance planner | replace when the interval's lower bound reaches the lead time | point prediction; one fixed threshold | fleet cost vs oracle; coverage |

Personalisation is held fixed (same fine-tuning step for every federated method) and not studied.
No differential privacy, no privacy claim beyond data locality.

## 5. Cost metric

Replace at t_r for a cell with end of life T: cost = c_p + c_w (T − t_r) if t_r < T, else c_f.
Mean cost per test cell relative to an oracle; c_f / c_p ∈ {5, 10, 20}. Also RUL RMSE/MAPE in
cycles and interval coverage, per site and overall.

## 6. Baselines and protocol

Same total local epochs for every method. Baselines: local-only, centralised, FedAvg, IFCA,
FedAvg within the known grouping, MAFL-PdM v2 + one ablation per agent. Predictor: small 1D CNN on
the seven shared per-cycle features (§3). It must beat ridge and 1-NN at every site group.

- Split by cell into train / calibration / test before windowing; repeated cell-level folds.
- Scaling and imputation fitted on training cells per site; asserted by a code test.
- Windows built inside each cell after the split; intervals calibrated on calibration cells only.
- ≥ 10 seeds × folds; paired t-intervals; Holm correction; per-site tables.
- Sanity checks: naive mean and 1-NN lookup.

## 7. Separation from CertiFed-PdM

| | CertiFed-PdM | MAFL-PdM v2 |
|---|---|---|
| Domain / data | turbofans, bearings, trucks (C-MAPSS, XJTU-SY, SCANIA) | Li-ion batteries (MIT–Stanford–TRI, HUST, Tongji) |
| Question | split of one privacy budget between federation and personalisation | do operator agents' decisions lower replacement cost |
| Mechanism | personalisation share, allocator, DP-Ditto | participation, partner grouping, risk-aware replacement |
| Personalisation | studied | fixed, identical everywhere |
| Privacy | formal DP + MIA audit | none beyond data locality |
| Clients from | fault mode, operating regime | lab, stress protocol |
| Model | LSTM + temporal attention | 1D CNN |
| Metric | F1 / RMSE under ε | fleet replacement cost, coverage |
| Baselines | FedAvg/FedProx, DP-Ditto | FedAvg, IFCA, known-group FedAvg |

## 8. Phases and open decisions

1. Download MIT–Stanford–TRI and HUST data (needs approval); confirm licences and groupings; build
   the cell-level pipeline and leakage tests.
2. Pilot on 2 seeds to fix budget, lead time, costs; commit the pre-registration.
3. Full runs; Tongji outsider runs last.
4. Analysis, figures with real variable names only, manuscript.
5. Venue once results are in.

Open: batteries instead of turbofans? Tongji outsiders or LFP only? CertiFed separation OK?
Keep "Industrial IoT" in the title or move to energy-storage fleets?
