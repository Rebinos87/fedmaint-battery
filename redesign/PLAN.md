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
- **H3** (revised after the pilot, 29 Nov 2026) A replacement margin set by cell-level
  conformal risk control, calibrated per lab, (a) keeps the in-service failure rate of test
  cells at or below α = 0.10 in each lab, and (b) has a fleet cost that differs from that of a
  margin tuned to minimise cost on the same calibration cells (two-sided; no direction
  assumed, because in the pilot the two were close). Replacing on the point prediction is
  reported only as a reference: in the pilot it let about half the cells fail.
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
| Operator: participation | join while the received group model keeps improving on its own validation cells; communication charged | always join; random 50 % | cost, rounds joined, bytes |
| Orchestrator: partner grouping | after 3 global rounds, cluster mean-centred updates (silhouette ≥ 0.25), aggregate within groups | one global model; IFCA; known (lab) grouping; random grouping | ARI, cost |
| Maintenance planner | replace when prediction minus a conformal margin reaches the lead time | cost-tuned margin; point prediction (reference) | fleet cost vs oracle; failure rate per lab |

Personalisation is held fixed (same fine-tuning step for every federated method) and not studied.
No differential privacy, no privacy claim beyond data locality.

## 5. Cost metric

The planner checks each cell after every cycle k. When ŷ_k − m_site ≤ τ it orders a
replacement, which happens at t_r = k + τ (τ = lead time, 50 cycles). For a cell with end of
life T: cost = c_p + c_p (T − t_r)/T if t_r < T, else c_f. Primary outcome: mean cost per
test cell minus the oracle's (ordering at T − τ − 1), at c_f/c_p = 10; 5 and 20 reported.

Margin m_site = g · T̄_site, where T̄_site is the mean end of life of the site's training cells.
- **Conformal:** each calibration cell has a score s_c = min over k ≤ T − τ − 1 of
  (ŷ_k − τ)/T̄_site, which is the smallest g that would have replaced that cell in time.
  g is the ⌈(1 − α)(n + 1)⌉-th smallest s_c among the lab's n calibration cells. Then
  P(a new cell fails) ≤ α if the normalised scores are exchangeable within the lab.
  Calibration is per lab because a site has only 3–5 calibration cells (α = 0.1 needs at
  least 9), and pooling both labs let HUST fail far above α in the pilot.
- **Tuned:** g minimises mean cost on the same calibration cells, per lab.

Secondary: RUL RMSE in cycles (overall and for RUL ≤ 300), failure rate per lab, rounds,
bytes. Overall RMSE is not a proxy for cost: in the pilot it ranked methods differently.

## 6. Baselines and protocol

Same total local epochs for every method. Frozen from the pilot (`results_battery/pilot/`):
E = 20 local epochs; every shared method spends 16 in its shared phase plus P = 4 of the
same local fine-tuning (FedAvg 8 rounds × 2 epochs); window L = 30, training stride 2, Adam
lr 1e-3 (fine-tune 3e-4), batch 256; τ = 50; α = 0.10. Inputs are scaled per site for every
method, including centralised. Baselines: local-only, centralised, FedAvg, IFCA,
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
2. Pilot on 2 seeds to fix budget, lead time, costs (done 29 Nov 2026, pilot seeds 100–101,
   no test cell loaded); implement and smoke-test the three agents (done, `battery/federated.py`);
   commit the pre-registration (`PREREGISTRATION.md`, drafted 29 Nov 2026).
3. Full runs; Tongji outsider runs last.
4. Analysis, figures with real variable names only, manuscript.
5. Venue once results are in.

Open: batteries instead of turbofans? Tongji outsiders or LFP only? CertiFed separation OK?
Keep "Industrial IoT" in the title or move to energy-storage fleets?
