# MAFL-PdM v3 — pre-registration (confirmatory study)

Status: BINDING from the commit that adds this file (30 Nov 2026). No v3 study run (seeds
200–219) existed before this commit, and no model has been fitted to, or has predicted on, any
Attia or Tongji cell. Later changes go under "Deviations" with date and reason.
Code: `battery/`; frozen analysis: `battery/analyze_v3.py`; sanity check: `battery/sanity_v3.py`;
tests: `tests/` (all passing at commit). The v2 study (`PREREGISTRATION.md`, results commit
`ec31170`) is the motivating study and is reported in full.

## 1. Why v3, and what was decided on which data

v2 (MIT–Stanford–TRI + HUST, one LFP cell type) found: the agents did not lower cost compared with
FedAvg; grouping had nothing to fix (no negative transfer); the replacement rule mattered about
3× more than the federated method; a cost-tuned margin beat the conformal one on both regret and
failure. v3 therefore (a) adds fleets with a different chemistry, where sharing may hurt, and
(b) makes a cost-aware planner with a failure guarantee the main planner.

All v3 design choices were made on MIT + HUST data (development; already seen in v2):
- **Planner.** Risk-floored cost tuning, g = max(g_conformal, g_tuned) per lab. On the v2 runs at
  c_f = 10 it equals tuned (the tuned margin was always above conformal): mafl regret 0.48 vs
  0.85 conformal (`results_battery/dev_v3/planner_v2runs.csv`).
- **Features.** Three causal discharge-curve features (ΔQ(V) to cycle 10: log variance, min,
  mean) were tested with the pre-declared rule "keep only if ridge AND the CNN improve". Ridge
  improved (162 → 155.5 cycles), the FedAvg CNN did not (158 → 161; regret 0.50 → 0.62), so they
  are **not used** by the CNN (`results_battery/dev_v3/features_comparison.csv`). A linear model
  trained by the federated engine was tried as a second predictor and dropped (best RMSE 195
  within the budget; code kept in `battery/model.py`, unused).
- **Seeds.** Paired SD of mafl − learned_group regret ≈ 0.15 on v2. See §8 for power.

Only the following was inspected on the confirmation data before this commit: file lists, cell
names, capacity trajectories (to find which records reach end of life), and site sizes.

## 2. Data

| Source | Role | Cells used | Sites (cells) | Lab (calibration group) |
|---|---|---|---|---|
| Severson et al., Nature Energy 2019 (MIT–Stanford–TRI) | development | 124 | 6 (18–23) | mit |
| Ma et al., Energy Environ. Sci. 2022 (HUST) | development | 77 | 3 (25–27) | hust |
| Attia et al., Nature 578:397–402, 2020, validation batch 2019-01-24 | **confirmation** | 45 | mit_b9_low (20), mit_b9_high (25) by first charge step | mit |
| Zhu et al., Nature Commun. 2022 (Tongji), Zenodo 10.5281/zenodo.6405084 | **confirmation** | 88 of 130 | tongji_nca_25 (23), tongji_nca_warm (24), tongji_ncm_25 (8), tongji_ncm_warm (24), tongji_ncmnca (9) | tongji |

All CC BY 4.0. Attia: same lab, A123 cell and cycler as Severson, so it belongs to lab mit;
EOL = its official cycle life (records continuing past it are cut). Tongji: NCA, NCM (3.5 Ah) and
NCM+NCA (2.5 Ah) 18650 cells at 25, 35 and 45 °C; EOL = first cycle whose 5-cycle rolling median
discharge capacity is below 80 % of nominal; 42 cells excluded because the record stops before
that or EOL < 100 cycles (all nine 1C-discharge NCA cells reach it within ~30 cycles). Sites:
chemistry × temperature (25 °C vs ≥ 35 °C). Total 334 cells, 16 sites, 306,147 cycles
(`battery/build.py --v3`). Features: the seven v2 per-cycle features, scaled per site on fit cells.

## 3. Splits

Study seeds 200–219 × 5 cell-level folds stratified by site; inner split exactly as v2 (test 1/5;
calibration 20 % of the rest; validation 25 % of the remaining; rest fit). Each seed's five
folds test every cell exactly once.

## 4. Arms (same budget as v2: E = 20, 16 shared + 4 fine-tuning, 8 rounds × 2 epochs)

local_only, centralised, fedavg, ifca (K = 3 = labs), known_group (by lab), learned_group,
participation_only, mafl (learned grouping + participation agent). Agents, CNN and all
hyperparameters exactly as v2 (`PREREGISTRATION.md` §4). random_group and mafl_random_join
are not rerun.

## 5. Planner and outcome

Replace when ŷ_k − g_lab·T̄_site ≤ τ, replacement at k + τ; τ = 50, α = 0.10; margins per lab on
each run's calibration cells: conformal, tuned (min mean cost), **floored = max(conformal,
tuned)** (primary), point (reference). Cost 1 + (T − t_r)/T if t_r < T, else c_f; regret = cost −
(1 + 1/T). **Primary outcome:** mean regret over CONFIRMATION test cells (Attia + Tongji) of a
seed, floored planner, c_f = 10. Also reported: c_f ∈ {5, 20}, all policies, development cells,
per source and per site, failure rates, RMSE, bytes, groups, ARI.

## 6. Hypotheses (unit = seed, paired t; Holm over P1, G1, G2, M1 at 0.05)

| | Hypothesis | Test |
|---|---|---|
| P1 | the floored planner has lower regret than the conformal one (mafl, confirmation cells) | one-sided |
| G1 | learned groups recover the labs (mit / hust / tongji) | mean ARI (learned_group) > 0.5, one-sided |
| G2 | on Tongji test cells, learned grouping has lower regret than FedAvg | one-sided |
| M1 | the full system has lower regret than FedAvg (confirmation cells) | one-sided |
| P2 (criterion) | floored planner (mafl) failure in Attia and in Tongji: mean ≤ 0.10 and one-sided 95 % upper bound ≤ 0.15 | — |
| M2 (secondary) | mafl − learned_group regret < 0.05 (non-inferiority); bytes reported | one-sided, not in Holm family |

Reported exactly as `battery/analyze_v3.py` outputs, including null results; p = 1 when all
paired differences equal the null value.

**Sanity requirement.** On the same seeds and splits, CNN arms are compared with ridge (7
features), ridge with the curve features, and 1-NN (`battery/sanity_v3.py`). If ridge beats
fedavg on confirmation cells, this is stated as a limitation and nothing is suppressed.

## 7. Fixed a priori (not tuned on any data)

Warm-up 3 rounds, silhouette ≥ 0.25, k ≤ 4, ARI threshold 0.5, NI margin 0.05, failure bound 0.15,
τ, α, c_f, MIN_EOL = 100, Tongji EOL rule and site definition.

## 8. Compute and power

Core arms (fedavg, ifca, known_group, learned_group, mafl): seeds 200–219 (n = 20);
local_only, centralised, participation_only: seeds 200–209. 650 runs.
With the v2 SD (0.15), n = 20 gives about 40 % power for M2's non-inferiority at margin 0.05 if
the true difference is 0, which is why M2 is secondary. Predictions: `data_battery/runs_v3`
(git-ignored); analysis: `results_battery/study_v3/`.

## Deviations

(none yet)
