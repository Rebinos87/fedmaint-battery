# MAFL-PdM v3 — plan (29 Nov 2026)

v2 (pre-registered `80b217d`, results `ec31170`) is the motivating study and is reported in
full in the paper. v3 changes are motivated by v2's results, so v3 is confirmed only on
cells no v2 or v3 design decision has seen.

## What v2 showed (seeds 0–9, MIT–Stanford–TRI + HUST, all one A123 LFP cell)

| Finding | Number | Consequence for v3 |
|---|---|---|
| Agents do not beat FedAvg | mafl − fedavg regret +0.086 (CI −0.13, +0.30) | test them where mixing is harmful (other chemistries) |
| Grouping has nothing to fix | known − fedavg ≈ 0 in both labs | add heterogeneity, not new agents |
| Replacement rule dominates cost | conformal 0.85 vs tuned 0.48 (mafl); spread over federated arms ≈ 0.1 | planner becomes the main contribution |
| Conformal targets the wrong quantity | conformal fails 9 %, tuned 4 % and is cheaper | cost-tuned margin with a conformal floor |
| Predictor weak | fedavg 158 cycles vs ridge 162, 1-NN 176; 1-NN ties CNN near EOL | add discharge-curve (ΔQ(V)) features |
| H4 underpowered | SD of paired difference ≈ 0.17 | seeds from a power calculation |

## Data roles

- **Development (seen):** MIT–Stanford–TRI (Severson 2019) and HUST (Ma 2022), 201 cells.
  All v3 choices (features, planner variant, number of seeds) are made here.
- **Confirmation (unseen until the v3 pre-registration commit):**
  - Attia et al., Nature 578:397–402, 2020, validation batch 2019-01-24: 45 A123 LFP cells
    cycled to failure, 9 fast-charge protocols × 5 cells (data.matr.io, CC BY 4.0).
  - Zhu et al., Nature Commun. 13:2261, 2022 (Tongji): NCA, NCM and NCM+NCA 18650 cells at
    25–45 °C (Zenodo 10.5281/zenodo.6405084, CC BY 4.0). Different chemistry: the
    heterogeneity v2 lacked.
  Only cell counts, end-of-life reach and site sizes are inspected before the pre-registration
  (needed to define sites); no model is fitted and no RUL is predicted on them.
- In the confirmatory study every source is a federation member; primary outcomes are
  computed on Attia and Tongji test cells only. MIT/HUST test results are reported separately
  as development data.

## Changes

1. **Features.** Add three causal discharge-curve features per cycle: with Q_k(V) the
   discharged capacity (normalised by nominal capacity) as a function of voltage on a 50-point
   grid fixed by the cell's reference cycle (cycle 10, as in Severson 2019),
   ΔQ_k(V) = Q_k(V) − Q_10(V): log10 variance, minimum and mean. They use only cycles 10 and k.
   Kept if, on development data, they lower ridge and CNN RMSE (decided once, before
   confirmation).
2. **Planner: risk-floored cost tuning.** g = max(g_conformal, g_tuned). Failure is monotone
   in g, so P(failure) ≤ α keeps the conformal guarantee while the cost tuning keeps tuned's low
   regret. Compared with conformal (v2) and tuned (no guarantee).
3. **Heterogeneous federation.** Sites: MIT 6, HUST 3, Attia (protocol groups), Tongji
   (chemistry × temperature). Grouping agent unchanged; ARI against chemistry.
4. **Power.** Number of seeds chosen from v2's paired SDs for H4 (non-inferiority 0.05) and
   the grouping hypothesis, capped by compute.
5. Everything else frozen from v2 (CNN, budget E = 20 / P = 4, τ = 50, α = 0.10, c_f = 10).

## Development results (30 Nov 2026, MIT + HUST, v2 seeds 0–9 and splits)

`results_battery/dev_v3/features_comparison.csv`, `planner_v2runs*.csv`.

- Discharge-curve features: ridge improves (162 → 155.5 cycles, p = 0.001), 1-NN unchanged
  (176), FedAvg CNN does **not** improve (158 → 161, CI −4 to +10) and its regret gets worse
  (floored 0.50 → 0.62, p = 0.07). The pre-declared rule (keep only if ridge AND CNN improve)
  therefore **drops** them. With them, ridge beats the CNN (155.5 vs 161).
- Floored planner at c_f = 10: identical to tuned (tuned margin is always above conformal);
  regret 0.48 vs 0.85 conformal (mafl). Paired SD of mafl − learned_group ≈ 0.15.
- Confirmation data built (`build.py --v3`): 334 cells, 16 sites; Tongji 88 of 130 cells kept
  (record reaches 80 % of nominal, EOL ≥ 100).

## Hypotheses (drafted; frozen in PREREGISTRATION_v3.md)

- **P1** risk-floored planner has lower regret than conformal (confirmation cells).
- **P2** risk-floored planner keeps failure ≤ α in each confirmation source.
- **G1** learned grouping recovers chemistry (ARI > 0.5).
- **G2** on Tongji cells, learned grouping has lower regret than FedAvg.
- **M1** mafl has lower regret than FedAvg (v2's H1, retested).
- **M2** participation non-inferior to always-join, with upload savings.
- Sanity: CNN arms beat ridge and 1-NN on confirmation cells.
