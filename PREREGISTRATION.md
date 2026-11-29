# MAFL-PdM v2 — pre-registration

Status: BINDING from the commit that adds this file (29 Nov 2026). No study run (seeds 0–9)
existed before this commit. Every later change goes under "Deviations", with its date and
reason. Code: `battery/`; frozen analysis: `battery/analyze.py`; tests:
`tests/` (all passing at commit).

## 1. Question

Can operator agents that decide whether to join each training round, which partners to
learn with, and when to replace each battery lower a fleet's replacement cost compared with
standard federated learning, at the same training budget?

## 2. Data (fixed before any result)

MIT–Stanford–TRI (Severson et al., Nature Energy 2019) and HUST (Ma et al., Energy Environ.
Sci. 2022), both A123 APR18650M1A LFP cells, CC BY 4.0. 201 cells (124 + 77) after stitching
five batch-1/2 cells and the Severson exclusions; end of life = the datasets' own
80 %-capacity cycle; RUL(k) = EOL − k. Nine sites (lab × stress), 18–27 cells each:
MIT batch × first-step charge C-rate (low/high), HUST mean discharge rate (tertiles).
Seven per-cycle features shared by both labs (`battery/features.py`). Pipeline and
exclusions: `battery/build.py`; leakage tests: `tests/test_battery_pipeline.py`.

The optional Tongji outsider sites were not downloaded, so the "outsider learns to stay out"
part of the original H4 is dropped (decided before any result).

## 3. Splits

Study seeds 0–9 × 5 cell-level folds stratified by site (`battery/splits.py`). Per site and
fold: test = one fifth of the cells; calibration = 20 % of the rest (≥ 1); of the remaining
training cells, 25 % (≥ 1) are the operator's own validation cells and the rest are fit cells.
Scalers are fitted on fit cells per site; windows (L = 30 cycles) are built after the split.
Each seed's five folds test every cell exactly once. Pilot seeds (100, 101) are disjoint from
the study seeds; the pilot never loaded a test cell.

## 4. Arms (all at the same budget)

E = 20 local epochs per site. Every arm with sharing spends 16 epochs in its shared phase
(8 rounds × 2 epochs) and then the same 4 epochs of local fine-tuning (lr 3e-4). Adam
lr 1e-3, batch 256, training stride 2, 1D CNN (`battery/model.py`), inputs scaled per site.

| Arm | Grouping | Participation |
|---|---|---|
| local_only | — (20 local epochs) | — |
| centralised | one model on pooled windows | — |
| fedavg | global | always |
| ifca | IFCA, K = 2 | always |
| known_group | by lab (MIT / HUST) | always |
| random_group | random, 2 groups | always |
| learned_group | learned (agent) | always |
| participation_only | global | agent |
| **mafl** (full system) | learned (agent) | agent |
| mafl_random_join | learned (agent) | random, p = 1/2 |

**Grouping agent.** Rounds 1–3 global. Then the sites' accumulated updates are clustered:
mean update removed, cosine distance, average linkage, k ∈ {2, 3, 4} by silhouette. The split
is kept only if the best silhouette is ≥ 0.25 (pure-noise updates give about 0.02). In
rounds 4–8 aggregation happens within groups.

**Participation agent.** Rounds 1–3 everyone joins. Then a site tracks, on its own
validation cells, the loss of the group model it receives each round. It joins (trains the
group model and uploads) while that loss is no worse than the previous round's; otherwise it
trains its own model without uploading. A site that sat out the last round fine-tunes its own
model; otherwise it fine-tunes the group model. Every site trains in every round, so the
budget is equal. The random arm uses the same mechanics with a coin flip.

**Planner agent** (`battery/planner.py`). After every cycle k, replace when
ŷ_k − g_lab·T̄_site ≤ τ; the replacement happens at k + τ. T̄_site is the mean end of life of
the site's fit cells. The conformal g is the ⌈(1 − α)(n + 1)⌉-th smallest cell score
s_c = min over k ≤ T − τ − 1 of (ŷ_k − τ)/T̄_site among the lab's calibration cells, which
gives P(failure) ≤ α under within-lab exchangeability. The tuned g minimises mean cost on
the same cells. Point prediction (g = 0) is a reference only. τ = 50 cycles, α = 0.10.

## 5. Outcome

Cost per cell with end of life T: 1 + (T − t_r)/T if t_r < T, else c_f (c_p = 1).
**Primary outcome:** regret = cost − oracle cost (1 + 1/T), averaged over all test cells of a
seed, with the conformal planner at c_f = 10. Also reported: c_f ∈ {5, 20}; failure rate per
lab; test RUL RMSE in cycles (overall, and for RUL ≤ 300); bytes uploaded; groups and ARI.

## 6. Hypotheses and tests (unit = study seed, n = 10, paired t)

| | Hypothesis | Test | In Holm family |
|---|---|---|---|
| H1 | mafl has lower regret than fedavg | one-sided, mean difference < 0 | yes |
| H2a | learned groups recover the lab grouping | mean ARI (learned_group) > 0.5, one-sided | yes |
| H2b | learned grouping helps where the known grouping helps | per lab, the 95 % CIs of (known − fedavg) and (learned − fedavg) fall in the same sign class (< 0, ∋ 0, > 0) in both labs | no (criterion) |
| H3a | the conformal planner keeps failures at or below α | mafl, each lab: mean failure rate ≤ 0.10 and one-sided 95 % upper bound ≤ 0.15 | no (criterion) |
| H3b | conformal and tuned margins differ in regret | mafl, two-sided | yes |
| H4 | participation saves uploads without raising regret | mafl − learned_group < 0.05 (non-inferiority, one-sided); bytes uploaded reported | yes |

Holm correction at 0.05 over H1, H2a, H3b and H4. A hypothesis is reported as supported or
not supported exactly as `battery/analyze.py` outputs, including when the result is null.
All arms are reported, per site and per lab.

**Sanity requirement.** On the same seeds and folds the CNN arms are compared with ridge and
1-NN (`battery/baselines.py`). If fedavg's test RMSE is not below ridge's, this is stated as
a limitation and the result is not suppressed.

## 7. What the pilot did and did not decide

Decided on pilot seeds, on validation and calibration cells only: E, P and local epochs; τ;
the switch from point-vs-conformal to tuned-vs-conformal for H3; cell-level, per-lab
calibration; fleet cost as primary outcome (`results_battery/pilot/PILOT_NOTES.md`).
Fixed a priori, not tuned: warm-up 3 rounds, silhouette threshold 0.25, k ≤ 4, IFCA K = 2,
random participation p = 1/2, ARI threshold 0.5, non-inferiority margin 0.05, failure bound 0.15.
The smoke test of the agent arms on pilot seeds checked that they run, not how well they
perform. It found one mechanical failure, which was fixed before this commit: the first
participation rule compared the freshly averaged group model with the site's own locally
trained model. The averaged model always lost that comparison, so no site joined after
warm-up (27 of 72 joins on both seeds), and participation_only and mafl gave identical
models. The rule was replaced by the validation-trend rule above, the one the original plan
described ("join a round or not from its own validation trend"). Its only check was that
sites now join some rounds and not others (52–55 of 72 joins for mafl). No threshold was
tuned. Also fixed during smoke-testing: updates are mean-centred before clustering, because
the update direction every site shares masked the lab structure (unit test
`test_learned_grouping_separates_opposite_labs`).

## 8. Compute

500 runs (10 arms × 10 seeds × 5 folds), about 80 s each on 4 CPU threads; run in shards
with `battery/study.py --shard i n`. Predictions are stored in `data_battery/runs`
(git-ignored); analysis outputs go in `results_battery/study/`.

## Deviations

(none yet)
