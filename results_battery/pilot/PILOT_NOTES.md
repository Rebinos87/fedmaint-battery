# Pilot notes (29 Nov 2026), pre-registration stage

Pilot seeds 100 and 101, fold 0 only. Models train on the fit cells; budget choice,
conformal calibration and margin tuning use the validation cells; planner cost is measured
on the fold's calibration cells (36 cells per seed). Test cells were removed before
loading (asserted). Full tables: `pilot_report.txt`; per-run predictions: `s*.parquet`.

## Budget (validation RUL RMSE in cycles, site mean, mean of 2 seeds)

| Method | E=12 | E=20 | E=40 | E=80 |
|---|---|---|---|---|
| Local only | 149 | 158 | 161 | 167 |
| Centralised + fine-tune | 180 | 193 | 202 | 189 |
| FedAvg e=2 + fine-tune | 138 | 136 | 146 | 152 |

More epochs never helped. Local only is best on MIT sites (88 vs 104 for FedAvg) and worst
on HUST (290 vs 202), so the sites differ in whether sharing helps. That is the premise of
the partner-grouping agent.

## Planner (lead time 50 cycles, c_f/c_p = 10; regret = cost − oracle per cell, failures)

Final planner: cell-level conformal margin and cost-tuned margin, both calibrated per lab on
the pooled validation cells (see PLAN.md §5).

| Method, E=20 | Point prediction | Tuned margin | Conformal margin |
|---|---|---|---|
| Local only | 5.82 (65 %) | 0.23 (2 %) | 0.37 (3 %) |
| Centralised | 4.54 (50 %) | 0.23 (2 %) | 0.36 (3 %) |
| FedAvg e=2 | 5.13 (56 %) | 0.25 (2 %) | 0.25 (2 %) |

## Findings that change the plan

1. Replacing on the point prediction fails about half the cells under every method. A
   comparison of conformal vs point is a strawman. H3 now compares conformal with a margin
   tuned on the same calibration cells, and in the pilot they are close.
2. The first conformal version (window-level, Mondrian bins on predicted RUL, per site)
   covered 0.79–0.87 instead of 0.90: windows within a cell are strongly correlated, and a
   site has only 3–5 calibration cells. The replacement is a cell-level score (the smallest
   normalised margin that would have replaced the cell in time), which bounds the failure
   probability directly. Pooling both labs still let HUST fail at 46–58 % under local-only
   models, so the margin is calibrated per lab. Per-lab failure is then mostly ≤ 10 %; one
   HUST failure is 8 % here, because a seed has 12 HUST plan cells.
3. Overall RMSE does not rank methods the way replacement cost does (centralised has the
   worst RMSE and the lowest cost). RMSE is dominated by early-life windows, but decisions
   are made near end of life. Fleet cost should be primary; RMSE should be secondary
   (overall, and for RUL ≤ 300).
4. The pilot has 36 planner cells per seed, so one failure is about 3 %. The study's
   5 folds × 10 seeds are needed.

## Frozen settings (adopted 29 Nov 2026)

E = 20 local epochs (P = 4 fine-tuning, FedAvg 8 rounds × 2), window L = 30, training
stride 2, Adam lr 1e-3 / fine-tune 3e-4, batch 256; lead time τ = 50 cycles; c_f/c_p = 10
primary, 5 and 20 reported; α = 0.1.
