# MAFL-PdM

Reference implementation for **"MAFL-PdM: A Multi-Agent Federated Learning Framework
for Privacy-Preserving Predictive Maintenance Across Heterogeneous Industrial IoT
Sites"** (Saleh, Alamerew, Villányi).

Four Factory Agents train an LSTM + temporal-attention RUL model under a
clustering-driven federated orchestrator (CMFL-PdM) with per-factory differential
privacy budgets, followed by post-federation personalisation. Five baselines
(centralised, FedAvg, FedProx, static DP-FedAvg, local-only) run on identical
splits and thresholds.

## Reproducing the results

```bash
pip install -r requirements.txt
python tools/run_all_seeds.py
```

No arguments, no downloads — the datasets are in `data/`. Five seeds, roughly
20 minutes each on a laptop CPU. A single run is `python src/mafl_pdm.py`
(seed 42; override with `MAFL_SEED`). Aggregate with:

```bash
python tools/aggregate.py     # writes results/aggregate.md
```

Outputs:

| Path | Contents |
|---|---|
| `results/run_seed<N>.log` | Full console log per seed |
| `results/metrics_seed<N>.json` | Machine-readable metrics per seed |
| `results/aggregate.md` | Mean ± std over seeds, plus the paired Wilcoxon test |
| `results/as_submitted/` | Results under the original clamped-loss formulation |
| `figures/*.png` | Scatter plots and the comparison chart |

`src/mafl_pdm.py` is generated from `notebooks/MAFL_PdM_Fixed.ipynb` by
`tools/nb2py.py`. Regenerate with:

```bash
python tools/nb2py.py notebooks/MAFL_PdM_Fixed.ipynb src/mafl_pdm.py
```

### Environment switches

| Variable | Default | Effect |
|---|---|---|
| `MAFL_SEED` | `42` | Random seed |
| `MAFL_DATA_DIR` | `./data` | Dataset location |
| `MAFL_CLAMP_IN_LOSS` | `1` | `1` reproduces the original clamped-loss training; `0` is the corrected path used for all reported results (see below) |
| `MAFL_ABLATE_PERS` | `0` | Skip post-federation personalisation |
| `MAFL_ABLATE_CLUSTER` | `0` | Aggregate all updates uniformly (no CMFL-PdM) |
| `MAFL_ABLATE_LOSSW` | `0` | Disable failure-sensitive loss weighting |

Ablations: `python tools/run_ablations.py` (3 configurations × 5 seeds).

## A training-stability bug worth knowing about

The original implementation clamped predictions to `[0,1]` *inside the training
loss*. `torch.clamp` has **exactly zero gradient outside its range**, so any
model whose raw output drifted below zero for every sample stopped receiving
gradient and could never recover — it converged to a constant prediction, giving
RMSE ≈ 0.46 (worse than predicting the mean), recall exactly 1.0, and precision
at the base rate.

This is a silent failure: the run completes, the loss curve looks plausible, and
the metrics are finite. Under that formulation **2 of 5 seeds produced at least
one collapsed model**, and on one seed the proposed method and the centralised
baseline collapsed to numerically identical values.

Leaving the raw linear output in the loss and clamping only at evaluation — which
is what the manuscript's Table 1 describes — removes the failure mode entirely.
All reported results use `MAFL_CLAMP_IN_LOSS=0`. Set it to `1` to reproduce the
collapse; `results/as_submitted/` holds those runs.

## Datasets

Both are third-party datasets redistributed here for reproducibility. **Cite the
original sources, not this repository.**

### `data/predictive-maintenance-dataset.csv` — Factories 0–2

Elevator door IoT sensor data from Huawei Munich Research Center: door
ball-bearing revolutions, ambient humidity (%), and vibration (dB), sampled at
4 Hz during high-peak and evening elevator usage (16:30–23:30). 112,001 rows,
semicolon-delimited.

> Axenie, C. and Bortoli, S. *Predictive maintenance dataset.* Zenodo, 2020.
> https://doi.org/10.5281/zenodo.3653909

Also mirrored at [omlstreaming/grc-datasets-pred-maintenance](https://github.com/omlstreaming/grc-datasets-pred-maintenance)
and on [Kaggle](https://www.kaggle.com/datasets/shivamb/elevator-predictive-maintenance-dataset).
Zenodo records the licence only as "Other (open)" — see *Licensing* below.

### `data/measures.csv` — Factory 3

Real-world IIoT time series for predictive maintenance of metalworking fluids
(cutting fluid analysis, SmarTaladrine project): pH, conductivity (µS/cm),
concentration (Brix %), and temperature (°C) at 5-minute intervals. 30,331 rows,
comma-delimited.

> Cambra, C., Movilla, F., de Miguel, F., Urda, D., Velasco, N. and Herrero, Á.
> *A real-world IIoT dataset for predictive maintenance of metalworking fluids.*
> Data in Brief, 2025. https://doi.org/10.71486/w044-c137
>
> Data: Institutional Repository of the University of Burgos,
> https://hdl.handle.net/10259/10492 — **licensed CC BY-NC**.

### RUL labels are synthetic

Neither dataset ships run-to-failure labels. Both are given synthetic RUL targets
from an exponential decay curve, `RUL(t) = exp(-1.6 t/n)` plus Gaussian noise
(σ = 0.02), min–max normalised per factory. Results are therefore **relative
comparisons of federated training strategies, not deployment benchmarks** — see
the manuscript's limitations section.

## Layout

```
data/        the two CSVs
src/         mafl_pdm.py — the experiment (generated)
notebooks/   MAFL_PdM_Fixed.ipynb — the original notebook
tools/       nb2py.py — notebook → script converter
results/     reference run log and the paper-vs-run comparison
figures/     generated plots
```

## Relationship to the manuscript

`results/paper_vs_run.md` records the audit of the originally submitted numbers
against this code. The manuscript has since been revised so that every reported
value comes from `results/aggregate.md`. The substantive corrections were:

- Results are now means ± standard deviation over five seeds, not a single run.
- Dataset sizes corrected to 40,000 train / 28,452 test (the submitted 47,968 /
  30,444 are unreachable under a 10,000-per-factory cap across four factories).
- The failure threshold is derived from the training split and so varies with the
  seed (τ = 0.1538 ± 0.0035); it is not a fixed 0.1517.
- The per-factory table was wrong. Factory 2 scores F1 0.690 ± 0.033, not 0.806,
  and is weaker than the cross-domain Factory 3.
- MAFL-PdM and centralised training are **tied** on F1; the win is on RMSE
  (5/5 seeds, one-sided Wilcoxon p = 0.031).
- Local-only training is the strongest configuration measured and is now
  reported as such.

## Licensing

Code: MIT (see `LICENSE`).

The datasets keep their own terms and are **not** covered by that licence:
`measures.csv` is CC BY-NC (attribution, non-commercial); Zenodo records
`predictive-maintenance-dataset.csv` only as "Other (open)", which is not a
standard licence. Confirm the terms with the depositors before making this
repository public or redistributing the data.
