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
python src/mafl_pdm.py
```

One command, no arguments, no downloads — the datasets are in `data/`. Roughly
40 minutes on a laptop CPU. Everything is seeded (`SEED = 42`).

Outputs:

| Path | Contents |
|---|---|
| `results/run_seed42.log` | Full console log of the reference run |
| `results/paper_vs_run.md` | Reported paper values against that run |
| `figures/*.png` | Scatter plots and the comparison chart |

`src/mafl_pdm.py` is generated from `notebooks/MAFL_PdM_Fixed.ipynb` by
`tools/nb2py.py`, which changes only the data path, the figure output paths, and
the matplotlib backend. Regenerate with:

```bash
python tools/nb2py.py notebooks/MAFL_PdM_Fixed.ipynb src/mafl_pdm.py
```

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

## Known discrepancies with the submitted manuscript

`results/paper_vs_run.md` compares every reported number against this run.
In short: the headline table (Table 2) and the per-dataset table (Table 3)
reproduce closely, but **Table 4's per-factory rows and the reported dataset
sizes do not**, and the paper's "beats centralised" claim does not survive
re-running. Read that file before citing any number from the manuscript.

## Licensing

The code has **no licence yet** — pending agreement between the three authors.
Until one is added, all rights are reserved and the code may not be reused.

The datasets keep their own terms and are *not* covered by any licence this
repository adopts: `measures.csv` is CC BY-NC (attribution, non-commercial);
`predictive-maintenance-dataset.csv` is listed on Zenodo only as "Other (open)",
which is not a standard licence — confirm the terms with the depositors before
redistributing this repository publicly.
