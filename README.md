# fedmaint-battery

Code, analysis plan and results for the manuscript

> **Multi-agent federated learning for cost-aware maintenance of heterogeneous battery fleets
> in the Industrial Internet of Things: a confirmatory evaluation on held-out fleets**
> (under review; draft in [`paper_v3/main.pdf`](paper_v3/main.pdf)).

The study asks which decisions of a multi-agent federated maintenance system matter for the
cost of replacing battery cells across fleets owned by different organisations:

| Agent | Decision | Code |
|---|---|---|
| Operator agent (one per fleet) | join a training round or train alone | `battery/federated.py` |
| Orchestrator agent (aggregator) | which fleets learn together (clustering of model updates) | `battery/federated.py` |
| Maintenance agent (one per organisation) | when to replace a cell: conformal, cost-tuned or **risk-floored** margin | `battery/planner.py` |

Outcome: regret of the replacement decisions (fleet cost minus the cost of an oracle),
evaluated on cells never used during design.

## Analysis plan fixed before testing

The design, hypotheses and frozen analysis were committed **before** any confirmatory run:

| Commit | Content |
|---|---|
| `b8e451c` (29 Nov 2026, 15:42 CET) | [`PREREGISTRATION_v3.md`](PREREGISTRATION_v3.md), [`battery/analyze_v3.py`](battery/analyze_v3.py), [`battery/sanity_v3.py`](battery/sanity_v3.py), all study code and tests |
| `d319437` | Confirmatory results ([`results_battery/study_v3/`](results_battery/study_v3/)), exploratory analyses, manuscript |

The confirmatory runs started at 15:43 CET. The plan was not lodged with an external registry;
the commit history is the record. Analyses added after the results were seen are in
`battery/explore_v3*.py` and `results_battery/study_v3/exploratory/` and are labelled
exploratory in the paper. The earlier study on the development data alone is
[`PREREGISTRATION.md`](PREREGISTRATION.md) (commit `80b217d`, results `ec31170`).

## Main results

On 133 held-out cells (Attia et al. 2020 and Tongji, 20 seeds, risk-floored margin, failure
cost 10, lead time 50 cycles), from `results_battery/study_v3/hypotheses.json`:

| Hypothesis | Estimate [95% CI] | p (Holm) | Result |
|---|---|---|---|
| P1 risk-floored vs conformal margin | −0.040 [−0.074, −0.007] | 0.011 | supported |
| G1 orchestrator groups match labs (ARI > 0.5) | 0.545 [0.520, 0.570] | 0.002 | supported |
| G2 orchestrator vs FedAvg, Tongji cells | −0.265 [−0.378, −0.152] | <0.001 | supported |
| M1 all agents vs FedAvg | −0.177 [−0.303, −0.051] | 0.008 | supported |
| P2 failure rate ≤ 0.10 per source | Attia 0.008, Tongji 0.066 | – | met |
| M2 operator agent non-inferior (secondary) | +0.015 [−0.125, +0.154] | 0.30 | not shown |

In short: a calibrated replacement margin is essential; among calibrated systems, grouping
fleets matters most (a model shared across chemistries is about 2.4× less accurate); grouped
federation is not clearly better than training each fleet alone; the benefit of grouping
disappears at a 100-cycle lead time. See the manuscript for the full results and limitations.

## Data

The four datasets are public but large (about 13 GB) and are **not** redistributed here. Put
them under `data_battery/raw/` (git-ignored):

| Folder | Files | Source |
|---|---|---|
| `raw/severson/` | `2017-05-12_…`, `2017-06-30_…`, `2018-04-12_batchdata_updated_struct_errorcorrect.mat` | Severson et al., *Nature Energy* 4, 383–391 (2019); <https://data.matr.io/1/projects/5c48dd2bc625d700019f3204> |
| `raw/attia/` | `2019-01-24_batchdata_updated_struct_errorcorrect.mat` | Attia et al., *Nature* 578, 397–402 (2020); <https://data.matr.io/1/projects/5d80e633f405260001c0b60a> |
| `raw/hust/` | `our_data.zip` | Ma et al., *Energy Environ. Sci.* 15, 4083–4094 (2022); Mendeley Data, doi:10.17632/nsc7hnsg4s |
| `raw/tongji/` | `Dataset_1_NCA_battery.zip`, `Dataset_2_NCM_battery.zip`, `Dataset_3_NCM_NCA_battery.zip` | Zhu et al., *Nature Commun.* 13, 2261 (2022); Zenodo, doi:10.5281/zenodo.6405084 |

Cite the original publications when using the data. The HUST files are Python pickles; they
are read only through an allow-list unpickler (`battery/safe_pickle.py`).

## Reproducing the study

Python 3.13, CPU only. Run every script with `python -I` from the repository root.

```bash
pip install -r requirements-battery.txt
python -m pytest tests -q                       # 42 tests, synthetic data only
```

**1. Extract per-cycle features** (one file per source; several minutes each):

```bash
mkdir -p data_battery/interim_v3
python -I battery/extract.py severson data_battery/raw/severson/2017-05-12_batchdata_updated_struct_errorcorrect.mat data_battery/interim_v3/sev_b1.parquet
python -I battery/extract.py severson data_battery/raw/severson/2017-06-30_batchdata_updated_struct_errorcorrect.mat data_battery/interim_v3/sev_b2.parquet
python -I battery/extract.py severson data_battery/raw/severson/2018-04-12_batchdata_updated_struct_errorcorrect.mat data_battery/interim_v3/sev_b3.parquet
python -I battery/extract.py severson data_battery/raw/attia/2019-01-24_batchdata_updated_struct_errorcorrect.mat  data_battery/interim_v3/attia.parquet
python -I battery/extract.py hust     data_battery/raw/hust/our_data.zip                     data_battery/interim_v3/hust.parquet
python -I battery/extract.py tongji   data_battery/raw/tongji/Dataset_1_NCA_battery.zip      data_battery/interim_v3/tongji_nca.parquet
python -I battery/extract.py tongji   data_battery/raw/tongji/Dataset_2_NCM_battery.zip      data_battery/interim_v3/tongji_ncm.parquet
python -I battery/extract.py tongji   data_battery/raw/tongji/Dataset_3_NCM_NCA_battery.zip  data_battery/interim_v3/tongji_ncmnca.parquet
```

**2. Build cells, fleets and labels** (334 cells, 16 fleets, 306,147 cycles):

```bash
python -I battery/build.py --v3 data_battery/interim_v3 data_battery/processed_v3full
```

**3. Run the study** (650 runs, about 150 s each; shard with `--shard i n` to run in parallel):

```bash
python -I battery/study.py data_battery/processed_v3full data_battery/runs_v3 \
    --seeds 200 201 202 203 204 205 206 207 208 209 210 211 212 213 214 215 216 217 218 219 \
    --methods fedavg ifca known_group learned_group mafl
python -I battery/study.py data_battery/processed_v3full data_battery/runs_v3 \
    --seeds 200 201 202 203 204 205 206 207 208 209 \
    --methods local_only centralised participation_only
```

`learned_group` is the orchestrator agent, `participation_only` the operator agent and `mafl`
all agents; `known_group` groups fleets by their true laboratory.

**4. Frozen analysis and sanity check:**

```bash
python -I battery/analyze_v3.py data_battery/processed_v3full results_battery/study_v3 cnn=data_battery/runs_v3
python -I battery/sanity_v3.py data_battery/processed_v3full results_battery/study_v3/cnn 200 201 202 203 204 205 206 207 208 209 210 211 212 213 214 215 216 217 218 219
```

**5. Exploratory analyses and figures:**

```bash
python -I battery/explore_v3.py data_battery/processed_v3full data_battery/runs_v3 results_battery/study_v3/cnn results_battery/study_v3/exploratory
python -I battery/explore_v3_fleets.py results_battery/study_v3/cnn results_battery/study_v3/exploratory
python -I paper_v3/make_figures.py
```

Seeds, folds and inner splits are deterministic; results should match
`results_battery/study_v3/` up to floating-point differences between machines.

## Layout

```
battery/            study code: extraction, features, splits, model, agents, planner, analysis
tests/              unit and end-to-end tests (synthetic data)
PREREGISTRATION_v3.md   analysis plan of the confirmatory study
PREREGISTRATION.md      analysis plan of the earlier development-data study
results_battery/    analysis outputs (study_v3: confirmatory; dev_v3: development decisions)
paper_v3/           manuscript source, figures and figure script
redesign/           planning notes for the redesign
legacy/             README of the earlier MAFL-PdM code (src/, notebooks/, data/, tools/)
```

## Earlier code in this repository

`src/`, `notebooks/`, `data/`, `figures/`, `tools/` and `paper/` belong to an earlier
manuscript (MAFL-PdM v1) and are kept for the record; they are not used by the battery study.
Their description, including known problems, is in
[`legacy/README_v1_mafl_pdm.md`](legacy/README_v1_mafl_pdm.md); the third-party data they use
are described in [`DATA_NOTICE.md`](DATA_NOTICE.md).

## Licence

Code: MIT (see `LICENSE`). The datasets keep their own licences (CC BY 4.0 for Severson,
Attia and Tongji; see the Mendeley record for HUST).
