"""Scaling and windowing, applied only after the cell-level split.

A window ending at cycle k holds features of the L most recent recorded cycles <= k of ONE
cell; its target is RUL(k) = EOL - k. Scalers are fitted on training cells only.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from battery.features import DQ_FEATURES, FEATURES


def feature_cols(cycles):
    """v2 features, plus the v3 discharge-curve features when the processed data has them."""
    return FEATURES + [f for f in DQ_FEATURES if f in cycles.columns]


@dataclass
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, cycles: pd.DataFrame, train_cells):
        x = cycles.loc[cycles.cell.isin(train_cells), feature_cols(cycles)].to_numpy(float)
        assert len(x), "scaler fitted on no rows"
        return cls(x.mean(0), x.std(0) + 1e-8)

    def transform(self, x):
        return (np.asarray(x, float) - self.mean) / self.std


def make_windows(cycles, cell_ids, L, stride=1, scaler=None):
    """Returns X (n, L, F), y (n,), meta DataFrame [cell, cycle] of the window end."""
    xs, ys, metas = [], [], []
    cols = feature_cols(cycles)
    sub = cycles[cycles.cell.isin(cell_ids)].sort_values(["cell", "cycle"])
    for cell, g in sub.groupby("cell", sort=True):
        f = g[cols].to_numpy(float)
        if scaler is not None:
            f = scaler.transform(f)
        n = len(g)
        if n < L:
            continue
        ends = np.arange(L - 1, n, stride)
        idx = ends[:, None] - np.arange(L - 1, -1, -1)[None, :]
        xs.append(f[idx])
        ys.append(g.rul.to_numpy(float)[ends])
        metas.append(pd.DataFrame({"cell": cell, "cycle": g.cycle.to_numpy()[ends]}))
    if not xs:
        return np.zeros((0, L, len(cols))), np.zeros(0), pd.DataFrame(columns=["cell", "cycle"])
    return np.concatenate(xs), np.concatenate(ys), pd.concat(metas, ignore_index=True)


def site_datasets(cycles, split, L, train_stride=1, eval_stride=1, scaler_scope="site"):
    """Per-site train/cal/test windows.

    scaler_scope='site': each site scales with statistics of its own training cells
    (what a federated client can do). 'pooled': one scaler on all sites' training cells
    (centralised baseline only).
    """
    from battery.splits import cells_in
    pooled = Scaler.fit(cycles, cells_in(split, "train")) if scaler_scope == "pooled" else None
    out = {}
    for site, d in split.items():
        sc = pooled or Scaler.fit(cycles, d["train"])
        out[site] = dict(
            scaler=sc,
            train=make_windows(cycles, d["train"], L, train_stride, sc),
            cal=make_windows(cycles, d["cal"], L, eval_stride, sc),
            test=make_windows(cycles, d["test"], L, eval_stride, sc),
        )
    return out
