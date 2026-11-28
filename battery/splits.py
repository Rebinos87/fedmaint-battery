"""Cell-level folds, stratified by site. Splitting happens on CELLS, before any windowing.

Fold f of k: within every site, one k-th of the cells is test; of the rest, cal_frac
(at least 1 cell) is the conformal calibration set; the remainder trains.
Across the k folds every cell is tested exactly once.
"""
import zlib

import numpy as np


def site_seed(seed, site):
    return (seed * 1_000_003 + zlib.crc32(site.encode())) % (2 ** 32)


def make_fold(cells, fold, k=5, seed=0, cal_frac=0.2):
    """cells: DataFrame with columns cell, site. Returns {site: {train, cal, test}} of cell ids."""
    assert 0 <= fold < k
    out = {}
    for site, g in cells.groupby("site", sort=True):
        ids = np.array(sorted(g.cell))
        rng = np.random.default_rng(site_seed(seed, site))
        ids = ids[rng.permutation(len(ids))]
        chunks = np.array_split(ids, k)
        test = chunks[fold]
        rest = np.concatenate([c for i, c in enumerate(chunks) if i != fold])
        n_cal = max(1, int(round(cal_frac * len(rest))))
        out[site] = dict(train=sorted(rest[n_cal:]), cal=sorted(rest[:n_cal]), test=sorted(test))
    return out


def cells_in(split, part, sites=None):
    return sorted(c for s, d in split.items() if sites is None or s in sites for c in d[part])
