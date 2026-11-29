"""Replacement planner, margin selection, and fleet replacement cost.

Decision rule: after every cycle k the planner checks a cell; when yhat_k - m_site <= tau
(tau = lead time in cycles) a replacement is ordered and happens at t_r = k + tau.
For a cell with end of life T:
    cost = c_p + c_p * (T - t_r) / T   if t_r < T   (replacement + wasted share of life)
    cost = c_f                          otherwise    (failure in service)
with c_p = 1. The oracle orders at T - tau - 1, so its cost is 1 + 1/T.

The margin is m_site = g * Tbar_site, where Tbar_site is the site's mean end of life over
its TRAINING cells (known before deployment) and g is chosen on pooled calibration cells:

  conformal  cell-level conformal risk control. A cell is replaced in time iff
             g >= s_c := min_{k <= T - tau - 1} (yhat_k - tau) / Tbar_site.
             With n exchangeable calibration cells, g = the ceil((1 - alpha)(n + 1))-th
             smallest s_c gives P(failure of a new cell) <= alpha.
  tuned      g minimising mean cost on the same calibration cells (no guarantee)
  point      g = 0 (reference only)

Per-site calibration is impossible at alpha = 0.1 (needs >= 9 cells; sites have 3-5), so
scores are normalised by Tbar_site and pooled over the sites of the same LAB (MIT ~24,
HUST ~12 calibration cells per fold); the guarantee is then per lab, under exchangeability
of normalised scores within a lab. The tuned margin is chosen per lab on the same cells.
"""
import numpy as np
import pandas as pd


def simulate(score, cycles, T, tau):
    """First cycle with score <= tau triggers; returns replacement cycle (inf if never)."""
    hit = np.where(np.asarray(score) <= tau)[0]
    return np.inf if len(hit) == 0 else float(cycles[hit[0]] + tau)


def cell_cost(t_r, T, cf):
    return 1.0 + (T - t_r) / T if t_r < T else float(cf)


def fleet_cost(frame, score_col, tau, cf):
    """frame: rows = (cell, cycle, T, <score_col>) for every evaluated cycle."""
    out = []
    for cell, g in frame.sort_values(["cell", "cycle"]).groupby("cell"):
        T = g["T"].iloc[0]
        t_r = simulate(g[score_col].to_numpy(), g.cycle.to_numpy(), T, tau)
        out.append(dict(cell=cell, T=T, t_r=t_r, cost=cell_cost(t_r, T, cf),
                        oracle=1.0 + 1.0 / T, failed=bool(t_r >= T)))
    return pd.DataFrame(out)


def cell_scores(frame, tau, tbar):
    """s_c per calibration cell (normalised minimal margin that avoids failure).
    frame needs cell, site, cycle, T, yhat; tbar maps site -> mean training EOL."""
    s = {}
    for cell, g in frame.groupby("cell"):
        T = g["T"].iloc[0]
        ok = g[g.cycle <= T - tau - 1]
        if len(ok) == 0:          # never observable early enough: no margin can save it
            s[cell] = np.inf
            continue
        s[cell] = (ok.yhat.min() - tau) / tbar[g.site.iloc[0]]
    return pd.Series(s)


def conformal_g(scores, alpha):
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    r = int(np.ceil((1 - alpha) * (n + 1)))
    return np.inf if r > n else float(max(0.0, s[r - 1]))


def _costs_over_grid(frame, tau, cf, tbar, grid):
    """Mean cost over cells for every normalised margin g in grid (exact, vectorised)."""
    grid = np.asarray(grid, float)
    total, n = np.zeros(len(grid)), 0
    for _, g in frame.sort_values(["cell", "cycle"]).groupby("cell"):
        T, tb = g["T"].iloc[0], tbar[g.site.iloc[0]]
        run_min = np.minimum.accumulate(g.yhat.to_numpy())
        th = tau + grid * tb
        idx = np.searchsorted(-run_min, -th, side="left")    # first index with run_min <= th
        t_r = np.append(g.cycle.to_numpy(float), np.inf)[idx] + tau
        total += np.where(t_r < T, 1.0 + (T - t_r) / T, cf)
        n += 1
    return total / max(n, 1)


def tuned_g(frame, tau, cf, tbar, grid=np.arange(0, 0.6001, 0.0025)):
    c = _costs_over_grid(frame, tau, cf, tbar, grid)
    return float(np.asarray(grid)[np.argmin(c)])


def lab_of(site):
    return site.split("_")[0]


def conformal_by_lab(frame, tau, tbar, alpha):
    """Normalised conformal margin per lab: {site: g}. Pooling over the sites of one lab
    keeps the exchangeability assumption within a lab (pilot: pooling MIT and HUST
    together let HUST fail far above alpha when HUST models were worse)."""
    s = cell_scores(frame, tau, tbar)
    lab = frame.drop_duplicates("cell").set_index("cell").site.map(lab_of)
    g_lab = {l: conformal_g(s[lab[s.index] == l], alpha) for l in lab.unique()}
    return {site: g_lab[lab_of(site)] for site in tbar}


def tuned_by_lab(frame, tau, cf, tbar, grid=np.arange(0, 0.6001, 0.0025)):
    labs = frame.site.map(lab_of)
    g_lab = {l: tuned_g(frame[labs == l], tau, cf, tbar, grid) for l in labs.unique()}
    return {site: g_lab[lab_of(site)] for site in tbar}


def floored_by_lab(frame, tau, cf, tbar, alpha, grid=np.arange(0, 0.6001, 0.0025)):
    """v3 risk-floored cost tuning: g = max(g_conformal, g_tuned) per lab.
    A cell fails iff g < s_c, so failure can only fall as g rises: P(failure) <= alpha is kept
    from the conformal margin, and the cost tuning can only move g upwards from it."""
    gc = conformal_by_lab(frame, tau, tbar, alpha)
    gt = tuned_by_lab(frame, tau, cf, tbar, grid)
    return {s: max(gc[s], gt[s]) for s in tbar}


def apply_margin(frame, g, tbar):
    """Score column for the decision rule: yhat - g_site * Tbar_site (g scalar or {site: g})."""
    gs = frame.site.map(g) if isinstance(g, dict) else g
    return frame.yhat - gs * frame.site.map(tbar)
