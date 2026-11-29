"""Interim per-file tables -> processed cell-level dataset.

    python -I battery/build.py <interim_dir> <processed_dir>

Steps
1. Stitch the five MIT-Stanford-TRI cells that were paused at the end of batch 1 and
   resumed in batch 2 (b1c0-2 -> b2c7-9, b1c3-4 -> b2c15-16). Pairing is checked by
   policy and by capacity continuity, not assumed.
2. Exclude cells, following Severson et al. 2019 (124 cells): batch-1 cells that never
   reached end of life (b1c8, b1c10, b1c12, b1c13, b1c22) and batch-3 cells with no end of
   life or noisy channels (b3c2, b3c23, b3c32, b3c37, b3c42, b3c43).
3. Label: end of life (EOL) is the dataset's own 80 %-capacity cycle (Severson
   'cycle_life'; HUST: last recorded cycle + 1, i.e. its 'rul' column). RUL(k) = EOL - k.
   Cycles at or after EOL are dropped.
4. Clean causally: implausible per-cycle values (logger glitches) become NaN and are
   forward-filled within the cell, so a cycle never sees a later cycle's data.
5. Sites (the known lab x stress grouping): MIT batch x charge-time half (6 sites),
   HUST discharge-stress tertile (3 sites).
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import numpy as np
import pandas as pd

from battery.features import DQ_FEATURES, EOL_AH, FEATURES, QV_COLS, dq_features

STITCH = {"b1c0": "b2c7", "b1c1": "b2c8", "b1c2": "b2c9", "b1c3": "b2c15", "b1c4": "b2c16"}
EXCLUDE = ["b1c8", "b1c10", "b1c12", "b1c13", "b1c22",
           "b3c2", "b3c23", "b3c32", "b3c37", "b3c42", "b3c43"]
SPIKE_AH = 0.03
VALID = {  # plausible range per feature; outside -> NaN -> forward fill
    "q_dis": (0.80, 1.30), "q_chg": (0.80, 1.35), "ce": (0.90, 1.05),
    "t_chg": (5.0, 90.0), "t_dis": (5.0, 60.0),
    "v_chg_mean": (3.2, 3.7), "v_dis_mean": (2.3, 3.4),
}


def first_step_c_rate(policy):
    """Initial charge C-rate from a policy string like '5.4C(40%)-3.6C'.

    Batches 2 and 3 all reach 80 % SOC in 10 min, so time-to-80 % cannot separate them;
    the first-step rate (plating stress) varies in every batch.
    """
    m = re.match(r"([\d.]+)C\((\d+)%\)-([\d.]+)C?$", policy.replace("-newstructure", ""))
    if not m:
        raise ValueError(f"cannot parse policy {policy!r}")
    return float(m.group(1))


def balanced_bins(values, k):
    """Split by thresholds on distinct values (ties stay together) into k groups whose
    sizes are as equal as possible. Returns group index 0..k-1 (0 = lowest stress)."""
    v = np.asarray(values, float)
    u = np.unique(v)
    best, best_cost = None, np.inf
    import itertools
    for thr in itertools.combinations(u[:-1], k - 1):
        g = np.searchsorted(np.array(thr), v, side="left")
        sizes = np.bincount(g, minlength=k)
        cost = sizes.max() - sizes.min()
        if cost < best_cost:
            best, best_cost = g, cost
    return best


def stitch(cyc, meta):
    meta = meta.set_index("cell")
    for a, b in STITCH.items():
        pa, pb = meta.at[a, "policy"], meta.at[b, "policy"]
        assert pa.endswith(pb.split(")", 1)[-1]) and pb.startswith("80%"), (a, b, pa, pb)
        ca, cb = cyc[cyc.cell == a], cyc[cyc.cell == b].copy()
        jump = abs(ca.q_dis.iloc[-10:].median() - cb.q_dis.iloc[:10].median())
        assert jump < 0.015, f"{a}->{b}: capacity jump {jump:.3f} Ah"
        off = int(ca.cycle.max())
        cb["cycle"] += off
        cb["cell"] = a
        cyc = pd.concat([cyc[cyc.cell != b], cb])
        meta.at[a, "official_cycle_life"] = off + meta.at[b, "official_cycle_life"]
        meta = meta.drop(index=b)
        print(f"stitched {b} onto {a}: offset {off}, jump {jump:.4f} Ah, "
              f"EOL {meta.at[a, 'official_cycle_life']:.0f}")
    return cyc, meta.reset_index()


def clean_causal(df, valid=None, spike_ah=None):
    valid = VALID if valid is None else valid
    spike_ah = SPIKE_AH if spike_ah is None else spike_ah
    df = df.sort_values(["cell", "cycle"]).copy()
    n_bad = 0
    for f, (lo, hi) in valid.items():
        bad = ~df[f].between(lo, hi)
        n_bad += int(bad.sum())
        df.loc[bad, f] = np.nan
    # one-cycle capacity dips (logger glitches, e.g. 1.024 -> 0.918 -> 1.021 Ah): compare
    # with the median of the PREVIOUS 5 raw cycles only; real fade is far below 0.03 Ah/cycle
    for f in ("q_dis", "q_chg"):
        past = df.groupby("cell")[f].transform(lambda x: x.shift(1).rolling(5, min_periods=3).median())
        spike = (df[f] - past).abs() > spike_ah
        n_bad += int(spike.sum())
        df.loc[spike, f] = np.nan
        if f == "q_dis":  # a glitched cycle's discharge curve is glitched too
            df.loc[spike, [d for d in DQ_FEATURES if d in df]] = np.nan
    df["ce"] = df.q_dis / df.q_chg
    df.loc[~df.ce.between(*valid["ce"]), "ce"] = np.nan
    cols = FEATURES + [d for d in DQ_FEATURES if d in df]
    df[cols] = df.groupby("cell")[cols].ffill()
    df = df.dropna(subset=cols)  # leading NaNs (no past value) are dropped
    print(f"cleaned {n_bad} implausible values (forward-filled within cell)")
    return df


def assign_sites(cells):
    cells = cells.copy()
    sev = cells.source == "severson"
    cells.loc[sev, "stress"] = cells.loc[sev, "policy"].map(first_step_c_rate)
    # HUST policy = three discharge-stage currents (A) + fixed 2.2 A tail
    hu = cells.source == "hust"
    cells.loc[hu, "stress"] = cells.loc[hu, "policy"].map(
        lambda p: float(np.mean([float(x) for x in p.split("-")[:3]])))
    cells["site"] = ""
    for b in (1, 2, 3):
        m = sev & (cells.batch == b)
        g = balanced_bins(cells.loc[m, "stress"], 2)
        cells.loc[m, "site"] = [f"mit_b{b}_{'low' if x == 0 else 'high'}" for x in g]
    g = balanced_bins(cells.loc[hu, "stress"], 3)
    cells.loc[hu, "site"] = [f"hust_{['low', 'mid', 'high'][x]}" for x in g]
    return cells


def main(interim, out):
    names = ["sev_b1", "sev_b2", "sev_b3", "hust"]
    cyc = pd.concat([pd.read_parquet(f"{interim}/{n}.parquet") for n in names], ignore_index=True)
    meta = pd.concat([pd.read_csv(f"{interim}/{n}_meta.csv") for n in names], ignore_index=True)

    cyc, meta = stitch(cyc, meta)
    meta = meta[~meta.cell.isin(EXCLUDE)]
    cyc = cyc[cyc.cell.isin(meta.cell)]

    hust = meta.source == "hust"
    meta.loc[hust, "eol"] = meta.loc[hust, "official_cycle_life"] + 1  # rul(k) = n - k + 1
    meta.loc[~hust, "eol"] = meta.loc[~hust, "official_cycle_life"]
    assert meta.eol.notna().all()

    cyc = cyc.merge(meta[["cell", "eol"]], on="cell")
    cyc = cyc[cyc.cycle < cyc.eol]
    if set(QV_COLS) <= set(cyc.columns):  # v3: discharge-curve features, after stitching
        cyc = cyc.sort_values(["cell", "cycle"]).reset_index(drop=True)
        cyc[DQ_FEATURES] = dq_features(cyc[QV_COLS].to_numpy(), cyc.cell.to_numpy(), cyc.cycle.to_numpy())
        cyc = cyc.drop(columns=QV_COLS)
    cyc = clean_causal(cyc)
    cyc["rul"] = (cyc.eol - cyc.cycle).astype(int)

    # sanity: capacity near the end of each record is close to the 80 % threshold
    tail = cyc.groupby("cell").q_dis.apply(lambda x: x.iloc[-10:].median())
    far = tail[(tail - EOL_AH).abs() > 0.02]
    assert far.empty, f"cells whose record does not end near EOL: {far.to_dict()}"

    cells = assign_sites(meta)
    cells["n_cycles"] = cells.cell.map(cyc.groupby("cell").size())
    cyc = cyc.merge(cells[["cell", "site", "source"]], on="cell")
    os.makedirs(out, exist_ok=True)
    feats = FEATURES + [d for d in DQ_FEATURES if d in cyc]
    cyc[["cell", "site", "source", "cycle", *feats, "eol", "rul"]].to_parquet(
        f"{out}/cycles.parquet", index=False)
    cells.drop(columns=["official_cycle_life"]).to_csv(f"{out}/cells.csv", index=False)
    print(f"{len(cells)} cells, {len(cyc)} cycles")
    print(cells.groupby("site").agg(cells=("cell", "size"), eol_min=("eol", "min"),
                                    eol_med=("eol", "median"), eol_max=("eol", "max"),
                                    stress_min=("stress", "min"), stress_max=("stress", "max")).round(1))


# --- v3: confirmatory sources ---------------------------------------------------------------
# Attia et al. 2020 validation batch (same lab, cell and cycler as Severson 2019): site name
# 'mit_b9_*', so its cells are calibrated with the MIT lab. EOL = its official cycle life.
# Tongji (Zhu et al. 2022): EOL = first cycle whose 5-cycle rolling median capacity is below
# 80 % of nominal (NCA, NCM 3.5 Ah; NCM+NCA 2.5 Ah). Cells whose record stops before that, or
# whose EOL is < MIN_EOL cycles (no room for a 30-cycle window and a 50-cycle lead time), are
# excluded. Sites: chemistry x temperature (25 C vs >= 35 C).
TONGJI_NOMINAL = {"nca": 3.5, "ncm": 3.5, "ncmnca": 2.5}
MIN_EOL = 100


def valid_ranges(q_nom, chem):
    """Physical plausibility ranges; capacities scale with the nominal capacity."""
    if chem == "lfp":
        return VALID
    return {"q_dis": (0.6 * q_nom, 1.1 * q_nom), "q_chg": (0.6 * q_nom, 1.15 * q_nom), "ce": (0.90, 1.05),
            "t_chg": (5.0, 900.0), "t_dis": (5.0, 400.0),
            "v_chg_mean": (3.4, 4.25), "v_dis_mean": (2.9, 4.0)}


def clean_causal_v3(df, chem_of_cell, nominal_of_cell):
    """clean_causal per (chemistry, nominal capacity) with matching ranges; the spike
    threshold scales with nominal capacity (0.03 Ah for the 1.1 Ah LFP cell)."""
    key = df.cell.map(lambda c: (chem_of_cell[c], float(nominal_of_cell[c])))
    out = []
    for (chem, qn), idx in df.groupby(key).groups.items():
        out.append(clean_causal(df.loc[idx], valid_ranges(qn, chem), SPIKE_AH * qn / 1.1))
    return pd.concat(out, ignore_index=True)

def tongji_eol(cyc, q_nom):
    eol = {}
    for cell, g in cyc.sort_values(["cell", "cycle"]).groupby("cell"):
        med = g.q_dis.rolling(5, min_periods=5).median().to_numpy()
        hit = np.where(med < 0.8 * q_nom[cell])[0]
        eol[cell] = float(g.cycle.iloc[hit[0]]) if len(hit) else np.nan
    return pd.Series(eol)


def attia_cc1(policy):
    return float(policy.split("-")[0])


def main_v3(interim, out):
    """MIT + HUST (as in main) plus Attia and Tongji; also writes source/chem per cell."""
    dev = ["sev_b1", "sev_b2", "sev_b3", "hust"]
    tj = ["tongji_nca", "tongji_ncm", "tongji_ncmnca"]
    load = lambda ns: (pd.concat([pd.read_parquet(f"{interim}/{n}.parquet") for n in ns], ignore_index=True),
                       pd.concat([pd.read_csv(f"{interim}/{n}_meta.csv") for n in ns], ignore_index=True))
    cyc_d, meta_d = load(dev)
    cyc_d, meta_d = stitch(cyc_d, meta_d)
    meta_d = meta_d[~meta_d.cell.isin(EXCLUDE)]
    hust = meta_d.source == "hust"
    meta_d.loc[hust, "eol"] = meta_d.loc[hust, "official_cycle_life"] + 1
    meta_d.loc[~hust, "eol"] = meta_d.loc[~hust, "official_cycle_life"]
    meta_d["chem"], meta_d["q_nom"] = "lfp", 1.1

    cyc_a, meta_a = load(["attia"])
    meta_a["source"], meta_a["eol"], meta_a["chem"], meta_a["q_nom"] = "attia", meta_a.official_cycle_life, "lfp", 1.1

    cyc_t, meta_t = load(tj)
    meta_t["q_nom"] = meta_t.chem.map(TONGJI_NOMINAL)
    meta_t["eol"] = meta_t.cell.map(tongji_eol(cyc_t, meta_t.set_index("cell").q_nom))
    drop_t = meta_t[meta_t.eol.isna() | (meta_t.eol < MIN_EOL)]
    print(f"tongji: {len(meta_t)} cells, excluded {len(drop_t)} (no EOL in record or EOL < {MIN_EOL})")
    meta_t = meta_t.drop(index=drop_t.index)

    meta = pd.concat([meta_d, meta_a, meta_t], ignore_index=True)
    cyc = pd.concat([cyc_d, cyc_a, cyc_t], ignore_index=True)
    cyc = cyc[cyc.cell.isin(meta.cell)].merge(meta[["cell", "eol"]], on="cell")
    cyc = cyc[cyc.cycle < cyc.eol]
    cyc = cyc.sort_values(["cell", "cycle"]).reset_index(drop=True)
    cyc[DQ_FEATURES] = dq_features(cyc[QV_COLS].to_numpy(), cyc.cell.to_numpy(), cyc.cycle.to_numpy())
    cyc = cyc.drop(columns=QV_COLS)
    m = meta.set_index("cell")
    cyc = clean_causal_v3(cyc, m.chem, m.q_nom)
    cyc["rul"] = (cyc.eol - cyc.cycle).astype(int)

    tail = cyc.groupby("cell").q_dis.apply(lambda x: x.iloc[-10:].median()) / cyc.groupby("cell").cell.first().map(m.q_nom)
    far = tail[(tail - 0.8).abs() > 0.03]
    assert far.empty, f"cells whose record does not end near 80 % of nominal: {far.round(3).to_dict()}"

    cells = assign_sites(meta[meta.source.isin(["severson", "hust"])])
    a = meta[meta.source == "attia"].copy()
    a["stress"] = a.policy.map(attia_cc1)
    a["site"] = [f"mit_b9_{'low' if x == 0 else 'high'}" for x in balanced_bins(a.stress, 2)]
    t = meta[meta.source == "tongji"].copy()
    t["stress"] = t.policy.str.slice(0, 2).astype(float)            # temperature, C
    t["site"] = "tongji_" + t.chem + np.where(t.stress >= 35, "_warm", "_25")
    t.loc[t.chem == "ncmnca", "site"] = "tongji_ncmnca"            # all at 25 C
    cells = pd.concat([cells, a, t], ignore_index=True)
    cells["role"] = np.where(cells.source.isin(["attia", "tongji"]), "confirm", "dev")
    cells["n_cycles"] = cells.cell.map(cyc.groupby("cell").size())
    cyc = cyc.merge(cells[["cell", "site", "source"]], on="cell")
    feats = FEATURES + DQ_FEATURES
    os.makedirs(out, exist_ok=True)
    cyc[["cell", "site", "source", "cycle", *feats, "eol", "rul"]].to_parquet(f"{out}/cycles.parquet", index=False)
    cells.drop(columns=["official_cycle_life"]).to_csv(f"{out}/cells.csv", index=False)
    print(f"{len(cells)} cells, {len(cyc)} cycles")
    print(cells.groupby(["role", "site"]).agg(cells=("cell", "size"), eol_min=("eol", "min"),
                                              eol_med=("eol", "median"), eol_max=("eol", "max")).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "--v3":
        main_v3(*sys.argv[2:4])
    else:
        main(*sys.argv[1:3])
