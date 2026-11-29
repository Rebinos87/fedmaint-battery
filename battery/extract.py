"""Raw files -> one per-cycle table per source file (no stitching, no labels yet).

    python -I battery/extract.py severson <file.mat> <out.parquet>
    python -I battery/extract.py hust <our_data.zip> <out.parquet>
"""
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (python -I)

import numpy as np
import pandas as pd

from battery.features import NOMINAL_AH, QV_COLS, cycle_features, discharge_qv, grid

LFP_GRID = grid("lfp")
from battery.safe_pickle import safe_loads


def _mat_str(f, ref):
    a = f[ref][()].ravel()
    return "".join(chr(int(x)) for x in a)


def extract_severson(path, batch):
    import h5py
    rows, meta = [], []
    with h5py.File(path, "r") as f:
        b = f["batch"]
        n = b["summary"].shape[0]
        for ci in range(n):
            cell = f"b{batch}c{ci}"
            policy = _mat_str(f, b["policy_readable"][ci, 0])
            cl = f[b["cycle_life"][ci, 0]][()].ravel()
            meta.append(dict(cell=cell, source="severson", batch=batch, idx=ci, policy=policy,
                             official_cycle_life=float(cl[0]) if cl.size else np.nan))
            s = f[b["summary"][ci, 0]]
            qd = s["QDischarge"][()].ravel()
            cyc_no = s["cycle"][()].ravel()
            c = f[b["cycles"][ci, 0]]
            m = min(len(qd), c["I"].shape[0])
            for j in range(m):
                if not (0.5 < qd[j] < 1.3):
                    continue
                t = f[c["t"][j, 0]][()].ravel()
                i = f[c["I"][j, 0]][()].ravel() * NOMINAL_AH  # C-rate -> A
                v = f[c["V"][j, 0]][()].ravel()
                rows.append(dict(cell=cell, cycle=int(cyc_no[j]), **cycle_features(t, i, v, qd[j]),
                                 **dict(zip(QV_COLS, discharge_qv(t, i, v, NOMINAL_AH, LFP_GRID)))))
            print(cell, policy, len([r for r in rows if r["cell"] == cell]), flush=True)
    return pd.DataFrame(rows), pd.DataFrame(meta)


def _hust_protocol(df):
    """Discharge-stage currents (A) of one cycle, e.g. '5.5-1.1-1.1-2.2'."""
    d = df[df["Status"].str.startswith("Constant current discharge")]
    stages = d.groupby("Status", sort=True)["Current (mA)"].median() / -1000.0
    return "-".join(f"{x:.2g}" for x in stages.values)


def extract_hust(path):
    rows, meta = [], []
    z = zipfile.ZipFile(path)
    names = sorted(n for n in z.namelist() if n.endswith(".pkl"))
    for n in names:
        key = n.split("/")[-1][:-4]
        obj = safe_loads(z.read(n))[key]
        cell = f"h{key}"
        cycles = sorted(obj["dq"])
        rul = obj["rul"]
        proto = _hust_protocol(obj["data"][cycles[min(2, len(cycles) - 1)]])
        meta.append(dict(cell=cell, source="hust", batch=0, idx=key, policy=proto,
                         official_cycle_life=float(rul[cycles[0]] + cycles[0] - 1)))
        for k in cycles:
            d = obj["data"][k]
            t = d["Time (s)"].to_numpy(float) / 60.0
            i = d["Current (mA)"].to_numpy(float) / 1000.0
            v = d["Voltage (V)"].to_numpy(float)
            rows.append(dict(cell=cell, cycle=int(k),
                             **cycle_features(t, i, v, obj["dq"][k] / 1000.0),
                             **dict(zip(QV_COLS, discharge_qv(t, i, v, NOMINAL_AH, LFP_GRID)))))
        print(cell, proto, len(cycles), flush=True)
    return pd.DataFrame(rows), pd.DataFrame(meta)


TONGJI_NOMINAL_AH = 3.5   # NCA, NCM and NCM+NCA 18650 cells (Zhu et al. 2022)


def extract_tongji(path):
    """One zip of Zhu et al. 2022 (Zenodo 10.5281/zenodo.6405084). Each CSV = one cell, name
    CY<temp>-<charge C>_<discharge C>-#<n>; columns time/s, Ecell/V, <I>/mA, Q discharge/mA.h,
    cycle number. Charge current is positive."""
    chem = {"Dataset_1": "nca", "Dataset_2": "ncm", "Dataset_3": "ncmnca"}[os.path.basename(path)[:9]]
    vgrid = grid("nmc_nca")
    rows, meta = [], []
    z = zipfile.ZipFile(path)
    for n in sorted(x for x in z.namelist() if x.endswith(".csv")):
        name = os.path.basename(n)[:-4]
        cell = f"t{chem}_{name}"
        with z.open(n) as fh:
            d = pd.read_csv(fh, usecols=["time/s", "Ecell/V", "<I>/mA", "Q discharge/mA.h", "cycle number"])
        temp, rates = name[2:].split("-", 1)
        meta.append(dict(cell=cell, source="tongji", batch=0, idx=name, chem=chem,
                         policy=f"{temp}C_{rates.split('-#')[0]}", official_cycle_life=np.nan))
        for k, g in d.groupby("cycle number", sort=True):
            t = g["time/s"].to_numpy(float) / 60.0
            i = g["<I>/mA"].to_numpy(float) / 1000.0
            v = g["Ecell/V"].to_numpy(float)
            qd = float(g["Q discharge/mA.h"].max()) / 1000.0
            rows.append(dict(cell=cell, cycle=int(k), **cycle_features(t, i, v, qd),
                             **dict(zip(QV_COLS, discharge_qv(t, i, v, TONGJI_NOMINAL_AH, vgrid)))))
        print(cell, len(d), "rows", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(meta)


if __name__ == "__main__":
    kind, src, out = sys.argv[1:4]
    if kind == "severson":   # also the Attia 2020 validation batch (same struct format)
        batch = {"2017-05-12": 1, "2017-06-30": 2, "2018-04-12": 3, "2019-01-24": 9}[os.path.basename(src)[:10]]
        cyc, meta = extract_severson(src, batch)
    elif kind == "tongji":
        cyc, meta = extract_tongji(src)
    else:
        cyc, meta = extract_hust(src)
    cyc.to_parquet(out, index=False)
    meta.to_csv(out.replace(".parquet", "_meta.csv"), index=False)
    print("wrote", out, cyc.shape)
