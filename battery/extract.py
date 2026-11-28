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

from battery.features import NOMINAL_AH, cycle_features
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
                rows.append(dict(cell=cell, cycle=int(cyc_no[j]), **cycle_features(t, i, v, qd[j])))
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
                             **cycle_features(t, i, v, obj["dq"][k] / 1000.0)))
        print(cell, proto, len(cycles), flush=True)
    return pd.DataFrame(rows), pd.DataFrame(meta)


if __name__ == "__main__":
    kind, src, out = sys.argv[1:4]
    if kind == "severson":
        batch = {"2017-05-12": 1, "2017-06-30": 2, "2018-04-12": 3}[src.split("\\")[-1].split("/")[-1][:10]]
        cyc, meta = extract_severson(src, batch)
    else:
        cyc, meta = extract_hust(src)
    cyc.to_parquet(out, index=False)
    meta.to_csv(out.replace(".parquet", "_meta.csv"), index=False)
    print("wrote", out, cyc.shape)
