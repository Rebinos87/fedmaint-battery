"""Per-cycle features that both labs' raw data support (current, voltage, time only).

Temperature and internal resistance exist only in the MIT-Stanford-TRI data, so they
are not used: every site must expose the same feature vector.
"""
import numpy as np

NOMINAL_AH = 1.1          # A123 APR18650M1A
EOL_AH = 0.8 * NOMINAL_AH  # end of life = 80 % of nominal capacity

FEATURES = [
    "q_dis",       # discharge capacity, Ah (lab-reported)
    "q_chg",       # charge throughput, Ah (integrated current)
    "ce",          # coulombic efficiency q_dis / q_chg
    "t_chg",       # time under charge current, min
    "t_dis",       # time under discharge current, min
    "v_chg_mean",  # time-weighted mean voltage while charging, V
    "v_dis_mean",  # time-weighted mean voltage while discharging, V
]


def cycle_features(t_min, i_amp, v, q_dis_ah, i_thr=0.02):
    """t_min: time in minutes; i_amp: current in A (charge > 0); v: voltage in V."""
    t = np.asarray(t_min, float)
    i = np.asarray(i_amp, float)
    v = np.asarray(v, float)
    n = min(len(t), len(i), len(v))
    nan = dict.fromkeys(FEATURES, np.nan)
    if n < 5:
        return nan
    t, i, v = t[:n], i[:n], v[:n]
    dt = np.clip(np.diff(t), 0.0, 5.0)  # drop logger gaps / time resets
    im, vm = 0.5 * (i[1:] + i[:-1]), 0.5 * (v[1:] + v[:-1])
    ch, dis = im > i_thr, im < -i_thr
    t_chg, t_dis = dt[ch].sum(), dt[dis].sum()
    q_chg = (im[ch] * dt[ch]).sum() / 60.0
    out = dict(
        q_dis=float(q_dis_ah),
        q_chg=float(q_chg),
        ce=float(q_dis_ah / q_chg) if q_chg > 0.1 else np.nan,
        t_chg=float(t_chg),
        t_dis=float(t_dis),
        v_chg_mean=float((vm[ch] * dt[ch]).sum() / t_chg) if t_chg > 0 else np.nan,
        v_dis_mean=float((vm[dis] * dt[dis]).sum() / t_dis) if t_dis > 0 else np.nan,
    )
    return out


# --- discharge-curve features (v3) -------------------------------------------------------
# Q(V): discharged capacity, normalised by nominal capacity, as a function of voltage, on a
# fixed grid per chemistry set from the manufacturer's voltage window (not from data).
N_GRID = 50
V_GRID = {"lfp": (2.05, 3.50),        # A123 APR18650M1A window 2.0-3.6 V
          "nmc_nca": (2.75, 4.10)}    # Tongji NCA / NCM 18650, discharge window ~2.65-4.2 V
REF_CYCLE = 10          # Severson et al. 2019 use Q_100(V) - Q_10(V)
DQ_FEATURES = ["dq_logvar", "dq_min", "dq_mean"]
QV_COLS = [f"qv{j}" for j in range(N_GRID)]


def grid(chem):
    lo, hi = V_GRID[chem]
    return np.linspace(lo, hi, N_GRID)


def discharge_qv(t_min, i_amp, v, q_nom, vgrid, i_thr=0.02):
    """Normalised discharged capacity at each voltage of `vgrid` during one cycle's discharge.
    NaN if the cycle has no usable discharge."""
    t = np.asarray(t_min, float)
    i = np.asarray(i_amp, float)
    v = np.asarray(v, float)
    n = min(len(t), len(i), len(v))
    t, i, v = t[:n], i[:n], v[:n]
    out = np.full(len(vgrid), np.nan)
    if n < 5:
        return out
    dt = np.clip(np.diff(t), 0.0, 5.0)
    im = 0.5 * (i[1:] + i[:-1])
    dis = im < -i_thr
    if dis.sum() < 10:
        return out
    q = np.cumsum(-im[dis] * dt[dis]) / 60.0 / q_nom
    vd = np.minimum.accumulate(v[1:][dis])          # voltage falls during discharge
    # np.interp needs increasing x: use -V; outside the measured range Q is clamped
    return np.interp(-vgrid, -vd, q)


def dq_features(qv, cell_ids, cycles):
    """qv: (n, N_GRID) array of Q(V) per row; rows of one cell sorted by cycle.
    Returns (n, 3) with the reference curve = first cycle >= REF_CYCLE with a valid curve.
    Rows before the reference cycle get NaN (no future data is used)."""
    qv = np.asarray(qv, float)
    out = np.full((len(qv), 3), np.nan)
    cell_ids, cycles = np.asarray(cell_ids), np.asarray(cycles)
    for c in np.unique(cell_ids):
        idx = np.where(cell_ids == c)[0]
        idx = idx[np.argsort(cycles[idx], kind="stable")]
        ok = (cycles[idx] >= REF_CYCLE) & np.isfinite(qv[idx]).all(1)
        if not ok.any():
            continue
        r = idx[np.argmax(ok)]
        d = qv[idx] - qv[r]
        after = cycles[idx] >= cycles[r]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[idx[after], 0] = np.log10(np.var(d[after], axis=1) + 1e-10)
        out[idx[after], 1] = d[after].min(1)
        out[idx[after], 2] = d[after].mean(1)
    return out


def end_of_life(cycles, q_dis, win=5):
    """First cycle whose rolling-median capacity is below EOL_AH; None if never reached."""
    q = np.asarray(q_dis, float)
    if len(q) < win:
        return None
    med = np.array([np.nanmedian(q[max(0, k - win + 1):k + 1]) for k in range(len(q))])
    below = np.where(med < EOL_AH)[0]
    return int(np.asarray(cycles)[below[0]]) if len(below) else None
