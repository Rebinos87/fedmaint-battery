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


def end_of_life(cycles, q_dis, win=5):
    """First cycle whose rolling-median capacity is below EOL_AH; None if never reached."""
    q = np.asarray(q_dis, float)
    if len(q) < win:
        return None
    med = np.array([np.nanmedian(q[max(0, k - win + 1):k + 1]) for k in range(len(q))])
    below = np.where(med < EOL_AH)[0]
    return int(np.asarray(cycles)[below[0]]) if len(below) else None
