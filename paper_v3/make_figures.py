"""Figures for the v3 manuscript, from the frozen analysis outputs only (single-column width).

    python -I paper_v3/make_figures.py
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

AN = os.path.join(ROOT, "results_battery", "study_v3", "cnn")
EX = os.path.join(ROOT, "results_battery", "study_v3", "exploratory")
OUT = os.path.join(ROOT, "paper_v3", "figures")
os.makedirs(OUT, exist_ok=True)

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
NAMES = {"fedavg": "FedAvg", "centralised": "Centralised", "local_only": "Local only",
         "participation_only": "Operator only", "ifca": "IFCA", "learned_group": "Orchestrator only",
         "mafl": "All agents", "known_group": "Lab grouping (oracle)"}
POOLED = {"fedavg", "centralised"}

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 300})
W = 3.4  # single column, inches

C = pd.read_parquet(os.path.join(AN, "cell_results.parquet"))
C = C[(C.cf == 10) & (C.role == "confirm")]


def per_seed(d, by):
    return d.groupby(by + ["seed"]).regret.mean().reset_index()


def mean_ci(x):
    x = np.asarray(x, float)
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def style(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


# Fig. 2 — effect of the maintenance decision (margin), for two learning arms
S = per_seed(C, ["method", "policy"])
pols = [("conformal", "Conformal"), ("tuned", "Cost-tuned"), ("floored", "Risk-floored\n(proposed)")]
arms = [("fedavg", ORANGE), ("mafl", BLUE)]
fig, ax = plt.subplots(figsize=(W, 2.3))
x = np.arange(len(pols))
bw = 0.36
for j, (m, col) in enumerate(arms):
    stats_ = [mean_ci(S[(S.method == m) & (S.policy == p)].regret) for p, _ in pols]
    mu = np.array([s[0] for s in stats_])
    h = np.array([s[1] for s in stats_])
    pos = x + (j - 0.5) * bw
    ax.bar(pos, mu, bw * 0.92, color=col, label=NAMES[m], yerr=h, capsize=2,
           error_kw=dict(lw=0.8, ecolor=INK2))
    for p_, v, hh in zip(pos, mu, h):
        ax.text(p_, v + hh + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=6, color=INK)
ax.set_xticks(x)
ax.set_xticklabels([l for _, l in pols], fontsize=7)
ax.set_ylabel("Mean regret per cell")
ax.set_ylim(0, 2.1)
style(ax)
ax.legend(loc="upper right", fontsize=7)
fig.savefig(os.path.join(OUT, "fig2_margin_effect.pdf"))
plt.close(fig)

# Fig. 3 — effect of the learning arm, risk-floored margin, sorted, 95% CI over seeds
F = per_seed(C[C.policy == "floored"], ["method"])
order = F.groupby("method").regret.mean().sort_values(ascending=False).index.tolist()
fig, ax = plt.subplots(figsize=(W, 2.4))
for i, m in enumerate(order):
    mu, h = mean_ci(F[F.method == m].regret)
    ax.barh(i, mu, 0.66, color=ORANGE if m in POOLED else BLUE, xerr=h, capsize=2,
            error_kw=dict(lw=0.8, ecolor=INK2))
    ax.text(mu + h + 0.02, i, f"{mu:.2f}", va="center", fontsize=6.5, color=INK)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([NAMES[m] for m in order])
ax.set_xlabel("Mean regret per cell (risk-floored margin)")
ax.set_xlim(0, 1.05)
style(ax, "x")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE, label="Shared across all fleets"),
                   plt.Rectangle((0, 0), 1, 1, color=BLUE, label="Grouped or fleet-specific")],
          loc="upper center", bbox_to_anchor=(0.35, -0.22), ncol=2, fontsize=6.5)
fig.savefig(os.path.join(OUT, "fig3_arm_effect.pdf"))
plt.close(fig)

# Fig. 4 — per confirmation source (exploratory), grouped bars with 95% CI
P = per_seed(C[C.policy == "floored"], ["source", "method"])
ms = ["local_only", "fedavg", "learned_group", "mafl", "known_group"]
fig, ax = plt.subplots(figsize=(W, 2.3))
x = np.arange(len(ms))
for j, (src, lab, col) in enumerate([("attia", "Attia (LFP)", BLUE), ("tongji", "Tongji (NCA/NCM)", AQUA)]):
    vals = [mean_ci(P[(P.source == src) & (P.method == m)].regret) for m in ms]
    ax.bar(x + (j - 0.5) * bw, [v[0] for v in vals], bw * 0.92, color=col, label=lab,
           yerr=[v[1] for v in vals], capsize=2, error_kw=dict(lw=0.8, ecolor=INK2))
ax.set_xticks(x)
ax.set_xticklabels(["Local\nonly", "FedAvg", "Orchestrator\nonly", "All\nagents", "Lab grouping\n(oracle)"],
                   fontsize=6.5)
ax.set_ylabel("Mean regret per cell")
style(ax)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7)
fig.savefig(os.path.join(OUT, "fig4_by_source.pdf"))
plt.close(fig)

# Fig. 5 — lead time (exploratory), risk-floored margin
T = pd.read_csv(os.path.join(EX, "E2_tau_sensitivity.csv"), header=[0, 1], index_col=[0, 1])
reg = T[("regret", "floored")].unstack("method")
lines = [("fedavg", ORANGE), ("local_only", YELLOW), ("learned_group", AQUA), ("mafl", BLUE), ("known_group", MAGENTA)]
fig, ax = plt.subplots(figsize=(W, 2.3))
taus = reg.index.to_numpy()
for m, col in lines:
    ax.plot(taus, reg[m], color=col, lw=2, marker="o", ms=4, label=NAMES[m])
ax.set_xticks(taus)
ax.set_xlabel(r"Lead time $\tau$ (cycles)")
ax.set_ylabel("Mean regret per cell")
style(ax)
ax.legend(loc="upper left", fontsize=6.5, ncol=2)
ax.set_ylim(0.5, 1.0)
fig.savefig(os.path.join(OUT, "fig5_lead_time.pdf"))
plt.close(fig)

# Fig. 6 — participation trade-off (exploratory, review): uploads vs regret
R9 = os.path.join(ROOT, "results_battery", "study_v3", "exploratory_review", "R9_participation_tradeoff.csv")
if os.path.exists(R9):
    R = pd.read_csv(R9)
    rnd = R[R.join_p.notna()].sort_values("mb")
    op = R[R.join_p.isna()].iloc[0]
    fig, ax = plt.subplots(figsize=(W, 2.3))
    ax.errorbar(rnd.mb, rnd.regret, yerr=rnd.ci_half, color=BLUE, lw=2, marker="o", ms=4, capsize=2,
                elinewidth=0.8, ecolor=INK2, label="Random participation")
    for _, r in rnd.iterrows():
        lab = "always" if r.join_p == 1 else f"$p$ = {r.join_p:g}"
        ax.annotate(lab, (r.mb, r.regret), textcoords="offset points", xytext=(5, -13), fontsize=6.5, color=INK)
    ax.errorbar([op.mb], [op.regret], yerr=[op.ci_half], color=ORANGE, marker="D", ms=5, capsize=2,
                elinewidth=0.8, ecolor=INK2, ls="none", label="Operator agent")
    ax.set_xlabel("Uploads per run (MB)")
    ax.set_ylabel("Mean regret per cell")
    style(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7)
    fig.savefig(os.path.join(OUT, "fig6_participation.pdf"))
    plt.close(fig)

for old in ("fig2_decision_vs_method.pdf", "fig3_regret_by_source.pdf"):
    p = os.path.join(OUT, old)
    if os.path.exists(p):
        os.remove(p)
print("figures written to", OUT)
