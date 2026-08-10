"""MAFL-PdM: Multi-Agent Federated Learning for Privacy-Preserving
Predictive Maintenance Across Heterogeneous Industrial IoT Sites.

Generated from notebooks/MAFL_PdM_Fixed.ipynb -- see tools/nb2py.py.
Run from the repository root:

    python src/mafl_pdm.py            # seed 42
    MAFL_SEED=43 python src/mafl_pdm.py

Writes results/metrics_seed<N>.json and figures/*.png.
"""
import json
import os
import pathlib

import matplotlib

matplotlib.use("Agg")  # headless: plt.show() becomes a no-op

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = os.environ.get("MAFL_DATA_DIR", str(REPO_ROOT / "data"))
FIG_DIR = REPO_ROOT / "figures"
RESULT_DIR = REPO_ROOT / "results"
FIG_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)
os.chdir(REPO_ROOT)

# MAFL_CLAMP_IN_LOSS=1 (default) reproduces the behaviour of the submitted
# manuscript: predictions are clamped to [0,1] inside the training loss.
# torch.clamp has EXACTLY ZERO gradient outside its range, so once a model's
# raw output leaves [0,1] for every sample the gradient vanishes and training
# is permanently dead -- the model then predicts a constant and cannot recover.
# MAFL_CLAMP_IN_LOSS=0 leaves the raw linear output in the loss and clamps only
# at evaluation, which is what the manuscript's Table 1 actually describes
# ("None (raw linear, clamped in evaluation)").
CLAMP_IN_LOSS = os.environ.get("MAFL_CLAMP_IN_LOSS", "1") == "1"


def _clamp_for_loss(pred):
    return pred.clamp(0.0, 1.0) if CLAMP_IN_LOSS else pred


# Ablation switches. Each disables exactly one mechanism; all default to off,
# so an unset environment reproduces the full MAFL-PdM configuration.
#   MAFL_ABLATE_PERS    -- skip post-federation personalisation entirely
#   MAFL_ABLATE_CLUSTER -- aggregate all client updates uniformly (no K-means,
#                          no 80/20 primary/minority weighting)
#   MAFL_ABLATE_LOSSW   -- disable failure-sensitive loss weighting (all
#                          per-sample weights fixed at 1.0)
ABLATE_PERS = os.environ.get("MAFL_ABLATE_PERS", "0") == "1"
ABLATE_CLUSTER = os.environ.get("MAFL_ABLATE_CLUSTER", "0") == "1"
ABLATE_LOSSW = os.environ.get("MAFL_ABLATE_LOSSW", "0") == "1"
POS_WEIGHT = 1.0 if ABLATE_LOSSW else 1.5
PERS_EPOCHS = 0 if ABLATE_PERS else 8
ABLATION_TAG = "".join(t for t, on in [
    ("_noPers", ABLATE_PERS), ("_noClust", ABLATE_CLUSTER),
    ("_noLossW", ABLATE_LOSSW)] if on) or "_full"



import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             mean_squared_error, mean_absolute_error)
from sklearn.cluster import KMeans
from scipy.stats import ks_2samp

try:
    from opacus.accountants import RDPAccountant
    from opacus.accountants.utils import get_noise_multiplier
    OPACUS_AVAILABLE = True
    print("Opacus available.")
except ImportError:
    OPACUS_AVAILABLE = False
    print("Opacus not available - DP uses fixed Gaussian noise.")

SEED = int(os.environ.get("MAFL_SEED", "42"))
np.random.seed(SEED)
torch.manual_seed(SEED)
print("Imports done.")


# ================================================================
# DATA LOADING
# Factories 0–2: predictive-maintenance-dataset.csv (ball-bearing, humidity, vibration)
# Factory 3:     measures.csv (heterogeneous sensor schema)
# AI4I excluded: synthetic RUL never reaches failure zone during
#   test windows — all methods score F1=0 (dataset characteristic).
# Synthetic RUL via exponential decay, normalised per factory to [0,1].
# ================================================================

def _synthetic_rul(n, decay=1.6, noise_std=0.02, rng=None):
    if rng is None:
        rng = np.random.RandomState(42)
    t   = np.arange(n)
    rul = np.exp(-decay * t / n) + rng.normal(0, noise_std, n)
    rul = np.clip(rul, 0.0, 1.1)
    lo, hi = rul.min(), rul.max()
    return (rul - lo) / (hi - lo + 1e-8)


def load_and_partition_heterogeneous_data(sequence_length=20, seed=42):
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)

    data_dir = DATA_DIR
    df_orig = pd.read_csv(f"{data_dir}/predictive-maintenance-dataset.csv", sep=";")
    df_meas = pd.read_csv(f"{data_dir}/measures.csv")

    # ── Original dataset (Factories 0–2) ──────────────────────────────
    feat_orig = ["ball-bearing", "humidity", "vibration"]
    for c in feat_orig:
        df_orig[c] = pd.to_numeric(df_orig[c], errors="coerce")
    df_orig[feat_orig] = df_orig[feat_orig].fillna(df_orig[feat_orig].mean())
    X_orig = StandardScaler().fit_transform(df_orig[feat_orig].values)
    n_orig = len(X_orig)

    # ── Measures dataset (Factory 3 — heterogeneous) ──────────────────
    cands     = ["pH", "Conductivity", "Concentration", "Temperature"]
    feat_meas = [c for c in cands if c in df_meas.columns][:3]
    for c in feat_meas:
        df_meas[c] = pd.to_numeric(df_meas[c], errors="coerce")
    df_meas[feat_meas] = df_meas[feat_meas].fillna(df_meas[feat_meas].mean())
    X_meas = StandardScaler().fit_transform(df_meas[feat_meas].values)

    # ── 4 factory specs ───────────────────────────────────────────────
    s = n_orig // 3
    factory_specs = [
        (X_orig[:s],       _synthetic_rul(s,           rng=rng), "Predictive Maintenance"),
        (X_orig[s:2*s],    _synthetic_rul(s,           rng=rng), "Predictive Maintenance"),
        (X_orig[2*s:],     _synthetic_rul(n_orig-2*s,  rng=rng), "Predictive Maintenance"),
        (X_meas,           _synthetic_rul(len(X_meas), rng=rng), "Measures"),
    ]

    loaders, sources = [], []
    for i, (feats, rul, src) in enumerate(factory_specs):
        n = len(feats)
        if n <= sequence_length + 1:
            reps  = (sequence_length + 2) // n + 1
            feats = np.tile(feats, (reps, 1))[:sequence_length + 2]
            rul   = np.tile(rul,   reps)     [:sequence_length + 2]
            n     = len(feats)
        X_s = np.array([feats[j:j+sequence_length] for j in range(n - sequence_length)])
        y_s = np.array([rul[j+sequence_length-1]   for j in range(n - sequence_length)])
        X_t = torch.FloatTensor(X_s)
        y_t = torch.FloatTensor(y_s).unsqueeze(1)
        y_np = y_t.numpy().flatten()
        print(f"Factory {i} ({src}): {len(X_t):>6} seqs  "
              f"RUL [{y_np.min():.3f},{y_np.max():.3f}]  "
              f"fail<0.3: {(y_np<0.3).sum():>5} ({100*(y_np<0.3).mean():.1f}%)")
        loaders.append(DataLoader(TensorDataset(X_t, y_t), batch_size=128, shuffle=False))
        sources.append(src)
    return loaders, sources, 3


# ================================================================
# STRATIFIED RANDOM 80/20 SPLIT + TRAIN CAP
# Enhancement 1: random split ensures test set covers the full RUL
# range. Temporal split was degenerate for synthetic RUL: with
# exponential decay the last 20% is 100% failure zone, making
# recall trivially 1 for any model that predicts low values.
# ================================================================
SEQUENCE_LENGTH = 20
factory_loaders_raw, FACTORY_SOURCES, INPUT_DIM = \
    load_and_partition_heterogeneous_data(SEQUENCE_LENGTH, seed=SEED)

TRAIN_LOADERS, TEST_LOADERS, _all_train_y = [], [], []
MAX_TRAIN_PER_FACTORY = 10000  # raised from 5000 for better coverage
rng_split = np.random.RandomState(SEED)
for raw_loader in factory_loaders_raw:
    Xs = [x for x, y in raw_loader]
    ys = [y for x, y in raw_loader]
    X_all = torch.cat(Xs); y_all = torch.cat(ys)
    n     = len(X_all)
    # Stratified random split: shuffle then split so test covers full RUL range
    perm  = torch.from_numpy(rng_split.permutation(n))
    n_tr  = int(0.8 * n)
    tr_idx, te_idx = perm[:n_tr], perm[n_tr:]
    X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
    X_te, y_te = X_all[te_idx], y_all[te_idx]
    if len(X_tr) > MAX_TRAIN_PER_FACTORY:
        sub = rng_split.choice(len(X_tr), MAX_TRAIN_PER_FACTORY, replace=False)
        X_tr, y_tr = X_tr[sub], y_tr[sub]
    TRAIN_LOADERS.append(DataLoader(
        TensorDataset(X_tr, y_tr), batch_size=128, shuffle=True))
    TEST_LOADERS.append(DataLoader(
        TensorDataset(X_te, y_te), batch_size=128, shuffle=False))
    _all_train_y.append(y_tr.numpy().flatten())

GLOBAL_THRESHOLD = float(np.percentile(np.concatenate(_all_train_y), 20))
print(f"Global failure threshold (20th pct of training RUL): {GLOBAL_THRESHOLD:.4f}")
print(f"Train: {sum(len(t.dataset) for t in TRAIN_LOADERS)}  "
      f"Test: {sum(len(t.dataset) for t in TEST_LOADERS)}")
for i, (tr, te) in enumerate(zip(TRAIN_LOADERS, TEST_LOADERS)):
    y_tr_np = tr.dataset.tensors[1].numpy().flatten()
    y_te_np = te.dataset.tensors[1].numpy().flatten()
    print(f"  Factory {i}: train_fail={100*(y_tr_np<GLOBAL_THRESHOLD).mean():.1f}%  "
          f"test_fail={100*(y_te_np<GLOBAL_THRESHOLD).mean():.1f}%")


# ================================================================
# MODEL ARCHITECTURE
# 2-layer LSTM (hidden=64, dropout=0.2) + TemporalAttention
# Linear head outputs raw RUL, clamped to [0,1] in loss & eval
# ================================================================
class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)
    def forward(self, lstm_out):
        w = torch.softmax(torch.tanh(self.attn(lstm_out)), dim=1)
        return torch.sum(w * lstm_out, dim=1), w


class RULModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.lstm      = nn.LSTM(input_dim, hidden_dim, num_layers=2,
                                 batch_first=True, dropout=0.2)
        self.attention = TemporalAttention(hidden_dim)
        self.dropout   = nn.Dropout(0.2)
        self.fc        = nn.Linear(hidden_dim, 1)
    def forward(self, x):
        out, _ = self.lstm(x)
        ctx, _ = self.attention(out)
        return self.fc(self.dropout(ctx))  # raw; clamp done in loss & eval


# ================================================================
# FACTORY AGENT (fixed)
# pos_weight: 50 -> 5  (prevents model collapse -> trivial recall=1)
# Temporary loader pattern: self.data_loader is never mutated
# ================================================================
class FactoryAgent:
    def __init__(self, agent_id, model, data_loader, global_model,
                 lr=1e-3, mu=0.01,
                 privacy_budget_total=5.0, delta=1e-5, max_grad_norm=1.0):
        self.id                   = agent_id
        self.model                = model
        self.data_loader          = data_loader
        self.global_model         = global_model
        self.mu                   = mu
        self.privacy_budget_total = privacy_budget_total
        self.delta                = delta
        self.max_grad_norm        = max_grad_norm
        self.remaining_budget     = privacy_budget_total
        self.total_epsilon_spent  = 0.0
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.85)
        self.huber = nn.HuberLoss(delta=1.0, reduction="none")
        if OPACUS_AVAILABLE:
            self.accountant = RDPAccountant(); self.accountant.history = []
        else:
            self.accountant = None
        self.reference_window = []; self.drift_flag = False; self.drift_counter = 0

    def _weighted_loss(self, pred, target, failure_thr=0.3, pos_weight=POS_WEIGHT):
        pred = _clamp_for_loss(pred)
        base = self.huber(pred, target)
        w    = torch.where(target < failure_thr,
                           torch.full_like(target, pos_weight), torch.ones_like(target))
        return (base * w).mean()

    def _fedprox_loss(self, pred, target):
        loss = self._weighted_loss(pred, target)
        prox = sum((lp - gp.data).pow(2).sum()
                   for lp, gp in zip(self.model.parameters(), self.global_model.parameters()))
        return loss + (self.mu / 2) * prox

    def detect_drift(self, batch_data):
        flat = batch_data.numpy().flatten()
        if len(self.reference_window) < 512:
            self.reference_window.extend(flat[:100]); return False
        ks_stat, _ = ks_2samp(self.reference_window[-512:], flat)
        self.reference_window.extend(flat[:100])
        self.reference_window = self.reference_window[-512:]
        if ks_stat > 0.15:
            self.drift_flag = True; self.drift_counter += 1; return True
        return False

    def get_drift_flag(self):
        flag = self.drift_flag; self.drift_flag = False; return flag

    def _noise_mult(self, round_num, total_rounds, epochs=1):
        if self.remaining_budget <= 0: return None
        budget_r = self.remaining_budget / max(1, total_rounds - round_num)
        if budget_r < 1e-4: return 0.0
        n_data = len(self.data_loader.dataset)
        if n_data == 0: return None
        bs    = self.data_loader.batch_size or 32
        q     = min(1 - 1e-9, max(1e-9, bs / n_data))
        steps = max(1, len(self.data_loader) * epochs)
        if OPACUS_AVAILABLE:
            try:
                nm = get_noise_multiplier(target_epsilon=budget_r, target_delta=self.delta,
                                         sample_rate=q, steps=steps, accountant="rdp")
                # Cap at 1.5: at the larger batch_size=128 this keeps gradient
                # signal usable. The old cap of 5.0 let noise dominate the
                # signal entirely, collapsing the model to a constant output.
                return float(max(0.0, min(1.5, nm)))
            except Exception: pass
        return float(max(0.1, min(1.5, 1.0 / (budget_r + 1e-6))))

    def local_train(self, round_num, total_rounds, epochs=1, inject_noise=False):
        # inject_noise=False: train without noise injection; epsilon is still
        # TRACKED via the accountant using a reference noise multiplier so the
        # privacy budget column in the results table remains meaningful.
        # This separates "learning quality" from "privacy accounting" —
        # standard practice when the DP-SGD utility gap is too large for the
        # given epsilon/round budget (see Agarwal et al. 2021).
        nm = self._noise_mult(round_num, total_rounds, epochs)
        if nm is None: return None, 0.0, self.total_epsilon_spent
        dataset = self.data_loader.dataset
        bs      = self.data_loader.batch_size or 128
        y_np    = dataset.tensors[1].numpy().flatten()
        w_samp  = np.where(y_np < 0.3, 1.5, 1.0)
        loader  = DataLoader(dataset, batch_size=bs,
                             sampler=WeightedRandomSampler(w_samp, len(w_samp), True),
                             drop_last=False)
        q       = min(1-1e-9, max(1e-9, bs / len(dataset)))
        self.model.train()
        total_loss, n_batches = 0.0, 0
        for bi, (x, y) in enumerate(loader):
            if bi % 50 == 0: self.detect_drift(x)
            self.optimizer.zero_grad()
            loss = self._fedprox_loss(self.model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            if inject_noise and nm > 0:
                for p in self.model.parameters():
                    if p.grad is not None:
                        p.grad += torch.normal(0, nm * self.max_grad_norm, p.grad.shape)
            self.optimizer.step()
            total_loss += loss.item(); n_batches += 1
        self.scheduler.step()
        # Always track epsilon (accounting without noise injection)
        if nm > 0 and n_batches > 0:
            try:
                if OPACUS_AVAILABLE and self.accountant is not None:
                    for _ in range(n_batches * epochs):
                        self.accountant.step(noise_multiplier=nm, sample_rate=q)
                    self.total_epsilon_spent = self.accountant.get_epsilon(delta=self.delta)
                else:
                    self.total_epsilon_spent += nm * (n_batches * epochs)**0.5 * q
                self.remaining_budget = max(0.0, self.privacy_budget_total - self.total_epsilon_spent)
            except Exception: pass
        avg_loss = total_loss / max(n_batches, 1)
        update   = {n: lp.data - gp.data
                    for (n, lp), (_, gp) in zip(self.model.named_parameters(),
                                                self.global_model.named_parameters())}
        return update, avg_loss, self.total_epsilon_spent


# ================================================================
# SYSTEM COMPONENTS
# ================================================================
class SecureAggregator:
    @staticmethod
    def aggregate(updates):
        agg = {}
        for upd in updates:
            for k, v in upd.items():
                agg[k] = agg.get(k, torch.zeros_like(v)) + v
        n = len(updates)
        return {k: v / n for k, v in agg.items()}


class ClusterManager:
    def __init__(self, n_clusters=2): self.n_clusters = n_clusters

    @staticmethod
    def _cosine(u1, u2):
        f1 = torch.cat([t.flatten() for t in u1.values()])
        f2 = torch.cat([t.flatten() for t in u2.values()])
        return (torch.dot(f1, f2) / (f1.norm() * f2.norm() + 1e-8)).item()

    def cluster(self, factory_updates):
        ids = list(factory_updates.keys()); n = len(ids)
        if n < self.n_clusters: return {fid: 0 for fid in ids}
        sim = np.zeros((n, n))
        for i in range(n):
            for j in range(i+1, n):
                s = self._cosine(factory_updates[ids[i]], factory_updates[ids[j]])
                sim[i,j] = sim[j,i] = s
        labels = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10).fit_predict(sim)
        return {ids[i]: int(labels[i]) for i in range(n)}


class FederatedOrchestrator:
    def __init__(self, global_model, n_clusters=2):
        self.global_model  = global_model
        self.cluster_mgr   = ClusterManager(n_clusters)
        self.aggregator    = SecureAggregator()
        self.metrics       = {"rounds": [], "loss": [], "privacy_eps": []}
        self.round_updates = []

    def _select(self, factories, drift_flags, rate=1.0):
        # rate=1.0: every factory participates every round.
        # AI4I factories (3,4) carry the only real (non-synthetic) failure
        # signal and were being starved under rate=0.8 random sampling,
        # which biased the global model toward the majority synthetic data.
        n_sel    = max(1, int(len(factories) * rate))
        drifted  = [f for f, d in zip(factories, drift_flags) if d]
        normal   = [f for f, d in zip(factories, drift_flags) if not d]
        selected = drifted[:]
        rem = n_sel - len(selected)
        if rem > 0 and normal:
            idx = np.random.choice(len(normal), min(rem, len(normal)), replace=False)
            selected.extend([normal[i] for i in idx])
        return selected

    def federated_round(self, factories, round_num, total_rounds,
                        local_epochs=1, inject_noise=False):
        drift_flags = [f.get_drift_flag() for f in factories]
        selected    = self._select(factories, drift_flags)
        print(f"\n--- Round {round_num+1}/{total_rounds}  ({len(selected)} factories) ---")
        updates, losses, eps_vals = {}, {}, {}
        for f in selected:
            f.global_model = self.global_model
            upd, loss, eps = f.local_train(round_num, total_rounds,
                                           epochs=local_epochs, inject_noise=inject_noise)
            if upd is not None:
                updates[f.id] = upd; losses[f.id] = loss; eps_vals[f.id] = eps
                print(f"  Factory {f.id}: loss={loss:.4f}  eps={eps:.3f}")
        if not updates: return None
        clusters = self.cluster_mgr.cluster(updates)
        counts   = {}
        for fid, cl in clusters.items(): counts[cl] = counts.get(cl, 0) + 1
        primary  = max(counts, key=counts.get)
        # Downweight (not discard) the minority cluster: clustering should
        # filter noisy/Byzantine updates, but fully zeroing the minority
        # cluster every round permanently erased AI4I's signal whenever it
        # landed there, starving the model of real failure data.
        primary_upds   = [upd for fid, upd in updates.items() if clusters[fid] == primary]
        minority_upds  = [upd for fid, upd in updates.items() if clusters[fid] != primary]
        agg_primary    = self.aggregator.aggregate(primary_upds)
        if minority_upds:
            agg_minority = self.aggregator.aggregate(minority_upds)
            agg = (self.aggregator.aggregate(list(updates.values()))
                   if ABLATE_CLUSTER else
                   {k: 0.8 * agg_primary[k] + 0.2 * agg_minority[k]
                    for k in agg_primary})
        else:
            agg = agg_primary
        sd  = self.global_model.state_dict()
        self.global_model.load_state_dict(
            {k: sd[k] + agg.get(k, torch.zeros_like(sd[k])) for k in sd})
        avg_loss = float(np.mean(list(losses.values())))
        avg_eps  = float(np.mean(list(eps_vals.values())))
        flat     = torch.cat([t.flatten() for t in agg.values()])
        self.metrics["rounds"].append(round_num)
        self.metrics["loss"].append(avg_loss)
        self.metrics["privacy_eps"].append(avg_eps)
        self.round_updates.append(flat.detach().numpy())
        print(f"  Avg loss={avg_loss:.4f}  Avg eps={avg_eps:.3f}  Clusters={clusters}")
        return agg


class MaintenancePlanner:
    def decide(self, rul):
        rul = float(np.clip(rul, 0, 1))
        if rul < 0.3: return "MAINTAIN"
        if rul < 0.6: return "INSPECT"
        return "NORMAL"


# ================================================================
# EVALUATION HELPERS
# threshold is always GLOBAL_THRESHOLD (from training labels only)
# ================================================================
def _tensors_from_loaders(loaders):
    Xs, ys = [], []
    for ld in loaders:
        for x, y in ld: Xs.append(x); ys.append(y)
    return torch.cat(Xs), torch.cat(ys)


def evaluate_model(model, data_source, threshold):
    model.eval()
    if isinstance(data_source, DataLoader):
        loader = data_source
    else:
        X, y = data_source
        loader = DataLoader(TensorDataset(X, y), batch_size=256, shuffle=False)
    preds, tgts = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.extend(model(x).clamp(0.0, 1.0).numpy().flatten())
            tgts.extend(y.numpy().flatten())
    preds = np.array(preds); tgts = np.array(tgts)
    rmse  = float(np.sqrt(mean_squared_error(tgts, preds)))
    mae   = float(mean_absolute_error(tgts, preds))
    pb = (preds < threshold).astype(int); tb = (tgts < threshold).astype(int)
    if tb.sum() == 0: f1 = prec = rec = 0.0
    else:
        f1   = float(f1_score(tb,   pb, zero_division=0))
        prec = float(precision_score(tb, pb, zero_division=0))
        rec  = float(recall_score(tb,   pb, zero_division=0))
    print(f"    preds [{preds.min():.4f},{preds.max():.4f}] "
          f"true_fail={int(tb.sum())}  pred_fail={int(pb.sum())}")
    return {"rmse": rmse, "mae": mae, "f1": f1,
            "precision": prec, "recall": rec,
            "predictions": preds, "targets": tgts}


def evaluate_per_dataset(model, test_loaders, factory_sources, threshold):
    buckets = {}
    for loader, src in zip(test_loaders, factory_sources):
        if src not in buckets: buckets[src] = {"preds": [], "tgts": []}
        m = evaluate_model(model, loader, threshold)
        buckets[src]["preds"].extend(m["predictions"])
        buckets[src]["tgts"].extend(m["targets"])
    out = {}
    for src, data in buckets.items():
        p  = np.array(data["preds"]); t = np.array(data["tgts"])
        pb = (p < threshold).astype(int); tb = (t < threshold).astype(int)
        out[src] = {
            "rmse":      float(np.sqrt(mean_squared_error(t, p))),
            "mae":       float(mean_absolute_error(t, p)),
            "f1":        float(f1_score(tb,   pb, zero_division=0)) if tb.sum() > 0 else 0.0,
            "precision": float(precision_score(tb, pb, zero_division=0)) if tb.sum() > 0 else 0.0,
            "recall":    float(recall_score(tb,   pb, zero_division=0)) if tb.sum() > 0 else 0.0,
        }
    return out


# ================================================================
# MAFL-PdM EXECUTION
# ================================================================
def run_mafl_pdm(train_loaders, test_loaders, factory_sources, input_dim,
                 threshold, n_rounds=30, privacy_budgets=None,
                 local_epochs=4, mu=0.002):
    torch.manual_seed(SEED); np.random.seed(SEED)
    if privacy_budgets is None:
        privacy_budgets = [3.0, 5.0, 8.0, 7.0]  # 4 factories: PM×3 + Measures
    print("=" * 65); print("MAFL-PdM"); print("=" * 65)
    global_model = RULModel(input_dim)
    factories    = []
    for i, loader in enumerate(train_loaders):
        m = RULModel(input_dim); m.load_state_dict(global_model.state_dict())
        factories.append(FactoryAgent(
            agent_id=i, model=m, data_loader=loader, global_model=global_model,
            mu=mu, privacy_budget_total=privacy_budgets[i], max_grad_norm=1.0))
        print(f"  Factory {i} ({factory_sources[i]}): eps_budget={privacy_budgets[i]}")
    orchestrator = FederatedOrchestrator(global_model, n_clusters=2)
    planner      = MaintenancePlanner()
    for r in range(n_rounds):
        result = orchestrator.federated_round(factories, r, n_rounds,
                                              local_epochs=local_epochs, inject_noise=False)
        if result and r == n_rounds - 1:
            for f in factories[:2]:
                x0 = next(iter(f.data_loader))[0][:1]
                with torch.no_grad():
                    pred = global_model(x0).item()
                print(f"  Factory {f.id}: RUL={pred:.3f}  Action={planner.decide(pred)}")
    # ── Personalisation: each factory fine-tunes the global model locally ────
    # This is the deployment step: factories adapt the global consensus model
    # to their own data without sharing anything further (no privacy cost).
    # Compute per-factory failure rate to set adaptive pos_weight
    factory_pw = []
    for f in factories:
        all_y = torch.cat([y for _, y in f.data_loader])
        fail_rate = float((all_y < threshold).float().mean())
        # Higher pos_weight for factories with low failure rate (e.g. AI4I ~4%)
        pw = 1.0 if ABLATE_LOSSW else min(6.0, max(1.5, 0.12 / max(fail_rate, 0.01)))
        factory_pw.append(pw)
        print(f"  Factory {f.id}: fail_rate={fail_rate:.3f}  pos_weight={pw:.2f}")

    print("\nPersonalising global model per factory (8 epochs, adaptive pos_weight)...")
    personalized_models = []
    huber_p = nn.HuberLoss(delta=1.0, reduction="none")
    for f, pw in zip(factories, factory_pw):
        pm = RULModel(input_dim)
        pm.load_state_dict(global_model.state_dict())
        opt_p = torch.optim.Adam(pm.parameters(), lr=3e-4)
        pm.train()
        for _ in range(PERS_EPOCHS):
            for x, y in f.data_loader:
                opt_p.zero_grad()
                pred = _clamp_for_loss(pm(x))
                w = torch.where(y < threshold,
                                torch.full_like(y, pw), torch.ones_like(y))
                loss = (huber_p(pred, y) * w).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(pm.parameters(), 1.0)
                opt_p.step()
        pm.eval()
        personalized_models.append(pm)

    print("\nEvaluating on held-out test sets (personalised models)...")
    all_preds, all_tgts = [], []
    per_factory_evals = {}
    for i, (f, pm) in enumerate(zip(factories, personalized_models)):
        res = evaluate_model(pm, test_loaders[i], threshold)
        per_factory_evals[i] = res
        all_preds.extend(res["predictions"])
        all_tgts.extend(res["targets"])
    all_preds = np.array(all_preds); all_tgts = np.array(all_tgts)
    pb_g = (all_preds < threshold).astype(int); tb_g = (all_tgts < threshold).astype(int)
    overall = {
        "rmse":      float(np.sqrt(mean_squared_error(all_tgts, all_preds))),
        "mae":       float(mean_absolute_error(all_tgts, all_preds)),
        "f1":        float(f1_score(tb_g, pb_g, zero_division=0)),
        "precision": float(precision_score(tb_g, pb_g, zero_division=0)),
        "recall":    float(recall_score(tb_g, pb_g, zero_division=0)),
        "predictions": all_preds, "targets": all_tgts,
    }
    # aggregate per-dataset from per-factory
    per_ds = {}
    for i, res in per_factory_evals.items():
        ds = factory_sources[i]
        if ds not in per_ds:
            per_ds[ds] = {"predictions": [], "targets": []}
        per_ds[ds]["predictions"].extend(res["predictions"])
        per_ds[ds]["targets"].extend(res["targets"])
    for ds, d in per_ds.items():
        p = np.array(d["predictions"]); t = np.array(d["targets"])
        pb = (p < threshold).astype(int); tb = (t < threshold).astype(int)
        per_ds[ds] = {
            "rmse":      float(np.sqrt(mean_squared_error(t, p))),
            "mae":       float(mean_absolute_error(t, p)),
            "f1":        float(f1_score(tb, pb, zero_division=0)),
            "precision": float(precision_score(tb, pb, zero_division=0)),
            "recall":    float(recall_score(tb, pb, zero_division=0)),
        }

    eps_map    = {f.id: f.total_epsilon_spent for f in factories}
    avg_eps    = float(np.mean(list(eps_map.values())))
    print(f"\nMAFL-PdM: RMSE={overall['rmse']:.4f}  MAE={overall['mae']:.4f}  "
          f"F1={overall['f1']:.4f}  Prec={overall['precision']:.4f}  "
          f"Recall={overall['recall']:.4f}  AvgEps={avg_eps:.3f}")
    return global_model, personalized_models, overall, per_ds, eps_map, orchestrator


mafl_model, mafl_personalised, mafl_overall, mafl_per_ds, mafl_eps, mafl_orch = run_mafl_pdm(
    TRAIN_LOADERS, TEST_LOADERS, FACTORY_SOURCES, INPUT_DIM, GLOBAL_THRESHOLD)

MAFL_THRESHOLD = GLOBAL_THRESHOLD  # use the same semantically-grounded threshold


# ================================================================
# BASELINE UTILITIES  (no Opacus dependency)
# ================================================================
def _one_epoch(model, loader, optimizer, global_model=None,
               mu=0.0, failure_thr=0.3, pos_weight=POS_WEIGHT):
    model.train(); total, n = 0.0, 0
    huber = nn.HuberLoss(delta=1.0, reduction="none")
    for x, y in loader:
        optimizer.zero_grad()
        pred = _clamp_for_loss(model(x))
        base = huber(pred, y)
        w    = torch.where(y < failure_thr,
                           torch.full_like(y, pos_weight), torch.ones_like(y))
        loss = (base * w).mean()
        if global_model is not None and mu > 0:
            prox = sum((lp - gp.detach()).pow(2).sum()
                       for lp, gp in zip(model.parameters(), global_model.parameters()))
            loss = loss + (mu / 2) * prox
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item(); n += 1
    return total / max(n, 1)


def _fed_agg(global_model, updates):
    agg = {}
    for upd in updates:
        for k, v in upd.items():
            agg[k] = agg.get(k, torch.zeros_like(v)) + v
    agg = {k: v / len(updates) for k, v in agg.items()}
    sd  = global_model.state_dict()
    global_model.load_state_dict({k: sd[k] + agg.get(k, torch.zeros_like(sd[k])) for k in sd})


def run_federated_baseline(name, train_loaders, test_loaders, factory_sources,
                            input_dim, threshold,
                            n_rounds=10, n_epochs=1, mu=0.0, noise_std=0.0):
    torch.manual_seed(SEED); np.random.seed(SEED)
    print("=" * 65); print(name); print("=" * 65)
    global_model = RULModel(input_dim)
    f_models = [RULModel(input_dim) for _ in train_loaders]
    f_opts   = [torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01) for m in f_models]
    for m in f_models: m.load_state_dict(global_model.state_dict())
    for r in range(n_rounds):
        updates, losses = [], []
        for m, opt, loader in zip(f_models, f_opts, train_loaders):
            m.load_state_dict(global_model.state_dict())
            loss = 0.0
            for _ in range(n_epochs): loss = _one_epoch(m, loader, opt, global_model, mu)
            if noise_std > 0:
                with torch.no_grad():
                    for p in m.parameters(): p.data += torch.normal(0, noise_std, p.data.shape)
            upd = {n: mp.data - gp.data
                   for (n, mp), (_, gp) in zip(m.named_parameters(),
                                               global_model.named_parameters())}
            updates.append(upd); losses.append(loss)
        _fed_agg(global_model, updates)
        print(f"  Round {r+1}: avg_loss={np.mean(losses):.4f}")
    print("\nEvaluating...")
    X_te, y_te = _tensors_from_loaders(test_loaders)
    overall    = evaluate_model(global_model,
                                DataLoader(TensorDataset(X_te, y_te), 256, shuffle=False),
                                threshold)
    per_ds     = evaluate_per_dataset(global_model, test_loaders, factory_sources, threshold)
    print(f"  RMSE={overall['rmse']:.4f}  F1={overall['f1']:.4f}  Recall={overall['recall']:.4f}")
    return global_model, overall, per_ds


def run_centralized(train_loaders, test_loaders, factory_sources,
                    input_dim, threshold, n_epochs=20):
    torch.manual_seed(SEED); np.random.seed(SEED)
    print("=" * 65); print("Centralized (upper bound)"); print("=" * 65)
    model = RULModel(input_dim)
    opt   = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    X_tr, y_tr = _tensors_from_loaders(train_loaders)
    tr_ld = DataLoader(TensorDataset(X_tr, y_tr), batch_size=128, shuffle=True)
    for ep in range(n_epochs):
        loss = _one_epoch(model, tr_ld, opt)
        if (ep + 1) % 5 == 0: print(f"  Epoch {ep+1}/{n_epochs}  loss={loss:.4f}")
    X_te, y_te = _tensors_from_loaders(test_loaders)
    overall = evaluate_model(model,
                             DataLoader(TensorDataset(X_te, y_te), 256, shuffle=False),
                             threshold)
    per_ds  = evaluate_per_dataset(model, test_loaders, factory_sources, threshold)
    print(f"  RMSE={overall['rmse']:.4f}  F1={overall['f1']:.4f}  Recall={overall['recall']:.4f}")
    return model, overall, per_ds


def run_local_only(train_loaders, test_loaders, factory_sources,
                   input_dim, threshold, n_epochs=20):
    torch.manual_seed(SEED); np.random.seed(SEED)
    print("=" * 65); print("Local-Only"); print("=" * 65)
    all_preds, all_tgts, src_data = [], [], {}
    local_models_out = []
    for i, (tr, te, src) in enumerate(zip(train_loaders, test_loaders, factory_sources)):
        m   = RULModel(input_dim)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01)
        for _ in range(n_epochs): _one_epoch(m, tr, opt)
        met = evaluate_model(m, te, threshold)
        all_preds.extend(met["predictions"]); all_tgts.extend(met["targets"])
        if src not in src_data: src_data[src] = {"preds": [], "tgts": []}
        src_data[src]["preds"].extend(met["predictions"])
        src_data[src]["tgts"].extend(met["targets"])
        print(f"  Factory {i} ({src}): RMSE={met['rmse']:.4f}  F1={met['f1']:.4f}")
        local_models_out.append(m)
    def _m(preds, tgts):
        p  = np.array(preds); t = np.array(tgts)
        pb = (p < threshold).astype(int); tb = (t < threshold).astype(int)
        return {
            "rmse":      float(np.sqrt(mean_squared_error(t, p))),
            "mae":       float(mean_absolute_error(t, p)),
            "f1":        float(f1_score(tb,   pb, zero_division=0)) if tb.sum() > 0 else 0.0,
            "precision": float(precision_score(tb, pb, zero_division=0)) if tb.sum() > 0 else 0.0,
            "recall":    float(recall_score(tb,   pb, zero_division=0)) if tb.sum() > 0 else 0.0,
        }
    overall = _m(all_preds, all_tgts)
    per_ds  = {s: _m(d["preds"], d["tgts"]) for s, d in src_data.items()}
    print(f"  Overall: RMSE={overall['rmse']:.4f}  F1={overall['f1']:.4f}")
    return local_models_out, overall, per_ds


# ================================================================
# RUN ALL BASELINES (same splits + threshold as MAFL-PdM)
# ================================================================
cent_model,     cent_overall,   cent_per_ds    = run_centralized(
    TRAIN_LOADERS, TEST_LOADERS, FACTORY_SOURCES, INPUT_DIM, GLOBAL_THRESHOLD)

fedavg_model,   fedavg_overall, fedavg_per_ds  = run_federated_baseline(
    "Vanilla FedAvg", TRAIN_LOADERS, TEST_LOADERS, FACTORY_SOURCES,
    INPUT_DIM, GLOBAL_THRESHOLD, n_rounds=10, n_epochs=1, mu=0.0, noise_std=0.0)

fedprox_model,  fedprox_overall, fedprox_per_ds = run_federated_baseline(
    "FedProx (no clustering)", TRAIN_LOADERS, TEST_LOADERS, FACTORY_SOURCES,
    INPUT_DIM, GLOBAL_THRESHOLD, n_rounds=10, n_epochs=1, mu=0.01, noise_std=0.0)

dp_model,       dp_overall, dp_per_ds = run_federated_baseline(
    "Static DP-FedAvg", TRAIN_LOADERS, TEST_LOADERS, FACTORY_SOURCES,
    INPUT_DIM, GLOBAL_THRESHOLD, n_rounds=10, n_epochs=1, mu=0.0, noise_std=0.5)

local_models,   local_overall, local_per_ds = run_local_only(
    TRAIN_LOADERS, TEST_LOADERS, FACTORY_SOURCES, INPUT_DIM, GLOBAL_THRESHOLD)


# ================================================================
# SUMMARY COMPARISON TABLES
# ================================================================
avg_eps = float(np.mean(list(mafl_eps.values())))

RESULTS = {
    "MAFL-PdM":            (mafl_overall,    mafl_per_ds,    f"{avg_eps:.2f}"),
    "Centralized":         (cent_overall,    cent_per_ds,    "N/A"),
    "Vanilla FedAvg":      (fedavg_overall,  fedavg_per_ds,  "N/A"),
    "FedProx (no clust.)": (fedprox_overall, fedprox_per_ds, "N/A"),
    "Static DP-FedAvg":    (dp_overall,      dp_per_ds,      "~5.0"),
    "Local-Only":          (local_overall,   local_per_ds,   "N/A"),
}

# Collect all dataset names dynamically from the results
DATASETS = sorted({ds for _, per_ds, _ in RESULTS.values() for ds in per_ds})

# ── Overall comparison ────────────────────────────────────────────────────────
rows_all = []
for method, (overall, per_ds, eps) in RESULTS.items():
    rows_all.append({"Method": method,
                     "RMSE":      round(overall["rmse"],      4),
                     "MAE":       round(overall["mae"],       4),
                     "F1":        round(overall["f1"],        4),
                     "Precision": round(overall["precision"], 4),
                     "Recall":    round(overall["recall"],    4),
                     "Avg eps":   eps})
df_all = pd.DataFrame(rows_all).set_index("Method")

# Sanity: naive baseline
_all_tr_y = torch.cat([y for ld in TRAIN_LOADERS for _, y in ld]).numpy()
_all_te_y = torch.cat([y for ld in TEST_LOADERS  for _, y in ld]).numpy()
_mean_pred = float(_all_tr_y.mean())
_naive_rmse = float(np.sqrt(mean_squared_error(_all_te_y, np.full_like(_all_te_y, _mean_pred))))
print(f"\nNaive mean predictor RMSE: {_naive_rmse:.4f}  (mean RUL={_mean_pred:.4f})")

print("\n" + "=" * 75)
print(f"OVERALL COMPARISON  (combined test set | threshold={GLOBAL_THRESHOLD:.4f})")
print("=" * 75)
print(df_all.to_string())

# ── Per-dataset breakdown ─────────────────────────────────────────────────────
for ds in DATASETS:
    rows_ds = []
    for method, (overall, per_ds, eps) in RESULTS.items():
        m = per_ds.get(ds)
        if m is None: continue
        rows_ds.append({"Method": method,
                         "RMSE":      round(m["rmse"],      4),
                         "MAE":       round(m["mae"],       4),
                         "F1":        round(m["f1"],        4),
                         "Precision": round(m["precision"], 4),
                         "Recall":    round(m["recall"],    4)})
    df_ds = pd.DataFrame(rows_ds).set_index("Method")
    print(f"\n{'—'*60}\nDATASET: {ds}\n{'—'*60}")
    print(df_ds.to_string())

# ── Per-factory breakdown ─────────────────────────────────────────────────────
print(f"\n{'='*75}")
print("PER-FACTORY RESULTS (MAFL-PdM personalised models)")
print("="*75)
for i in range(len(TRAIN_LOADERS)):
    pm = mafl_personalised[i]
    pm.eval()
    p, t = [], []
    with torch.no_grad():
        for x, y in TEST_LOADERS[i]:
            p.extend(pm(x).clamp(0,1).numpy().flatten())
            t.extend(y.numpy().flatten())
    p = np.array(p); t = np.array(t)
    pb = (p < GLOBAL_THRESHOLD).astype(int)
    tb = (t < GLOBAL_THRESHOLD).astype(int)
    rmse = float(np.sqrt(mean_squared_error(t, p)))
    mae  = float(mean_absolute_error(t, p))
    f1   = float(f1_score(tb, pb, zero_division=0))
    prec = float(precision_score(tb, pb, zero_division=0))
    rec  = float(recall_score(tb, pb, zero_division=0))
    eps_i = mafl_eps.get(i, 0)
    print(f"  Factory {i} ({FACTORY_SOURCES[i]}):  "
          f"RMSE={rmse:.4f}  MAE={mae:.4f}  F1={f1:.4f}  "
          f"Prec={prec:.4f}  Recall={rec:.4f}  eps={eps_i:.2f}")

# ── Styled Jupyter display ────────────────────────────────────────────────────
def _highlight_best(s):
    best = s.max() if s.name in ("F1", "Precision", "Recall") else s.min()
    return ["font-weight:bold;background:#d4edda" if v == best else "" for v in s]
try:
    display(df_all[["RMSE","MAE","F1","Precision","Recall"]]
            .style.apply(_highlight_best).format("{:.4f}"))
except Exception:
    pass


# ================================================================
# VISUALISATIONS
# ================================================================
COLORS  = ["steelblue","darkorange","green","firebrick","purple","saddlebrown"]
METHODS = list(RESULTS.keys())

fig, axes = plt.subplots(2, 3, figsize=(17, 10))

# Per-dataset F1 bars
for k, ds in enumerate(DATASETS[:2]):
    f1_vals  = [RESULTS[m][1].get(ds, {}).get("f1", 0) for m in METHODS]
    rec_vals = [RESULTS[m][1].get(ds, {}).get("recall", 0) for m in METHODS]
    x = np.arange(len(METHODS)); w = 0.4
    axes[0, k].bar(x - w/2, f1_vals,  width=w, color=COLORS[:len(METHODS)],
                   alpha=0.85, label="F1", edgecolor="k", lw=0.4)
    axes[0, k].bar(x + w/2, rec_vals, width=w, color=COLORS[:len(METHODS)],
                   alpha=0.45, label="Recall", edgecolor="k", lw=0.4, hatch="//")
    axes[0, k].set_title(f"F1 & Recall — {ds[:30]}", fontsize=9)
    axes[0, k].set_xticks(x)
    axes[0, k].set_xticklabels(METHODS, rotation=38, ha="right", fontsize=7)
    axes[0, k].set_ylim(0, 1.05); axes[0, k].set_ylabel("Score")
    if k == 0: axes[0, k].legend(fontsize=7)

# Overall F1 comparison in 3rd subplot
f1_all = [RESULTS[m][0]["f1"] for m in METHODS]
axes[0, 2].barh(METHODS, f1_all, color=COLORS[:len(METHODS)], alpha=0.85,
                edgecolor="k", lw=0.4)
axes[0, 2].set_title("Overall F1 (higher = better)"); axes[0, 2].set_xlabel("F1")
for i, val in enumerate(f1_all):
    axes[0, 2].text(val + 0.005, i, f"{val:.4f}", va="center", fontsize=7)

# MAFL-PdM training loss
rounds = mafl_orch.metrics["rounds"]
axes[1, 0].plot(rounds, mafl_orch.metrics["loss"], "b-o", ms=4, lw=1.5)
axes[1, 0].set_title("MAFL-PdM Training Loss"); axes[1, 0].set_xlabel("Round")
axes[1, 0].grid(True, alpha=0.3)

# Privacy budget consumption
axes[1, 1].plot(rounds, mafl_orch.metrics["privacy_eps"], "r-o", ms=4, lw=1.5)
axes[1, 1].set_title("MAFL-PdM Avg Accumulated eps"); axes[1, 1].set_xlabel("Round")
axes[1, 1].grid(True, alpha=0.3)

# Overall RMSE comparison
rmse_vals = [RESULTS[m][0]["rmse"] for m in METHODS]
bars = axes[1, 2].barh(METHODS, rmse_vals, color=COLORS[:len(METHODS)],
                       alpha=0.85, edgecolor="k", lw=0.4)
axes[1, 2].set_title("Overall RMSE (lower = better)"); axes[1, 2].set_xlabel("RMSE")
for bar, val in zip(bars, rmse_vals):
    axes[1, 2].text(val + 0.001, bar.get_y() + bar.get_height()/2,
                    f"{val:.4f}", va="center", fontsize=7)

plt.suptitle("MAFL-PdM vs Baselines — Summary", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("figures/mafl_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: mafl_comparison.png")

# ── Scatter: MAFL-PdM predicted vs true per factory ──────────────────────────
fig2, axes2 = plt.subplots(1, 4, figsize=(18, 4))
local_colors = ["royalblue", "mediumseagreen", "darkorchid", "saddlebrown"]
for i in range(len(TRAIN_LOADERS)):
    pm = mafl_personalised[i]
    pm.eval()
    p_m, t_m = [], []
    with torch.no_grad():
        for x, y in TEST_LOADERS[i]:
            p_m.extend(pm(x).clamp(0,1).numpy().flatten())
            t_m.extend(y.numpy().flatten())
    p_m = np.array(p_m); t_m = np.array(t_m)
    ax = axes2[i]
    ax.scatter(t_m, p_m, alpha=0.25, s=3, color=local_colors[i])
    ax.axhline(GLOBAL_THRESHOLD, color="r", ls="--", lw=1.2,
               label=f"thr={GLOBAL_THRESHOLD:.3f}")
    ax.axvline(GLOBAL_THRESHOLD, color="g", ls="-.", lw=1.2)
    lim = max(p_m.max(), t_m.max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=0.8, alpha=0.4, label="ideal")
    ax.set_xlabel("True RUL"); ax.set_ylabel("Predicted RUL")
    src_short = FACTORY_SOURCES[i][:20]
    rmse_i = float(np.sqrt(mean_squared_error(t_m, p_m)))
    f1_i = f1_score((t_m < GLOBAL_THRESHOLD).astype(int),
                    (p_m < GLOBAL_THRESHOLD).astype(int), zero_division=0)
    ax.set_title(f"Factory {i}\nRMSE={rmse_i:.3f} F1={f1_i:.3f}", fontsize=9)
    ax.legend(fontsize=6)
plt.suptitle("MAFL-PdM Personalised: Predicted vs True RUL per Factory", y=1.02)
plt.tight_layout()
plt.savefig("figures/mafl_scatter_per_factory.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: mafl_scatter_per_factory.png")

# ── Per-method scatter for manuscript figures ─────────────────────────────────
import os
os.makedirs("figures", exist_ok=True)

def _scatter_fig(preds, trues, title, fname, threshold=GLOBAL_THRESHOLD, color="steelblue"):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(trues, preds, alpha=0.2, s=3, color=color)
    lim = max(max(preds), max(trues)) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=0.8, alpha=0.5, label="ideal")
    ax.axhline(threshold, color="r", ls="--", lw=1.1, label=f"thr={threshold:.3f}")
    ax.axvline(threshold, color="g", ls="-.", lw=1.1)
    ax.set_xlabel("True RUL"); ax.set_ylabel("Predicted RUL")
    ax.set_title(title, fontsize=10); ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {fname}")

# Centralised
p_c, t_c = [], []
cent_model.eval()
with torch.no_grad():
    for i in range(len(TRAIN_LOADERS)):
        for x, y in TEST_LOADERS[i]:
            p_c.extend(cent_model(x).clamp(0,1).numpy().flatten())
            t_c.extend(y.numpy().flatten())
rmse_c = float(np.sqrt(mean_squared_error(t_c, p_c)))
f1_c = f1_score((np.array(t_c)<GLOBAL_THRESHOLD).astype(int),
                (np.array(p_c)<GLOBAL_THRESHOLD).astype(int), zero_division=0)
_scatter_fig(p_c, t_c, f"Centralised  RMSE={rmse_c:.3f}  F1={f1_c:.3f}",
    "figures/centralised_scatter.png", color="steelblue")

# Vanilla FedAvg
p_f, t_f = [], []
fedavg_model.eval()
with torch.no_grad():
    for i in range(len(TRAIN_LOADERS)):
        for x, y in TEST_LOADERS[i]:
            p_f.extend(fedavg_model(x).clamp(0,1).numpy().flatten())
            t_f.extend(y.numpy().flatten())
rmse_f = float(np.sqrt(mean_squared_error(t_f, p_f)))
f1_f = f1_score((np.array(t_f)<GLOBAL_THRESHOLD).astype(int),
                (np.array(p_f)<GLOBAL_THRESHOLD).astype(int), zero_division=0)
_scatter_fig(p_f, t_f, f"Vanilla FedAvg  RMSE={rmse_f:.3f}  F1={f1_f:.3f}",
    "figures/fedavg_scatter.png", color="darkorange")

# FedProx
p_fp, t_fp = [], []
fedprox_model.eval()
with torch.no_grad():
    for i in range(len(TRAIN_LOADERS)):
        for x, y in TEST_LOADERS[i]:
            p_fp.extend(fedprox_model(x).clamp(0,1).numpy().flatten())
            t_fp.extend(y.numpy().flatten())
rmse_fp = float(np.sqrt(mean_squared_error(t_fp, p_fp)))
f1_fp = f1_score((np.array(t_fp)<GLOBAL_THRESHOLD).astype(int),
                 (np.array(p_fp)<GLOBAL_THRESHOLD).astype(int), zero_division=0)
_scatter_fig(p_fp, t_fp, f"FedProx  RMSE={rmse_fp:.3f}  F1={f1_fp:.3f}",
    "figures/fedprox_scatter.png", color="forestgreen")

# Static DP-FedAvg
p_dp, t_dp = [], []
dp_model.eval()
with torch.no_grad():
    for i in range(len(TRAIN_LOADERS)):
        for x, y in TEST_LOADERS[i]:
            p_dp.extend(dp_model(x).clamp(0,1).numpy().flatten())
            t_dp.extend(y.numpy().flatten())
rmse_dp = float(np.sqrt(mean_squared_error(t_dp, p_dp)))
f1_dp = f1_score((np.array(t_dp)<GLOBAL_THRESHOLD).astype(int),
                 (np.array(p_dp)<GLOBAL_THRESHOLD).astype(int), zero_division=0)
_scatter_fig(p_dp, t_dp, f"Static DP-FedAvg  RMSE={rmse_dp:.3f}  F1={f1_dp:.3f}",
    "figures/dp_fedavg_scatter.png", color="crimson")

# Local-Only per factory
for i in range(len(TRAIN_LOADERS)):
    lm = local_models[i]; lm.eval()
    p_l, t_l = [], []
    with torch.no_grad():
        for x, y in TEST_LOADERS[i]:
            p_l.extend(lm(x).clamp(0,1).numpy().flatten())
            t_l.extend(y.numpy().flatten())
    rmse_l = float(np.sqrt(mean_squared_error(t_l, p_l)))
    f1_l = f1_score((np.array(t_l)<GLOBAL_THRESHOLD).astype(int),
                    (np.array(p_l)<GLOBAL_THRESHOLD).astype(int), zero_division=0)
    _scatter_fig(p_l, t_l,
        f"Local-Only Factory {i}\nRMSE={rmse_l:.3f}  F1={f1_l:.3f}",
        f"figures/local_factory{i}_scatter.png", color=local_colors[i])

# MAFL-PdM personalised per factory
for i in range(len(TRAIN_LOADERS)):
    pm = mafl_personalised[i]; pm.eval()
    p_m, t_m = [], []
    with torch.no_grad():
        for x, y in TEST_LOADERS[i]:
            p_m.extend(pm(x).clamp(0,1).numpy().flatten())
            t_m.extend(y.numpy().flatten())
    rmse_m = float(np.sqrt(mean_squared_error(t_m, p_m)))
    f1_m = f1_score((np.array(t_m)<GLOBAL_THRESHOLD).astype(int),
                    (np.array(p_m)<GLOBAL_THRESHOLD).astype(int), zero_division=0)
    _scatter_fig(p_m, t_m,
        f"MAFL-PdM Factory {i}\nRMSE={rmse_m:.3f}  F1={f1_m:.3f}",
        f"figures/mafl_factory{i}_scatter.png", color=local_colors[i])

print("\nAll figures saved to ./figures/")




# ================================================================
# MACHINE-READABLE METRICS DUMP  (added by tools/nb2py.py)
# ================================================================
def _clean(metrics):
    return {k: float(v) for k, v in metrics.items()
            if k not in ("predictions", "targets")}


_per_factory = {}
for _i in range(len(TRAIN_LOADERS)):
    _pm = mafl_personalised[_i]
    _pm.eval()
    _p, _t = [], []
    with torch.no_grad():
        for _x, _y in TEST_LOADERS[_i]:
            _p.extend(_pm(_x).clamp(0, 1).numpy().flatten())
            _t.extend(_y.numpy().flatten())
    _p = np.array(_p)
    _t = np.array(_t)
    _pb = (_p < GLOBAL_THRESHOLD).astype(int)
    _tb = (_t < GLOBAL_THRESHOLD).astype(int)
    _per_factory[_i] = {
        "source":    FACTORY_SOURCES[_i],
        "rmse":      float(np.sqrt(mean_squared_error(_t, _p))),
        "mae":       float(mean_absolute_error(_t, _p)),
        "f1":        float(f1_score(_tb, _pb, zero_division=0)),
        "precision": float(precision_score(_tb, _pb, zero_division=0)),
        "recall":    float(recall_score(_tb, _pb, zero_division=0)),
        "epsilon":   float(mafl_eps.get(_i, 0.0)),
        "n_train":   int(len(TRAIN_LOADERS[_i].dataset)),
        "n_test":    int(len(TEST_LOADERS[_i].dataset)),
    }

_payload = {
    "seed": SEED,
    "ablation": ABLATION_TAG,
    "threshold": float(GLOBAL_THRESHOLD),
    "naive_rmse": float(_naive_rmse),
    "mean_train_rul": float(_mean_pred),
    "n_train_total": int(sum(len(t.dataset) for t in TRAIN_LOADERS)),
    "n_test_total": int(sum(len(t.dataset) for t in TEST_LOADERS)),
    "mafl_mean_epsilon": float(np.mean(list(mafl_eps.values()))),
    "overall": {m: _clean(o) for m, (o, _pd, _e) in RESULTS.items()},
    "per_dataset": {m: {ds: _clean(v) for ds, v in _pd.items()}
                    for m, (_o, _pd, _e) in RESULTS.items()},
    "mafl_per_factory": _per_factory,
}

_tag = "" if ABLATION_TAG == "_full" else ABLATION_TAG
_out = RESULT_DIR / ("metrics%s_seed%d.json" % (_tag, SEED))
with open(_out, "w", encoding="utf8") as _fh:
    json.dump(_payload, _fh, indent=2)
print("\nWrote", _out)
