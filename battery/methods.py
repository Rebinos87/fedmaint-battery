"""Training methods at a matched budget.

Budget E = local epochs over each site's own training windows. Every method except
local-only spends E - P epochs in a shared phase and then P epochs of the SAME local
fine-tuning step (personalisation is held fixed, not studied):

    local_only   E local epochs, no sharing
    centralised  E - P epochs on pooled windows (one pooled epoch = one epoch per site), + P
                 (inputs scaled per site, exactly as the federated methods see them)
    fedavg       R rounds x e local epochs, R * e = E - P, + P
"""
import zlib

import numpy as np
import torch

from battery.model import make_model, average_states, clone_with, get_state, train_epochs

LR, LR_FT = 1e-3, 3e-4


def _seed(seed, *parts):
    """Stable across processes (built-in hash() of str is randomised per process)."""
    return zlib.crc32(repr((seed,) + parts).encode()) % (2 ** 31)


def finetune_all(global_models, data, P, seed):
    """global_models: {site: model to start from}. Returns personalised models."""
    out = {}
    for site, m in global_models.items():
        X, y, _ = data[site]["train"]
        out[site] = train_epochs(clone_with(m, get_state(m)), X, y, P, LR_FT, _seed(seed, site, "ft"))
    return out


def local_only(data, E, P, seed, **_):
    out = {}
    for site in data:
        torch.manual_seed(_seed(seed, site, "init"))
        X, y, _ = data[site]["train"]
        out[site] = train_epochs(make_model(X.shape[2]), X, y, E, LR, _seed(seed, site, "local"))
    return out, dict(rounds=0, bytes_up=0)


def centralised(data, E, P, seed, **_):
    """Pooled training on the same site-scaled windows every other method sees."""
    X = np.concatenate([data[s]["train"][0] for s in data])
    y = np.concatenate([data[s]["train"][1] for s in data])
    torch.manual_seed(_seed(seed, "init"))
    m = train_epochs(make_model(X.shape[2]), X, y, E - P, LR, _seed(seed, "central"))
    return finetune_all({s: m for s in data}, data, P, seed), dict(rounds=0, bytes_up=0)


def fedavg(data, E, P, seed, local_epochs=2, prox_mu=0.0, **_):
    R = (E - P) // local_epochs
    assert R * local_epochs == E - P, "E - P must be a multiple of local_epochs"
    torch.manual_seed(_seed(seed, "init"))
    nf = next(iter(data.values()))["train"][0].shape[2]
    glob = make_model(nf)
    state = get_state(glob)
    sent = 0
    psize = sum(v.numel() for v in state.values()) * 4
    for r in range(R):
        states, w = [], []
        for site in data:
            X, y, _ = data[site]["train"]
            m = train_epochs(clone_with(glob, state), X, y, local_epochs, LR, _seed(seed, site, r), prox_mu=prox_mu)
            states.append(get_state(m))
            w.append(len(y))
            sent += psize
        state = average_states(states, w)
    glob = clone_with(glob, state)
    return finetune_all({s: glob for s in data}, data, P, seed), dict(rounds=R, bytes_up=sent)


PROX_MU = 0.01  # FedProx proximal weight; fixed a priori (common default), not tuned on any data


def fedprox(data, E, P, seed, local_epochs=2, **_):
    """FedAvg with the FedProx proximal term in every local step (added 2 Dec 2026, review)."""
    return fedavg(data, E, P, seed, local_epochs, prox_mu=PROX_MU)


METHODS = {"local_only": local_only, "centralised": centralised, "fedavg": fedavg, "fedprox": fedprox}
