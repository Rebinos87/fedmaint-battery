"""Federated engine with the two training-time agents.

One routine covers every federated arm, so the arms differ only in the decisions studied:

grouping (orchestrator agent, who aggregates with whom)
    global    one model for all sites (FedAvg)
    known     one model per lab (MIT, HUST), fixed from round 1
    chemistry one model per cathode chemistry (LFP, NCA, NCM, NCM+NCA), fixed from round 1
    random    sites split at random into as many groups as labs, fixed from round 1
    learned   rounds 1..W global; then sites are clustered by the cosine similarity of their
              accumulated updates, after removing the mean update (average-linkage agglomerative clustering, k in 2..4 by
              silhouette; k = 1 kept unless the best silhouette >= MIN_SIL); rounds W+1..R
              aggregate within groups, each group starting from the global model
    ifca      IFCA (Ghosh et al. 2020): K models; each round every site takes the model with
              the lowest loss on its own training windows, trains it, and models are averaged
              over the sites that chose them (K = number of labs)

participation (operator agent, whether to upload in a round)
    always    every site joins every round
    agent     rounds 1..W everyone joins. Then each site tracks, on its OWN validation cells,
              the loss of the group model it receives each round; it joins (trains the group
              model and uploads) if that loss is no worse than the previous round's, i.e.
              while the federation is still improving for it, and otherwise trains its own
              model locally without uploading. A site that sat out the last round fine-tunes
              its own model; otherwise it fine-tunes the group model.
              (Revised 29 Nov 2026 after the pilot smoke test: the first rule compared the
              freshly averaged group model with the site's locally trained model, which the
              averaged model always lost, so no site ever joined after warm-up.)
    random    identical mechanics, but from round W+1 each site joins with probability 1/2

Budget: every site trains `local_epochs` epochs in every round whether or not it joins,
then the same P fine-tuning epochs, so local epochs per site = E for every arm.
Communication: uploads counted per joining site; downloads per site per round (K for IFCA).
"""
import numpy as np
import torch
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score

from battery.methods import LR, _seed, finetune_all
from battery.model import make_model, average_states, clone_with, get_state, predict, train_epochs
from battery.planner import lab_of

WARMUP = 3
MIN_SIL = 0.25
MAX_K = 4


def _flat(state):
    return torch.cat([v.flatten().double() for v in state.values()]).numpy()


def _mse(model, part):
    X, y, _ = part
    return float(np.mean((predict(model, X) - y) ** 2)) if len(y) else np.inf


def cluster_updates(deltas, max_k=MAX_K, min_sil=MIN_SIL):
    """deltas: (n_sites, n_params). Returns (labels, best silhouette).

    The mean update is removed first: the direction every site shares (e.g. moving the
    output towards the fleet mean RUL) otherwise dominates the cosine similarity."""
    D = deltas - deltas.mean(0, keepdims=True)
    D = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-12)
    dist = np.clip(1.0 - D @ D.T, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    best_lab, best_sil = np.zeros(len(D), int), -1.0
    for k in range(2, min(max_k, len(D) - 1) + 1):
        lab = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average").fit_predict(dist)
        if len(set(lab)) < 2:
            continue
        sil = silhouette_score(dist, lab, metric="precomputed")
        if sil > best_sil:
            best_lab, best_sil = lab, sil
    if best_sil < min_sil:
        return np.zeros(len(D), int), best_sil
    return best_lab, best_sil


def _known(sites):
    labs = sorted({lab_of(s) for s in sites})
    return {s: labs.index(lab_of(s)) for s in sites}


def chem_of(site):
    """Cathode chemistry from the site name: MIT/HUST/Attia are LFP; Tongji names carry it."""
    if not site.startswith("tongji_"):
        return "lfp"
    return site.split("_")[1]            # nca, ncm or ncmnca


def _chem(sites):
    chems = sorted({chem_of(s) for s in sites})
    return {s: chems.index(chem_of(s)) for s in sites}


def _random_groups(sites, n_groups, seed):
    rng = np.random.default_rng(_seed(seed, "random_groups"))
    perm = rng.permutation(len(sites))
    return {sites[i]: int(j % n_groups) for j, i in enumerate(perm)}


def ari_vs_lab(groups):
    sites = sorted(groups)
    return float(adjusted_rand_score([lab_of(s) for s in sites], [groups[s] for s in sites]))


def federated(data, E, P, seed, local_epochs=2, grouping="global", participation="always",
              warmup=WARMUP, join_p=0.5, **_):
    R = (E - P) // local_epochs
    assert R * local_epochs == E - P, "E - P must be a multiple of local_epochs"
    sites = list(data)
    nf = data[sites[0]]["train"][0].shape[2]
    torch.manual_seed(_seed(seed, "init"))
    base = make_model(nf)
    s0 = get_state(base)
    psize = sum(v.numel() for v in s0.values()) * 4
    n_labs = len({lab_of(s) for s in sites})
    epochs = {s: 0 for s in sites}
    joined = {s: [] for s in sites}
    up = down = 0
    sil = np.nan

    if grouping == "ifca":
        K = n_labs
        states = []
        for k in range(K):
            torch.manual_seed(_seed(seed, "ifca_init", k))
            states.append(get_state(make_model(nf)))
        choice = {}
        for r in range(R):
            new, w = {k: [] for k in range(K)}, {k: [] for k in range(K)}
            for s in sites:
                X, y, _ = data[s]["train"]
                sub = slice(None, None, 10)  # every 10th window: cheap loss estimate
                losses = [float(np.mean((predict(clone_with(base, st), X[sub]) - y[sub]) ** 2)) for st in states]
                k = int(np.argmin(losses))
                choice[s] = k
                m = train_epochs(clone_with(base, states[k]), X, y, local_epochs, LR, _seed(seed, s, r))
                epochs[s] += local_epochs
                new[k].append(get_state(m)); w[k].append(len(y))
                joined[s].append(1)
                up += psize; down += K * psize
            for k in range(K):
                if new[k]:
                    states[k] = average_states(new[k], w[k])
        groups = dict(choice)
        start = {s: clone_with(base, states[choice[s]]) for s in sites}
        info = dict(rounds=R, bytes_up=up, bytes_down=down, groups=groups, ari=ari_vs_lab(groups),
                    silhouette=sil, joined=joined, epochs=epochs)
        for s in sites:
            epochs[s] += P
        return finetune_all(start, data, P, seed), info

    if grouping in ("global", "learned"):
        groups = {s: 0 for s in sites}
    elif grouping == "known":
        groups = _known(sites)
    elif grouping == "chemistry":
        groups = _chem(sites)
    elif grouping == "random":
        groups = _random_groups(sites, n_labs, seed)
    else:
        raise ValueError(grouping)
    gstate = {g: s0 for g in set(groups.values())}
    own = {s: None for s in sites}               # model a site holds from its last local training
    delta = {s: 0.0 for s in sites}              # accumulated updates (learned grouping)
    prev_val = {s: np.inf for s in sites}        # val loss of the previous group model received
    rng = np.random.default_rng(_seed(seed, "participation"))

    for r in range(R):
        if grouping == "learned" and r == warmup:
            lab, sil = cluster_updates(np.stack([delta[s] for s in sites]))
            groups = {s: int(l) for s, l in zip(sites, lab)}
            gstate = {g: gstate[0] for g in set(groups.values())}
        new = {g: [] for g in gstate}
        w = {g: [] for g in gstate}
        for s in sites:
            g = groups[s]
            X, y, _ = data[s]["train"]
            down += psize
            if participation == "agent" and r >= warmup - 1:
                cur = _mse(clone_with(base, gstate[g]), data[s]["val"])
            if participation == "always" or r < warmup or own[s] is None:
                join = True
            elif participation == "agent":
                join = cur <= prev_val[s]
            elif participation == "random":
                join = bool(rng.random() < join_p)
            else:
                raise ValueError(participation)
            if participation == "agent" and r >= warmup - 1:
                prev_val[s] = cur
            start_state = gstate[g] if join else own[s]
            m = train_epochs(clone_with(base, start_state), X, y, local_epochs, LR, _seed(seed, s, r))
            epochs[s] += local_epochs
            st = get_state(m)
            own[s] = st
            joined[s].append(int(join))
            if join:
                new[g].append(st); w[g].append(len(y))
                up += psize
                if grouping == "learned" and r < warmup:
                    delta[s] = delta[s] + (_flat(st) - _flat(gstate[g]))
        for g in gstate:
            if new[g]:
                gstate[g] = average_states(new[g], w[g])

    start = {}
    for s in sites:
        sat_out_last = participation != "always" and joined[s] and joined[s][-1] == 0
        start[s] = clone_with(base, own[s] if sat_out_last else gstate[groups[s]])
    for s in sites:
        epochs[s] += P
    info = dict(rounds=R, bytes_up=up, bytes_down=down, groups=groups,
                ari=ari_vs_lab(groups),
                silhouette=sil, joined=joined, epochs=epochs)
    return finetune_all(start, data, P, seed), info


def _arm(grouping, participation, **fixed):
    def run(data, E, P, seed, local_epochs=2, **kw):
        return federated(data, E, P, seed, local_epochs, grouping, participation, **{**kw, **fixed})
    return run


FED_ARMS = {
    "fedavg_engine": _arm("global", "always"),
    "ifca": _arm("ifca", "always"),
    "known_group": _arm("known", "always"),
    "random_group": _arm("random", "always"),
    "chem_group": _arm("chemistry", "always"),         # oracle by chemistry (review, 2 Dec 2026)
    "learned_group": _arm("learned", "always"),        # grouping agent only
    "participation_only": _arm("global", "agent"),     # participation agent only
    "mafl": _arm("learned", "agent"),                  # full system (+ conformal planner)
    "mafl_random_join": _arm("learned", "random"),     # participation ablation (p = 1/2)
    # upload/cost trade-off (review, 2 Dec 2026): join with probability 1/4 or 3/4 after warm-up
    "mafl_join25": _arm("learned", "random", join_p=0.25),
    "mafl_join75": _arm("learned", "random", join_p=0.75),
}


def all_methods():
    from battery.methods import METHODS
    return {**METHODS, **FED_ARMS}


SHARED_ONLY = {"local_only", "centralised"}   # arms without rounds
