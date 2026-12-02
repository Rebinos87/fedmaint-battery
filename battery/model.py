"""Small 1D CNN RUL predictor and the training primitives shared by every method."""
import copy

import numpy as np
import torch
from torch import nn

Y_SCALE = 1000.0  # RUL is learned in thousands of cycles


class CNN(nn.Module):
    def __init__(self, n_features=7, hidden=32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, hidden, 5, padding=2), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):                     # x: (B, L, F)
        z = self.conv(x.transpose(1, 2))      # (B, H, L)
        z = torch.cat([z.mean(-1), z[..., -1]], 1)
        return self.head(z).squeeze(-1)


class Linear(nn.Module):
    """v3 second predictor: linear map of the flattened, site-scaled window (ridge-like model
    trained by the same federated engine, so every arm runs unchanged)."""

    def __init__(self, n_features=7, L=30):
        super().__init__()
        self.fc = nn.Linear(n_features * L, 1)

    def forward(self, x):                     # x: (B, L, F)
        return self.fc(x.flatten(1)).squeeze(-1)


# Predictor used by every method; set once per process by battery/study.py (settings "model").
CONFIG = dict(model="cnn", L=30, lr_scale=1.0)


def make_model(n_features):
    if CONFIG["model"] == "cnn":
        return CNN(n_features)
    if CONFIG["model"] == "linear":
        return Linear(n_features, CONFIG["L"])
    raise ValueError(CONFIG["model"])


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def train_epochs(model, X, y, epochs, lr, seed, batch=256, prox_mu=0.0):
    """Plain Adam/MSE for a fixed number of epochs (fresh optimiser each call).
    prox_mu > 0 adds the FedProx term (mu/2)||w - w_start||^2, w_start = the weights received."""
    if epochs <= 0 or len(y) == 0:
        return model
    ref = [p.detach().clone() for p in model.parameters()] if prox_mu > 0 else None
    g = torch.Generator().manual_seed(int(seed))
    Xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(y / Y_SCALE, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr * CONFIG["lr_scale"])
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(yt), generator=g)
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(Xt[b]), yt[b])
            if ref is not None:
                loss = loss + 0.5 * prox_mu * sum(((p - r) ** 2).sum() for p, r in zip(model.parameters(), ref))
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def predict(model, X, batch=4096):
    model.eval()
    if len(X) == 0:
        return np.zeros(0)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    out = [model(Xt[i:i + batch]) for i in range(0, len(Xt), batch)]
    return np.clip(torch.cat(out).numpy() * Y_SCALE, 0, None)


def get_state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def average_states(states, weights):
    w = np.asarray(weights, float)
    w = w / w.sum()
    return {k: sum(wi * s[k] for wi, s in zip(w, states)) for k in states[0]}


def clone_with(model, state):
    m = copy.deepcopy(model)
    m.load_state_dict(state)
    return m
