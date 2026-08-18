"""
Data-driven surrogate for the electrode model.

The finite-volume solver is cheap here, but in a real multi-scale CO2RR model
each evaluation can take minutes to hours. A surrogate learns the map

    (Da, Sh)  ->  dimensionless current density  j = Sh * c(0)

from a set of FV solves, then predicts new operating points ~instantly. This
is the "ML-accelerated simulation" pattern: mechanistic model in the loop for
training data, neural network for fast inference (design sweeps, optimisation,
real-time control).
"""

import time
import numpy as np
import torch
import torch.nn as nn

from fv_solver import current_fv


# log-uniform sampling ranges for the two dimensionless groups
DA_RANGE = (1e-2, 1e1)      # weak -> strong homogeneous consumption
SH_RANGE = (1e-2, 1e2)      # low -> high overpotential (surface rate)


def make_dataset(n=2000, N=200, seed=0):
    """Sample (Da, Sh) log-uniformly and label with the FV current."""
    rng = np.random.default_rng(seed)
    logDa = rng.uniform(np.log10(DA_RANGE[0]), np.log10(DA_RANGE[1]), n)
    logSh = rng.uniform(np.log10(SH_RANGE[0]), np.log10(SH_RANGE[1]), n)
    X = np.stack([logDa, logSh], axis=1).astype(np.float32)  # features in log10
    y = np.array([current_fv(10 ** a, 10 ** b, N) for a, b in X],
                 dtype=np.float32).reshape(-1, 1)
    return X, y


class SurrogateNet(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, 1),
        )

    def forward(self, x):
        return self.net(x)


def train_surrogate(X, y, epochs=1500, lr=2e-3, seed=0, val_frac=0.2):
    torch.manual_seed(seed)
    n = len(X)
    idx = np.random.default_rng(seed).permutation(n)
    n_val = int(n * val_frac)
    tr, va = idx[n_val:], idx[:n_val]

    # standardise the target (current spans orders of magnitude)
    y_mean, y_std = y[tr].mean(), y[tr].std() + 1e-8
    Xt = torch.tensor(X)
    yt = torch.tensor((y - y_mean) / y_std)

    model = SurrogateNet()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.MSELoss()
    Xtr, ytr = Xt[tr], yt[tr]
    Xva, yva = Xt[va], yt[va]

    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        loss = lossf(model(Xtr), ytr)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        pred_va = model(Xva).numpy() * y_std + y_mean
    true_va = y[va]
    # R^2 on the validation split
    ss_res = np.sum((true_va - pred_va) ** 2)
    ss_tot = np.sum((true_va - true_va.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot

    def predict(Xnew):
        with torch.no_grad():
            out = model(torch.tensor(np.asarray(Xnew, np.float32)))
        return out.numpy() * y_std + y_mean

    stats = {"r2": float(r2), "y_mean": float(y_mean), "y_std": float(y_std),
             "n_train": int(len(tr)), "n_val": int(len(va))}
    return model, predict, (Xva, true_va, pred_va), stats


def benchmark_speed(predict, N=200, n_query=2000, seed=1):
    """Compare wall-clock of FV solves vs surrogate inference over n_query points."""
    rng = np.random.default_rng(seed)
    logDa = rng.uniform(np.log10(DA_RANGE[0]), np.log10(DA_RANGE[1]), n_query)
    logSh = rng.uniform(np.log10(SH_RANGE[0]), np.log10(SH_RANGE[1]), n_query)
    X = np.stack([logDa, logSh], 1).astype(np.float32)

    t0 = time.perf_counter()
    _ = [current_fv(10 ** a, 10 ** b, N) for a, b in X]
    t_fv = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = predict(X)
    t_sur = time.perf_counter() - t0
    return {"n_query": n_query, "fv_seconds": t_fv, "surrogate_seconds": t_sur,
            "speedup": t_fv / max(t_sur, 1e-9)}
