"""
Physics-Informed Neural Network (PINN) for the dimensionless electrode BVP

    c'' = Da c,   c'(0) = Sh c(0),   c(1) = 1.

A small MLP c_theta(x) is trained so that the PDE residual and the two
boundary conditions vanish. Derivatives come from autograd, so no mesh is
needed. This is the "mesh-free" counterpart to the finite-volume solver and
demonstrates the scientific-ML bridge on the same physics.
"""

import numpy as np
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, width=32, depth=4):
        super().__init__()
        layers = [nn.Linear(1, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_pinn(Da, Sh, n_collocation=128, epochs=4000, lr=2e-3, seed=0,
               log_every=1000):
    """Train a PINN for one (Da, Sh) pair. Returns the trained model and a
    history of the total loss."""
    torch.manual_seed(seed)
    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1500, gamma=0.5)

    x_col = torch.linspace(0, 1, n_collocation).reshape(-1, 1)
    x_col.requires_grad_(True)
    x0 = torch.zeros(1, 1, requires_grad=True)
    x1 = torch.ones(1, 1)

    history = []
    for ep in range(epochs):
        opt.zero_grad()

        # --- PDE residual: c'' - Da c = 0 ---
        c = model(x_col)
        c_x = torch.autograd.grad(c, x_col, torch.ones_like(c),
                                  create_graph=True)[0]
        c_xx = torch.autograd.grad(c_x, x_col, torch.ones_like(c_x),
                                   create_graph=True)[0]
        res = c_xx - Da * c
        loss_pde = torch.mean(res ** 2)

        # --- electrode Robin BC: c'(0) - Sh c(0) = 0 ---
        c0 = model(x0)
        c0_x = torch.autograd.grad(c0, x0, torch.ones_like(c0),
                                   create_graph=True)[0]
        loss_bc0 = (c0_x - Sh * c0).pow(2).mean()

        # --- bulk Dirichlet BC: c(1) = 1 ---
        loss_bc1 = (model(x1) - 1.0).pow(2).mean()

        loss = loss_pde + 10.0 * loss_bc0 + 10.0 * loss_bc1
        loss.backward()
        opt.step()
        sched.step()
        history.append(loss.item())
        if log_every and ep % log_every == 0:
            print(f"    [PINN] epoch {ep:5d}  loss {loss.item():.3e}")
    return model, history


@torch.no_grad()
def predict(model, x_star):
    xt = torch.as_tensor(np.asarray(x_star, dtype=np.float32)).reshape(-1, 1)
    return model(xt).numpy().ravel()
