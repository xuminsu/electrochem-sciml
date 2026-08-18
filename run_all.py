"""
End-to-end demo:

  1. validate the finite-volume solver against the closed-form solution,
  2. solve the same BVP with a physics-informed neural network (PINN),
  3. build a data-driven surrogate  (Da, Sh) -> current density  and
     benchmark its speed against the mechanistic solver,
  4. trace a polarization curve j(eta) from the surrogate.

Outputs: figures/*.png and figures/metrics.json
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import physics
from fv_solver import solve_fv, current_fv
from pinn import train_pinn, predict as pinn_predict
from surrogate import (make_dataset, train_surrogate, benchmark_speed,
                       DA_RANGE, SH_RANGE)

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({"figure.dpi": 130, "font.size": 11,
                     "axes.grid": True, "grid.alpha": 0.3})

metrics = {}

# ---------------------------------------------------------------------------
# 1 + 2.  Validate FV and PINN on a representative operating point
# ---------------------------------------------------------------------------
Da, Sh = 2.0, 5.0
print(f"[1/4] FV + PINN validation at Da={Da}, Sh={Sh}")

x_fv, c_fv = solve_fv(Da, Sh, N=200)
xg = np.linspace(0, 1, 200)
c_exact = physics.analytic_profile(xg, Da, Sh)

model, hist = train_pinn(Da, Sh, epochs=4000)
c_pinn = pinn_predict(model, xg)

# errors vs analytic
c_fv_on_grid = np.interp(xg, x_fv, c_fv)
err_fv = float(np.sqrt(np.mean((c_fv_on_grid - c_exact) ** 2)))
err_pinn = float(np.sqrt(np.mean((c_pinn - c_exact) ** 2)))
metrics["profile_rmse_vs_analytic"] = {"finite_volume": err_fv, "pinn": err_pinn}
print(f"      RMSE vs analytic  FV={err_fv:.2e}   PINN={err_pinn:.2e}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(xg, c_exact, "k-", lw=2.5, label="analytic")
ax[0].plot(x_fv, c_fv, "o", ms=3, color="#2a7", label="finite volume")
ax[0].plot(xg, c_pinn, "--", lw=2, color="#c33", label="PINN")
ax[0].set_xlabel("x*  (0 = electrode, 1 = bulk)")
ax[0].set_ylabel("c*  (normalised concentration)")
ax[0].set_title(f"Reactant profile  (Da={Da}, Sh={Sh})")
ax[0].legend()

ax[1].semilogy(hist, color="#c33")
ax[1].set_xlabel("epoch")
ax[1].set_ylabel("PINN loss")
ax[1].set_title("PINN training")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "01_profile_validation.png"))
plt.close(fig)

# ---------------------------------------------------------------------------
# 3.  Surrogate: (Da, Sh) -> current density, + speed benchmark
# ---------------------------------------------------------------------------
print("[2/4] building FV dataset for the surrogate ...")
X, y = make_dataset(n=2500, N=200)
print("[3/4] training surrogate ...")
sur_model, sur_predict, (Xva, ytrue, ypred), stats = train_surrogate(X, y)
metrics["surrogate"] = stats
print(f"      surrogate validation R^2 = {stats['r2']:.4f}")

bench = benchmark_speed(sur_predict, N=200, n_query=2000)
metrics["speed_benchmark"] = bench
print(f"      speed: FV {bench['fv_seconds']:.3f}s vs surrogate "
      f"{bench['surrogate_seconds']:.4f}s  -> {bench['speedup']:.0f}x faster")

fig, ax = plt.subplots(figsize=(5.2, 5))
lo = min(ytrue.min(), ypred.min())
hi = max(ytrue.max(), ypred.max())
ax.plot([lo, hi], [lo, hi], "k--", lw=1)
ax.scatter(ytrue, ypred, s=8, alpha=0.4, color="#36c")
ax.set_xlabel("current density  (finite volume)")
ax.set_ylabel("current density  (surrogate)")
ax.set_title(f"Surrogate parity   $R^2$={stats['r2']:.3f}")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "02_surrogate_parity.png"))
plt.close(fig)

# ---------------------------------------------------------------------------
# 4.  Polarization curve j(eta) from the surrogate vs the mechanistic model
# ---------------------------------------------------------------------------
print("[4/4] tracing polarization curve j(eta) ...")
L, D = 1e-4, 1.9e-9                 # 100 um diffusion layer, CO2 in water
Da_fixed = 2.0
etas = np.linspace(0.0, 0.6, 60)    # cathodic overpotential magnitude [V]
Sh_vals = physics.sh_from_overpotential(etas, L, D)
Sh_vals = np.clip(Sh_vals, SH_RANGE[0], SH_RANGE[1])

j_fv = np.array([current_fv(Da_fixed, s) for s in Sh_vals])
feats = np.stack([np.full_like(Sh_vals, np.log10(Da_fixed)),
                  np.log10(Sh_vals)], axis=1).astype(np.float32)
j_sur = sur_predict(feats).ravel()

fig, ax = plt.subplots(figsize=(6, 4.3))
ax.plot(etas, j_fv, "k-", lw=2.5, label="finite volume (mechanistic)")
ax.plot(etas, j_sur, "--", lw=2, color="#e07", label="surrogate (ML)")
ax.set_xlabel("overpotential  |η|  [V]")
ax.set_ylabel("dimensionless current density")
ax.set_title("Polarization curve reproduced by the surrogate")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(FIG, "03_polarization_curve.png"))
plt.close(fig)

with open(os.path.join(FIG, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)

print("\nDone. Figures + metrics written to figures/")
print(json.dumps(metrics, indent=2))
