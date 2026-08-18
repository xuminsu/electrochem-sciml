# Electrochemical Transport meets Scientific ML

A compact, reproducible portfolio project that connects **finite-volume
electrochemical modelling** (CO2-reduction–inspired) with **modern
scientific machine learning** — physics-informed neural networks and
data-driven surrogates — on the *same* physical problem.

> Built as a bridge project: a computational-electrochemistry background
> (multi-scale, finite-volume CO2RR modelling) expressed in the Python / PyTorch
> stack that industry ML roles expect. Mechanistic model and neural network
> solve one problem, side by side.

---

## The problem

Steady 1-D reaction–diffusion of a reactant near a planar electrode:

```
D c''(x) − k c(x) = 0,        x ∈ [0, L]
D c'(0) = k_s c(0)            electrode: 1st-order surface reaction (Butler–Volmer k_s(η))
c(L)    = c_bulk              edge of the diffusion layer
```

Non-dimensionalising (`x* = x/L`, `c* = c/c_bulk`) collapses it to two
dimensionless groups — a Damköhler number `Da = kL²/D` and a dimensionless
surface rate `Sh = k_s L/D` — and yields a **closed-form solution** used to
validate everything else. The observable is the electrode current density
`j ∼ Sh · c*(0)`; sweeping the overpotential traces a **polarization curve**.

## What's inside

| Component | File | What it shows |
|---|---|---|
| Closed-form solution | `src/physics.py` | Analytic ground truth + Butler–Volmer overpotential mapping |
| **Finite-volume solver** | `src/fv_solver.py` | Mechanistic reference (tridiagonal, Robin + Dirichlet BCs) |
| **Physics-Informed NN** | `src/pinn.py` | Mesh-free PyTorch solver; autograd residual + BC losses |
| **Data-driven surrogate** | `src/surrogate.py` | MLP `(Da, Sh) → current`, trained on FV solves, with speed benchmark |
| Orchestrator | `run_all.py` | Runs all of the above, writes `figures/` + `metrics.json` |

## Results (reproducible via `python run_all.py`)

- **PINN vs analytic** concentration profile: RMSE ≈ `5.2e-05`
- **Finite volume vs analytic**: RMSE ≈ `6.0e-04`
- **Surrogate** current prediction: validation **R² ≈ 0.9999**
- **Surrogate speed-up** over the finite-volume solver: **~370× faster** per query

![profile validation](figures/01_profile_validation.png)
![surrogate parity](figures/02_surrogate_parity.png)
![polarization curve](figures/03_polarization_curve.png)

The surrogate reproduces the mechanistic polarization curve — including the
mass-transport-limited current plateau — while being hundreds of times cheaper,
the core value proposition of ML-accelerated simulation for design sweeps,
optimisation, and control.

## Quickstart

```bash
pip install -r requirements.txt
python run_all.py          # ~20 s on CPU; writes figures/ and figures/metrics.json
```

## Why this design

Real multi-scale CO2RR / battery models cost minutes-to-hours per evaluation.
The pattern demonstrated here — **keep the mechanistic solver in the loop for
trustworthy training data, hand inference to a neural network** — is how physics
modellers move into scientific-ML roles without discarding their domain
expertise.

## Roadmap

- [ ] 2-D geometry with a finite-volume flux limiter
- [ ] Neural operator (FNO/DeepONet) surrogate over full concentration fields
- [ ] Bayesian calibration of `(D, k, k0)` against synthetic polarization data
- [ ] Uncertainty quantification on the surrogate (deep ensembles)

## License

MIT — see [LICENSE](LICENSE).
