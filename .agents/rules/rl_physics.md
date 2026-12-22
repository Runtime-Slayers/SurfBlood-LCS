---
trigger: glob
globs: "src/microrl_lcs/envs/**, src/microrl_lcs/lcs/**, src/microrl_lcs/agents/**"
---

# RL, Fluid Physics & LCS Rules

- Use SI units from Shadden & Taylor (2008) PMC3886852: `rho = 1060 kg/m^3`, `mu = 0.004 Pa*s` (`nu = 3.7736e-6 m^2/s`). Explicitly compute `Re`, `Wo`, `St`, and `Pe` for every environment configuration.
- Document simplifications explicitly: rigid walls (no FSI), Newtonian baseline (note hematocrit/Fåhræus–Lindqvist shear-thinning for microvessels), 2D retinal projection (with optional parabolic Poiseuille depth profile).
- FTLE sign convention: forward `tau > 0` exposes **repelling** LCS; backward `tau < 0` exposes **attracting** LCS. Stop advection on domain exit and compute FTLE using elapsed time until exit.
- Enforce ABF physics: continuous throttle `u in [0, 1]` scaling amplitude and frequency (not bang-bang only), viscous step-out frequency cap, actuator latency buffer, and RBC stochastic kicks (`0x–30x` scale).
- Multi-objective reward: progress + arrival bonus - time penalty - `lambda_E * B^2` - `lambda_pns * dB/dt_excess`. Avoid drifting incentives.
- Always implement Gymnasium API compliance (`check_env`) and keep `double_gyre` analytically divergence-free (`|div v| < 1e-10`).
- Support all observability tiers: `blind_local`, `eulerian_v`, `local_ile`, `ftle_prescan`, `ftle_oracle`, `phase_space`.
