# SurfBlood-LCS Architecture Overview

## Layered Package Structure (`src/microrl_lcs/`)
- `envs/`: Gymnasium environments (`double_gyre.py`, `bifurcation.py`, `retinal_graph.py`), stochastic RBC perturbation engine (`rbc_noise.py`), ABF torque/step-out/lag dynamics (`abf_dynamics.py`), dimensionless numbers (`physics.py`), and offline synthetic retinal/cohort fallback generator.
- `lcs/`: `numbacs`-backed (with graceful pure-NumPy/SciPy fallback when Numba JIT is unavailable in sandbox) solvers for forward/backward FTLE, exit-time handling, Hessian/Steger hyperbolic ridges, iLE, LAVD, TRA, active cFTLE, and finite-thrust phase-space barriers `gamma(t)`.
- `agents/`: Passive tracer, Greedy target-seeker, Constant-thrust V-RACER proxy, Deterministic discrete-loss/shooting-MPC benchmark (`arXiv:2506.15902` spirit), Variable-throttle PPO/SAC/TD3 (`stable-baselines3`), and DS-PPO multi-swimmer prototype hook.
- `cad/`: Blender-free parametric OpenCASCADE `build123d` assemblies (`abf.py`, `bifurcation_chip.py`, `retinal_phantom.py`, `coil_rig.py`), tetrahedral mesh QA (`mesh_gmsh.py`), and optional FreeCAD FEM macro (`freecad_fem_macro.py`).
- `emag_safety/`: `magpylib` 3-axis Helmholtz + 8-coil OctoMag-style field calculator, torque `m x B`, force `grad(m.B)`, Joule power `I^2 R`, thermal rise estimate, and FDA/AAPM/ICNIRP peak vs. vector-norm RMS vs. scalar RMS `dB/dt` auditor.
- `eval/`: Multi-objective 5-axis Pareto frontier, noise/latency/step-out sweeps, zero-shot cohort transfer matrix, paired Wilcoxon signed-rank tests, Cliff's delta, bootstrap 95% CIs, and failure-mode autopsy.
- `viz/`: Deterministic generators mapped 1:1 to `OUT-01`–`OUT-60`, plus replay NPZ bundle and HTML hero poster (`OUT-60`).
