---
title: 'SurfBlood-LCS: A Python Framework for Variable-Throttle Microrobot Navigation, Neural cFTLE, and Magnetic Safety Auditing'
tags:
  - Python
  - reinforcement learning
  - microrobotics
  - Lagrangian coherent structures
  - biomedical engineering
  - electromagnetics
  - CAD
authors:
  - name: Boddu Saran
    orcid: 0009-0006-4010-050X
    corresponding: true
    affiliation: 1
  # Add any Runtime-Slayers co-authors below:
  # - name: Co-Author Name
  #   orcid: 0000-0000-0000-0000
  #   affiliation: 1
affiliations:
  - name: Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Coimbatore, India
    index: 1
date: 25 December 2026
bibliography: paper.bib
---

# Summary

`SurfBlood-LCS` (`microrl_lcs`) is an open-source Python research framework for simulating, training, and auditing magnetic helical microrobots (artificial bacterial flagella, ABFs) navigating pulsatile bloodstreams. Rather than fighting blood flow at constant maximum magnetic thrust—which wastes coil Joule power ($I^2 R$) and drives high peak $dB/dt$—`SurfBlood-LCS` provides Gymnasium-compatible environments and continuous variable-throttle reinforcement learning (PPO, SAC, TD3) that teach microrobots to surf attracting Lagrangian Coherent Structure (LCS) pathways. The package integrates flow diagnostics, closed-loop neural controlled Finite-Time Lyapunov Exponent (cFTLE) analysis, Blender-free 3D parametric CAD and Gmsh meshing, Magpylib v6.3 electromagnetic field modeling, FDA/AAPM/ICNIRP $dB/dt$ safety auditing, and an 8-tab interactive Streamlit lab.

# Statement of need

Research on magnetically actuated microswimmers in vascular flows typically relies on disconnected toolchains: fluid dynamics solvers for LCS extraction [@shadden2008cardiovascular], specialized reinforcement learning or discrete-loss optimal control scripts for microswimmer navigation [@amoudruz2025optimal; @karnakov2025discrete], proprietary CAD/FEM software for coil and microfluidic phantom design, and separate calculations for peripheral nerve stimulation ($dB/dt$) and coil thermal limits.

`SurfBlood-LCS` bridges these domains in a single reproducible Python package (`src/microrl_lcs`). It enables biomedical engineers, robotics researchers, and fluid dynamicists to benchmark energy- and safety-aware control policies across analytical flows (double-gyre, Murray bifurcations) and clinical retinal vessel graphs, while directly coupling policy throttle schedules to 3D electromagnetic coil geometry and device-level $dB/dt$ safety margins.

# Key Functionality

`SurfBlood-LCS` is organized into seven core submodules inside `src/microrl_lcs/`:

- **Environments (`envs`)**: SI-unit pulsatile blood-flow engines ($\rho = 1060\ \mathrm{kg/m^3}$, $\mu = 0.004\ \mathrm{Pa\cdot s}$), heavy-tailed red blood cell (RBC) collision noise, variable-throttle ABF dynamics ($u \in [0, 1]$ with step-out frequency caps and FIFO latency), double-gyre and Murray bifurcation geometries, and retinal vessel mask-to-Poiseuille graph converters.
- **LCS & Neural cFTLE (`lcs`)**: RK4 exit-time forward/backward FTLE, instantaneous Lyapunov exponent (iLE), Lagrangian-averaged vorticity deviation (LAVD), trajectory rotation average (TRA), ridge extraction, and closed-loop neural cFTLE phase-space barrier analysis.
- **Agents (`agents`)**: Baseline controllers (Passive, Greedy, Discrete-Loss MPC, HighwaySurfer), Stable-Baselines3 wrappers for variable-throttle PPO, SAC, and TD3, and multi-robot swarm hooks.
- **Blender-Free 3D CAD (`cad`)**: Parametric OpenCASCADE-based STL/STEP generators for helical ABF microrobots (`CAD-01`), Murray bifurcation chips and Gmsh tetrahedral CFD meshes (`CAD-02`), extruded retinal phantoms (`CAD-03`), 8-coil OctoMag-style rigs (`CAD-04`), and structural/thermal audit macros (`CAD-05`).
- **Electromagnetics & Safety (`emag_safety`)**: Magpylib v6.3 3D magnetic field and gradient mapping coupled with device-level FDA/AAPM/ICNIRP $dB/dt$ and Joule thermal auditing.
- **Evaluation & Visualization (`eval`, `viz`, `app`)**: Multi-seed rollout runners, Pareto fronts, bootstrap confidence intervals, Wilcoxon signed-rank and Cliff's $\delta$ statistics, deterministic figure generators, and an 8-tab Streamlit dashboard (`app/Home.py`) with interactive 3D CAD viewing.

![SurfBlood-LCS 4-panel solid CAD and electromagnetic safety showcase.](../results/figures/CAD_4panel_solid_showcase.png)

# Verification and Availability

`SurfBlood-LCS` is distributed on GitHub under the MIT license for source code (CC-BY-4.0 for documentation) and supports Python 3.11+. The repository includes an 18-test `pytest` suite (`tests/`) covering flow invariants, Gymnasium API compliance, FTLE computation, CAD validation, and $dB/dt$ safety checks, alongside automated CI (`ruff`, `pytest`, and offline smoke pipeline `scripts/run_smoke.py`), CodeQL, and REUSE compliance.

# Acknowledgements

The authors thank the Runtime-Slayers team at Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Coimbatore, for their support with testing, documentation, and reproducibility audits.

# References
