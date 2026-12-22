# SurfBlood-LCS: Surfing Bloodstream "Space Highways" for Low-Energy Microrobot Drug Delivery

<!-- STANDARDS_BADGES_START -->
[![CI](https://github.com/Runtime-Slayers/SurfBlood-LCS/actions/workflows/ci.yml/badge.svg)](https://github.com/Runtime-Slayers/SurfBlood-LCS/actions/workflows/ci.yml)
[![CodeQL](https://github.com/Runtime-Slayers/SurfBlood-LCS/actions/workflows/codeql.yml/badge.svg)](https://github.com/Runtime-Slayers/SurfBlood-LCS/actions/workflows/codeql.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/Runtime-Slayers/SurfBlood-LCS/badge)](https://scorecard.dev/viewer/?uri=github.com/Runtime-Slayers/SurfBlood-LCS)
[![fair-software.eu (3/5)](https://img.shields.io/badge/fair--software.eu-%E2%97%8F%20%20%E2%97%8F%20%20%E2%97%8B%20%20%E2%97%8F%20%20%E2%97%8B-yellow)](https://fair-software.eu)
[![REUSE status](https://api.reuse.software/badge/github.com/Runtime-Slayers/SurfBlood-LCS)](https://api.reuse.software/info/github.com/Runtime-Slayers/SurfBlood-LCS)
[![codecov](https://codecov.io/gh/Runtime-Slayers/SurfBlood-LCS/graph/badge.svg)](https://codecov.io/gh/Runtime-Slayers/SurfBlood-LCS)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Runtime-Slayers/SurfBlood-LCS/blob/main/notebooks/00_setup_and_fetch_data.ipynb)
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/Runtime-Slayers/SurfBlood-LCS/HEAD)
<!-- ZENODO_DOI_BADGE -->
<!-- SWHID_BADGE -->
<!-- RRID_BADGE -->
<!-- BIOTOOLS_BADGE -->
<!-- OSF_BADGE -->
<!-- OPENSSF_BEST_PRACTICES_BADGE -->
<!-- READTHEDOCS_BADGE -->
<!-- PREPRINT_OR_JOSS_BADGE -->
<!-- STANDARDS_BADGES_END -->

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Compute: Tesla T4 Verified](https://img.shields.io/badge/GPU%20Runs-Tesla%20T4%20(Colab%20%2B%20Kaggle)-F9AB00?logo=googlecolab&logoColor=white)
![CAD: OpenCASCADE / No Blender](https://img.shields.io/badge/CAD-build123d%20%2F%20STL%20(No%20Blender)-0284c7)
![Safety: FDA / ICNIRP dB/dt](https://img.shields.io/badge/Safety-FDA%20%2F%20ICNIRP%20dB%2Fdt-dc2626)
![Visuals: 55-Image Atlas + GIF](https://img.shields.io/badge/Visuals-55--Image%20Atlas%20%2B%20GIF-7c3aed)

## 1. 30-Second Pitch
Fighting pulsatile blood flow at full magnetic thrust wastes coil Joule power ($I^2R$), heats windings, and pushes `1 kHz / 4 mT` rotating fields to **25.13 T/s** peak `dB/dt`—exceeding legacy `20 T/s` normal-mode limits and consuming **91.3%** of the first-order `27.52 T/s` hyperbolic normal-mode threshold. **SurfBlood-LCS** teaches magnetic helical microrobots (ABFs) to **surf attracting Lagrangian Coherent Structure (LCS) "space highways"** via **continuous variable-throttle RL (`u in [0, 1]`)**, lowering *both* Joule power and peak `dB/dt` simultaneously.

![SurfBlood-LCS Executive Graphical Abstract](results/figures/atlas_55/FIG-29_graphical_abstract.png)

---

## 2. System Architecture & Research Flowcharts (Mermaid)

### 2.1 End-to-End SurfBlood-LCS Pipeline
```mermaid
flowchart LR
    A["Clinical Retinal Masks (DRIVE, CHASE_DB1, STARE)"] --> B["Skeletonization & Poiseuille Graph"]
    A2["Analytical Flows (Double-Gyre, Murray Bifurcation)"] --> C["SI Flow Field Engine (rho=1060, mu=0.004)"]
    B --> C
    C --> D["LCS Diagnostics (FTLE, iLE, LAVD, TRA)"]
    C --> E["RBC Noise (0x-30x) & ABF Actuator (u in 0..1)"]
    D --> F["Variable-Throttle RL (PPO, SAC, TD3)"]
    E --> F
    F --> G["Closed-Loop Neural cFTLE & Autograd Saliency"]
    F --> H["Pareto, Latency & Step-Out Stress Audits"]
    I["Blender-Free 3D CAD (CAD-01..CAD-04)"] --> J["Magpylib v6.3 3D Field & Gradient Maps"]
    J --> K["FDA / AAPM / ICNIRP dB/dt & Thermal Safety"]
    K --> F
    G --> L["55-Image Atlas, 7 Study PDFs & 8-Tab App"]
    H --> L
```

### 2.2 Variable-Throttle RL & Clinical `dB/dt` Safety Control Loop
```mermaid
flowchart TD
    S["State s_t (pos, goal bearing, flow v, phase, iLE, bwd_FTLE, ridge_dist)"] --> P["Policy Actor (SAC / PPO / TD3)"]
    P --> A["Continuous Action a_t = (ax, ay) in -1..1"]
    A --> U["Throttle u = min(1, norm(a_t))"]
    U --> B["Scale Both B = u * 4 mT and f = u * 1 kHz"]
    B --> SO["Step-Out Cap (f <= f_stepout) & FIFO Lag Buffer"]
    SO --> ENV["RK2 Advection + Blood Flow + Heavy-Tailed RBC Kick"]
    B --> SAF["Compute Peak dB/dt = 2*pi*f*B & Joule Proxy B^2*dt"]
    SAF --> REW["Reward: progress + arrival - time - lambda_E*B^2 - lambda_pns*excess"]
    ENV --> REW
    REW --> P
    ENV --> S
```

### 2.3 Microrobot Highway-Surfing Behavior State Machine
```mermaid
stateDiagram-v2
    [*] --> HighwayEntry
    HighwayEntry --> PassiveCoast : "Aligned with attracting FTLE corridor"
    PassiveCoast --> SaddlePulse : "Approaching hyperbolic saddle or fork"
    SaddlePulse --> TargetBranch : "Correct separatrix breached"
    SaddlePulse --> VortexEscape : "RBC kick pushes into elliptic trap"
    VortexEscape --> PassiveCoast : "Short magnetic pulse breaches gamma(t)"
    TargetBranch --> PassiveCoast : "Ride laminar daughter jet"
    TargetBranch --> [*] : "Arrived at distal lesion target"
```

### 2.4 Closed-Loop Neural `cFTLE` & Phase-Space Barrier Workflow
```mermaid
flowchart LR
    M["Trained SAC_NoiseCurr Actor"] --> CL["Closed-Loop Velocity: v_flow(x,t) + v_policy(x,t)"]
    BG["Passive Flow: v_flow(x,t)"] --> RK4A["RK4 Flow-Map Integrator (Exit-Time Clamped)"]
    CL --> RK4B["RK4 Flow-Map Integrator (Closed-Loop)"]
    RK4A --> CG1["Cauchy-Green Tensor S -> Passive FTLE"]
    RK4B --> CG2["Cauchy-Green Tensor S -> Active cFTLE"]
    CG1 --> DIF["Separatrix Shift Map: cFTLE - Passive FTLE"]
    CG2 --> DIF
    DIF --> INS["Verify Ridge Straightening & Low-Thrust Corridors"]
```

### 2.5 Retinal Mask-to-Poiseuille Graph & Zero-Shot Transfer Pipeline
```mermaid
flowchart LR
    RAW["Fundus Manual Binary Mask"] --> EDT["Euclidean Distance Transform (Radius Map)"]
    RAW --> SKL["Morphological Skeletonization"]
    EDT --> G["Directed Vascular Graph (r, L)"]
    SKL --> G
    G --> KIR["Kirchhoff Conductance Solve (R = 8*mu*L / pi*r^4)"]
    KIR --> VEL["Continuous Velocity Field (Parabolic Depth Profile)"]
    VEL --> ZS["Zero-Shot Eval: DRIVE, STARE, CHASE_DB1, HRF, FIVES"]
```

### 2.6 Blender-Free CAD-to-Electromagnetics-to-Safety Workflow
```mermaid
flowchart TD
    YML["configs/cad_coil_safety.yaml (Parametric Dimensions)"] --> C1["CAD-01: Helical ABF Microrobot"]
    YML --> C2["CAD-02: Murray Law Bifurcation Chip & Mold"]
    YML --> C3["CAD-03: Extruded DRIVE Retinal Phantom"]
    YML --> C4["CAD-04: 3-Axis Helmholtz / 8-Coil Rig"]
    C1 --> STL["Watertight STL Exports (No Blender)"]
    C2 --> STL
    C2 --> MSH["OUT-49: Tetrahedral Mesh QA Report"]
    C3 --> STL
    C4 --> MAG["Magpylib v6.3 (SI m -> T -> mT, 100 mm ROI)"]
    MAG --> FLD["OUT-50: |B|, |grad B|, Torque & Force Maps"]
    MAG --> THM["OUT-51 & OUT-52: dB/dt & 41C Thermal Audit"]
    STL --> APP["8-Tab Streamlit App (Interactive 3D Mesh3d Viewer)"]
    C4 --> FEM["CAD-05: Optional FreeCAD FEM Macro"]
```

### 2.7 Multi-Compute Execution Sequence (Local ↔ Colab T4 ↔ Kaggle T4)
```mermaid
sequenceDiagram
    participant L as Local Workspace (macOS)
    participant C as Google Colab (Tesla T4)
    participant K as Kaggle GPU (Tesla T4)
    participant G as GitHub (Runtime-Slayers)
    L->>L: Build src/, configs/, tests/ & --smoke (18/18 pytest)
    L->>C: Push self-contained 5-seed notebook (colab-proxy-mcp)
    C-->>L: surfblood_colab_results.zip (OUT-54, OUT-53, OUT-37, OUT-50)
    L->>K: Push Stage 2-3 bundle (private GPU kernel)
    K-->>L: surfblood_stage2_results.zip + surfblood_55_image_atlas.zip
    L->>L: Rebuild 7 Study PDFs, 3D CAD renders & 8-tab app
    L->>G: push_check.py PASSED -> Push clean main branch
```

### 2.8 Four-Paper PhD Dissertation Roadmap
```mermaid
flowchart LR
    P1["Paper 1: Variable-Throttle Pulse-and-Coast RL vs V-RACER & MPC"] --> P2["Paper 2: Bio-Vascular Neural cFTLE & Phase-Space Barriers"]
    P2 --> P3["Paper 3: Zero-Shot Cross-Cohort Retinal & Pathology Transfer"]
    P3 --> P4["Paper 4: Blender-Free CAD, Magpylib Safety & Multi-ABF Swarm"]
```

---

## 3. Blender-Free 3D CAD, Real Gmsh v4.1 & Magpylib v6.3 Suite (`CAD-01`–`CAD-05`)

> **Zero Blender dependency.** Run `python scripts/run_cad_suite.py --stage all` to regenerate all 5 parametric assemblies, real **Gmsh v4.1 (`5.0.0`)** apex-refined tetrahedral CFD meshes, **Magpylib v6.3** (`0.0000%` Helmholtz analytical error!), 3 physics animations, dimensioned 4-view blueprints, and the self-contained interactive browser dashboard **[`results/cad/cad_showcase.html`](results/cad/cad_showcase.html)** (with a live JavaScript `dB/dt` & Joule Heat calculator!). Also run `streamlit run app/cad_page.py`.

| CAD ID | Assembly | Validation & Real Engineering Metrics | Interactive / File Links |
| --- | --- | --- | --- |
| **CAD-01** | Helical ABF Microrobot (native `µm` scale) | `valid=True`, Vol=`107.28 µm³`, `CR@12µm=0.417` (**SAFE**), 20-config RFT sweep | [`cad01_abf_default.glb`](results/cad/models/cad01_abf_default.glb) • [`Blueprint`](results/cad/blueprints/OUT-44_cad01_abf_blueprint.png) |
| **CAD-02** | Murray Bifurcation Chip, PDMS Mold & 3 Variants | `valid=True`, `72.86 µL`, Mold Err=`0.0`, **Gmsh 5.0**: `3,011` healthy / `3,562` aneurysm tets (all `detJac > 0`) | [`healthy.msh`](results/cad/meshes/cad02_healthy.msh) • [`Blueprint`](results/cad/blueprints/OUT-46_cad02_chip_and_mold_blueprint.png) |
| **CAD-03** | Extruded DRIVE Retinal Capillary Phantom | `valid=True`, `1` connected component, `46.67 µL` `[SYNTHETIC_FALLBACK]` | [`3D HTML`](results/cad/interactive/cad03_drive_phantom_3d.html) • [`Blueprint`](results/cad/blueprints/OUT-47_cad03_drive_phantom_blueprint.png) |
| **CAD-04** | 8-Coil OctoMag-Style Rig + Helmholtz Pair | **`0` ROI/objective/coil overlaps**, **Helmholtz err=`0.0000%`**, `P_75C=1,247.2 W` continuous | [`3D Magpylib HTML`](results/cad/interactive/OUT-50_emag_magpylib_bfield_3d.html) • [`Blueprint`](results/cad/blueprints/OUT-48_cad04_coil_rig_blueprint.png) |
| **CAD-05** | Coil-Frame Structural & Thermal Audit | RPC offline → analytical fallback: Al 6061-T6 **`SF=146.2×`**; forced-air 30% duty `52.4°C > 41°C` (**proves water cooling or variable-throttle RL is mandatory!**) | [`cad05_freecad_fem_macro.py`](results/cad/models/cad05_freecad_fem_macro.py) • [`BOM`](results/cad/bom_and_validation.md) |

### Dimensioned 4-View Blueprints & Physics Animations
| Blueprint | Animation |
| :---: | :---: |
| ![CAD-01 Blueprint](results/cad/blueprints/OUT-44_cad01_abf_blueprint.png) | ![CAD-01 Corkscrew Swim](results/cad/animations/cad01_abf_corkscrew_swim.gif) |
| ![CAD-02 Bifurcation Variants](results/cad/blueprints/OUT-46_cad02_chip_and_mold_blueprint.png) | ![CAD-02 Exploded Assembly](results/cad/animations/cad02_chip_exploded_view.gif) |
| ![CAD-04 8-Coil Blueprint](results/cad/blueprints/OUT-48_cad04_coil_rig_blueprint.png) | ![CAD-04 Rotating B-Field](results/cad/animations/cad04_rotating_bfield_rig.gif) |

### Quantitative Mesh, Electromagnetic & Safety Audits
| Real Gmsh v4.1 Mesh Quality (`OUT-49`) | Magpylib v6.3 8-Coil Field (`OUT-50`) |
| :---: | :---: |
| ![OUT-49 Gmsh Quality](results/cad/plots/OUT-49_cad02_gmsh_mesh_quality.png) | ![OUT-50 Magpylib Slices](results/cad/plots/OUT-50_emag_bfield_slices.png) |
| ![OUT-45 RFT Sweep](results/cad/plots/OUT-45_cad01_pitch_turns_tradeoff.png) | ![OUT-51 dB/dt 4-Mode Audit](results/cad/plots/OUT-51_safety_dbdt_fda_icnirp_audit.png) |

![OUT-52 Coil Thermal Margin](results/cad/plots/OUT-52_safety_joule_heat_thermal.png)

---

## 4. Verified Tesla T4 GPU Benchmark Results (`COLAB_FULL_5SEED` + `KAGGLE STAGE-2`)

### A. Multi-Seed Head-to-Head (`OUT-54`, Tesla T4, 5 seeds × 50 eps = `250` rollouts/RL policy)
| Policy | Episodes | Arrival % | Mean Reward | Median Time (s) | Joule Proxy (`∫B²dt`) | Duty Cycle % | Peak `dB/dt` (T/s) | Vec RMS `dB/dt` (T/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Passive | 50 | 0.0 | 0.04 | 20.0 | 0.000 | 0.0 | 0.00 | 0.00 |
| Greedy (`u=1.0`) | 50 | 100.0 | -14.82 | 6.7 | 107.200 | 100.0 | 25.13 | 25.13 |
| V-RACER Proxy (`u=1.0`) | 250 | 100.0 | -7.28 | 5.7 | 90.880 | 100.0 | 25.13 | 25.13 |
| Discrete-Loss MPC (`2506.15902`) | 25 | 100.0 | -15.25 | 14.9 | 123.587 | 100.0 | 13.03 | 13.03 |
| **PPO Variable-Throttle** | **250** | **100.0** | **+26.78** | **10.0** | **9.198** (*-89.9%*) | **35.1** | **6.28** (*-75.0%*) | **1.63** (*-93.5%*) |
| **SAC Variable-Throttle** | **250** | **100.0** | **+26.70** | **10.2** | **9.323** (*-89.7%*) | **34.1** | **7.84** (*-68.8%*) | **1.89** (*-92.5%*) |
| TD3 Variable-Throttle | 250 | 100.0 | +24.93 | 10.5 | 14.118 | 46.4 | 15.37 | 3.04 |

### B. Non-Degenerate 150-Episode Random-Start Stats (`OUT-53`, `5×` RBC Noise, Wilcoxon Signed-Rank)
- **`SAC_NoiseCurr` vs `Greedy`**: Arrival **`100.0%` vs `97.33%`** | Mean Joule **`33.775` vs `144.896`** (`Δ = -111.121`, **95% Bootstrap CI `[-122.172, -101.338]`**) | **Cliff's δ = `-0.9901`** | **`p = 2.49 × 10⁻²⁶`**.

### C. Noise-Curriculum Recovery (`OUT-24` / `OUT-37`), `λ_E` Transition (`OUT-21`) & Neural `cFTLE` (`OUT-31`)
| `λ_E` | Arrival % | Median Time (s) | Joule Proxy | Duty Cycle % | Peak `dB/dt` (T/s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 100.0 | 5.45 | 63.480 | 99.55 | 25.13 |
| 0.20 | 100.0 | 7.05 | 27.389 | 87.39 | 25.13 |
| 0.50 | 100.0 | 9.25 | 12.886 | 45.95 | 25.13 |
| 1.00 | 100.0 | 11.05 | 7.547 | 22.59 | 20.46 |
| **2.00** | **100.0** | **11.85** | **6.051** | **14.61** | **12.75** |

| Exact Closed-Loop Neural `cFTLE` | Noise-Curriculum Recovery |
| :---: | :---: |
| ![OUT-31 Exact Neural cFTLE](results/gpu_stage2/figures/OUT-31_true_neural_sac_cftle.png) | ![OUT-24 Noise Curriculum](results/gpu_stage2/figures/OUT-24_noise_curriculum_recovery.png) |

| Real Clinical Retinal Masks → Skeleton Graphs | 5-Axis Normalized Radar Dominance |
| :---: | :---: |
| ![OUT-03 Real Retinal Masks](results/gpu_stage2/figures/OUT-03_real_retinal_masks_to_graphs.png) | ![FIG-30 Radar](results/figures/atlas_55/FIG-30_radar_5axis.png) |

![Hero Animation: Greedy Fighter vs. SAC Highway Surfer](results/gpu_stage2/figures/OUT-26_hero_greedy_vs_sac_animation.gif)

---

## 5. 55-Image Novel Scientific Atlas (`results/figures/atlas_55/`)
![55-Image Atlas Highlights Contact Sheet](results/figures/atlas_55/FIG-55_atlas_contact_sheet.png)
- **Series A (`FIG-01`–`FIG-10`)**: Okubo-Weiss `Q`, vorticity, Cauchy-Green eigenvectors, forward/backward FTLE, saddle ridge profile, multi-horizon sharpening, `LAVD`, `TRA`, `iLE` error, residence time.
- **Series B (`FIG-11`–`FIG-18`)**: Exact neural `cFTLE`, 4-phase breathing, phase-space trap breach `γ(t)`, tailwind map, `hexbin` `u` vs FTLE, departure timing window, stochastic `cFTLE` std, energy potential landscape.
- **Series C (`FIG-19`–`FIG-28`)**: Policy vector field, 4-phase breathing, policy divergence/curl, throttle KDE, control stiffness, alignment polar rose, 35-start funnel bundle, `12×2` autograd saliency, divergence timeline.
- **Series D (`FIG-29`–`FIG-39`)**: Graphical abstract, 5-axis radar, telemetry ribbon, bars, `(B, f)` safe-zone plane, peak/vec-RMS/scalar-RMS bars, thermal margin, noise robustness, Pareto bubble, savings waterfall, `5×` noise violin.
- **Series E (`FIG-40`–`FIG-48`)**: Bifurcation pathology maps, wall shear envelope, bifurcation FTLE, cardiac pulse rose *(schematic)*, cohort fingerprint, zero-shot bars, Poiseuille `r⁻⁴` surge, 10-ABF swarm trajectories & CDF.
- **Series F (`FIG-49`–`FIG-55`)**: Magpylib 3-slice `|B|`, `|∇B|` force vectors, 3D coil geometry, ABF pitch×radius RFT map, Fåhræus–Lindqvist curve, lag×step-out operability *(analytical)*, contact sheet.

---

## 6. 5-Minute Quickstart
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,data]"
.venv/bin/python scripts/fetch_data.py --synthetic-only
.venv/bin/pytest tests/                     # 18/18 passing
.venv/bin/python scripts/run_smoke.py       # offline smoke generator (OUT-01..OUT-60)
.venv/bin/python scripts/build_study_pdfs.py  # builds all 7 Study PDFs directly in study_pdfs/
.venv/bin/streamlit run app/Home.py         # launches 8-tab interactive lab + 3D CAD viewer
```

---

## 7. Team Study PDF Library (`study_pdfs/`, 7 PDFs — Zero `.py` Files Inside)
| Volume | PDF File | Contents |
| --- | --- | --- |
| **Vol 01** | [`Vol_01_Kayaking_Through_Rapids_Intuition_Glossary.pdf`](study_pdfs/Vol_01_Kayaking_Through_Rapids_Intuition_Glossary.pdf) | Plain-language analogies, glossary, `FIG-29` graphical abstract |
| **Vol 02** | [`Vol_02_Deep_Dive_Amoudruz_2025_ABF_DPD.pdf`](study_pdfs/Vol_02_Deep_Dive_Amoudruz_2025_ABF_DPD.pdf) | ABF physics, Mirheo DPD, V-RACER, real `DRIVE`/`CHASE_DB1` masks |
| **Vol 03** | [`Vol_03_Shadden_Taylor_2008_LCS_Math.pdf`](study_pdfs/Vol_03_Shadden_Taylor_2008_LCS_Math.pdf) | Cauchy-Green tensor, FTLE exit-time math, LAVD/TRA |
| **Vol 04** | [`Vol_04_2024_2026_Frontier_Novelty_Blueprint.pdf`](study_pdfs/Vol_04_2024_2026_Frontier_Novelty_Blueprint.pdf) | Exact neural `cFTLE`, MPC `2506.15902`, 4-paper PhD arc |
| **Vol 05** | [`Vol_05_Hands_On_Code_CAD_Colab_Playbook.pdf`](study_pdfs/Vol_05_Hands_On_Code_CAD_Colab_Playbook.pdf) | Gymnasium MDP, SB3 tuning, CAD/Magpylib & 5-axis radar |
| **Vol 06** | [`Vol_06_Safety_Translation_40Q_Viva_Bank.pdf`](study_pdfs/Vol_06_Safety_Translation_40Q_Viva_Bank.pdf) | FDA/ICNIRP safety math + **40-Question Viva Bank** |
| **Vol 07** | [`Vol_07_Complete_Output_Atlas_CAD_and_GPU_Results_Guide.pdf`](study_pdfs/Vol_07_Complete_Output_Atlas_CAD_and_GPU_Results_Guide.pdf) | **Complete visual guide** to Series A–F, GPU tables & 3D CAD renders |

---

## 8. Biomedical Safety Disclaimer & Dataset Provenance
All magnetic safety figures reference **device-level analogies only** (FDA June 2014 Docket `FDA-2020-D-0957`, AAPM 2002 legacy MRI `dB/dt` slides, ICNIRP 2009 static & 2020 RF guidelines)—**NOT clinical clearance**. At `1 kHz`, PNS (`dB/dt`) dominates over GHz RF SAR. ICNIRP `1 Hz–100 kHz` and unextracted constants from `arXiv:2404.02171v2` remain marked `TODO_VERIFY_FROM_PDF`.

| Dataset | Source / Citation | License | Tracked in Git? |
| --- | --- | --- | --- |
| DRIVE | Staal et al. (2004), HF `Zomba/DRIVE-...` | Custom academic | NO (gitignored; Kaggle verified: 80 files) |
| STARE | Hoover et al. (2000), HF `Zomba/STARE-...` | Custom academic | NO |
| CHASE_DB1 | Fraz et al. (2012), HF `Zomba/CHASE_DB1-...` | Custom academic | NO (Kaggle verified: 56 files) |
| HRF | Budai et al. (2013), FAU Erlangen | Custom academic | NO |
| FIVES | Jin et al. (2022), 800 images (4 conditions) | **CC-BY-4.0** | NO (URL adapter wired) |
| RAVIR | Hatamizadeh et al. (2022) artery/vein | Verify upstream | NO |

---

## 9. Repository Tree & File Organization
```text
SurfBlood-LCS/
├── AGENTS.md                         # Lean always-on workspace rules (<= 10 KB)
├── CITATION.cff                      # Citation metadata matching BibTeX
├── LICENSE                           # MIT License (original code)
├── README.md                         # This documentation with Mermaid diagrams & CAD gallery
├── pyproject.toml                    # Pinned Python >=3.11 dependencies & ruff/pytest config
├── .github/workflows/ci.yml          # CI: ruff check + pytest + offline --smoke
├── .agents/
│   ├── rules/                        # rl_physics.md, cad_emag.md, outputs_stats.md, git_readme.md
│   └── skills/                       # fetch-datasets, cad-validate, build-study-pdfs, release-audit
├── configs/
│   ├── abf_base.yaml                 # ABF & Shadden-Taylor SI constants (TODO_VERIFY flags)
│   ├── cad_coil_safety.yaml          # Parametric CAD, coil rig & FDA/ICNIRP thresholds
│   ├── envs.yaml                     # Double-gyre, bifurcation & retinal env configs
│   └── rl_experiments.yaml           # PPO/SAC/TD3/V-RACER/MPC & obs-mode ablations
├── src/microrl_lcs/
│   ├── envs/                         # physics, rbc_noise, abf_dynamics, double_gyre, bifurcation, retinal_graph
│   ├── lcs/                          # ftle (RK4 exit-time, iLE, LAVD, TRA, ridges), cftle
│   ├── agents/                       # Passive, Greedy, MPC, HighwaySurfer, SB3 wrappers, swarm_hook
│   ├── cad/                          # Blender-free STL/STEP assemblies (CAD-01..04) & CAD-05 macro
│   ├── emag_safety/                  # Magpylib v6.3 (SI m->T->mT) & FDA/ICNIRP dB/dt auditor
│   ├── eval/                         # rollout runner, Pareto front, bootstrap CI, Wilcoxon, Cliff's delta
│   └── viz/                          # Deterministic OUT-01..OUT-60 figure & data generators
├── app/
│   └── Home.py                       # 8-tab interactive Streamlit lab + Plotly 3D CAD STL viewer
├── notebooks/                        # 00_ through 05_ Google Colab GPU notebooks
├── scripts/
│   ├── fetch_data.py                 # HF dataset downloader + splits.json contract + offline fallback
│   ├── run_smoke.py                  # Complete offline smoke pipeline
│   ├── build_notebooks.py            # Generates & validates notebooks 00_-05_
│   ├── build_kaggle_bundle.py        # Builds unattended Kaggle GPU Stage 2-3 bundle
│   ├── build_study_pdfs.py           # Compiles Vol 01..Vol 07 PDFs into study_pdfs/
│   ├── push_check.py                 # Secret scan, size check, notebook JSON & PDF audit
│   ├── colab_stage2/                 # Real masks, noise curriculum, neural cFTLE, pathology, GIF
│   └── colab_stage3/                 # 55-image novel scientific atlas (FIG-01..FIG-55)
├── study_pdfs/                       # 7 compiled PDFs directly here (Vol 01..Vol 07, zero .py!)
├── tests/                            # 18 pytest checks (flow invariants, Gym API, FTLE, CAD, dB/dt)
├── docs/                             # PROJECT_STATE, DECISIONS, LITERATURE_MATRIX, SAFETY_NOTES, MANIFEST
├── data/processed/splits.json        # Dataset provenance & checksum metadata (raw data gitignored)
└── results/
    ├── cad/                          # Validated binary STLs (CAD-01..04), .msh QA & CAD-05 macro
    ├── emag/                         # Magpylib v6.3 summary JSON
    ├── figures/                      # Base OUT-01..52 PNGs + CAD_4panel_solid_showcase.png
    │   └── atlas_55/                 # 55 distinct novel scientific PNGs (FIG-01..FIG-55)
    ├── gpu_stage2/                   # Real retinal masks, neural cFTLE, noise recovery & OUT-26 GIF
    ├── tables/gpu_full/              # 16 verified Tesla T4 GPU CSV/JSON result tables
    ├── data/OUT-55_replay_bundle.npz # Precomputed zero-compute Streamlit replay cache
    └── poster/                       # OUT-60 single-page HTML executive poster
```

---

## 10. Dual License Matrix & Citation (BibTeX)
- **Original source code**: MIT (`LICENSE`). **Original docs & study PDFs**: CC-BY-4.0. **External retinal datasets**: Upstream academic terms (raw non-CC-BY images excluded).

```bibtex
@software{surfblood_lcs_2026,
  title={SurfBlood-LCS: Variable-Throttle RL, Controlled FTLE, and Safe Magnetic Actuation for Microrobot Bloodstream Navigation},
  author={SurfBlood-LCS Research Team},
  year={2026},
  url={https://github.com/Runtime-Slayers/SurfBlood-LCS},
  license={MIT}
}
@article{amoudruz2025optimal,
  title={Optimal navigation of magnetic artificial microswimmers in blood capillaries with deep reinforcement learning},
  author={Amoudruz, Lucas and Litvinov, Sergey and Koumoutsakos, Petros},
  journal={arXiv preprint arXiv:2404.02171v2},
  year={2025}
}
@article{shadden2008cardiovascular,
  title={Characterization of Coherent Structures in the Cardiovascular System},
  author={Shadden, Shawn C. and Taylor, Charles A.},
  journal={Annals of Biomedical Engineering},
  year={2008},
  note={PMC3886852, PMID: 18437573}
}
@article{karnakov2025discrete,
  title={Optimal Navigation in Microfluidics via the Optimization of a Discrete Loss},
  author={Karnakov, Petr and Amoudruz, Lucas and Koumoutsakos, Petros},
  journal={arXiv preprint arXiv:2506.15902},
  year={2025}
}
```
