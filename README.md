# SurfBlood-LCS: Surfing Bloodstream "Space Highways" for Low-Energy Microrobot Drug Delivery

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Compute: Tesla T4 Verified](https://img.shields.io/badge/GPU%20Runs-Tesla%20T4%20(Colab%20%2B%20Kaggle)-F9AB00?logo=googlecolab&logoColor=white)
![CAD: OpenCASCADE / No Blender](https://img.shields.io/badge/CAD-build123d%20(No%20Blender)-0284c7)
![Safety: FDA / ICNIRP dB/dt](https://img.shields.io/badge/Safety-FDA%20%2F%20ICNIRP%20dB%2Fdt-dc2626)
![Visuals: 55-Image Atlas + GIFs](https://img.shields.io/badge/Visuals-55--Image%20Atlas%20%2B%20GIFs-7c3aed)

## 1. 30-Second Pitch
Fighting pulsatile blood flow at full magnetic thrust wastes coil Joule power ($I^2R$), heats windings, and pushes `1 kHz / 4 mT` rotating fields to **25.13 T/s** peak `dB/dt`—exceeding legacy `20 T/s` normal-mode limits and consuming **91.3%** of the first-order `27.52 T/s` hyperbolic normal-mode threshold. **SurfBlood-LCS** teaches magnetic helical microrobots (ABFs) to **surf attracting Lagrangian Coherent Structure (LCS) "space highways"** via **continuous variable-throttle RL (`u ∈ [0, 1]`)**, lowering *both* Joule power and peak `dB/dt` simultaneously.

![SurfBlood-LCS Executive Graphical Abstract](results/figures/atlas_55/FIG-29_graphical_abstract.png)

## 2. Verified Tesla T4 GPU Benchmark Results (`COLAB_FULL_5SEED` + `KAGGLE STAGE-2`)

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

### C. Noise-Curriculum Recovery (`OUT-24` / `OUT-37`, `0× → 30×` RBC Noise)
- At **`20×` RBC noise**: Zero-noise-trained `SAC` dropped to `65.0%`, while **`SAC_NoiseCurr` recovered to `90.0%` arrival** at **`51.74` J** (vs Greedy `129.12` J, **60% savings**) and **`10.01 T/s` RMS `dB/dt`**.
- At **`30×` RBC noise**: **`SAC_NoiseCurr` = `85.0%` arrival** at **`47.91` J** (vs Greedy `131.36` J, **63.5% savings**) and **`10.48 T/s` RMS `dB/dt`**.

### D. `λ_E` Pareto Phase Transition (`OUT-21`, Trained `SAC`)
| `λ_E` | Arrival % | Median Time (s) | Joule Proxy | Duty Cycle % | Peak `dB/dt` (T/s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 100.0 | 5.45 | 63.480 | 99.55 | 25.13 |
| 0.20 | 100.0 | 7.05 | 27.389 | 87.39 | 25.13 |
| 0.50 | 100.0 | 9.25 | 12.886 | 45.95 | 25.13 |
| 1.00 | 100.0 | 11.05 | 7.547 | 22.59 | 20.46 |
| **2.00** | **100.0** | **11.85** | **6.051** | **14.61** | **12.75** |

### E. Pulsatile Bifurcation, Hardware Stress, Swarm & Real Retinal Masks
- **Bifurcation zero-shot (`OUT-40`)**: `100.0%` arrival on Healthy (`8.02 J`), 40% Stenosis (`8.18 J`), 35% Aneurysm (`8.01 J`), and High HR Pulsatility `PI=1.4` (`8.58 J`).
- **Actuator latency (`OUT-41`)**: `100.0%` arrival up to `240 ms` proxy lag. **Step-out clip (`OUT-42`)**: `86.7%` at `400 Hz`, `96.7%` at `600 Hz`, `100.0%` at `800–1200 Hz`.
- **10-ABF cooperative swarm (`OUT-43`)**: `90%` delivery, final dispersion `0.073`.
- **Real clinical retinal fetch (`OUT-08` / `OUT-03`)**: `DRIVE` (`80` files → real 24-node skeleton graph) and `CHASE_DB1` (`56` files) extracted directly on Kaggle GPU; `STARE` returned 0 image matches in that mirror (tracked honestly in `OUT-08_real_retinal_fetch_audit.csv`).

![Hero Animation: Greedy Fighter vs. SAC Highway Surfer](results/gpu_stage2/figures/OUT-26_hero_greedy_vs_sac_animation.gif)

## 3. 5-Minute Quickstart
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,data]"
.venv/bin/python scripts/fetch_data.py --synthetic-only
.venv/bin/pytest tests/                     # 18/18 passing
.venv/bin/python scripts/run_smoke.py       # offline smoke generator (OUT-01..OUT-60)
.venv/bin/python study_pdfs/build_pdfs.py   # builds Vol 01..Vol 06 PDFs (OUT-57)
.venv/bin/streamlit run app/Home.py         # launches 7-tab interactive lab
```

## 4. Blender-Free CAD & Electromagnetic Setup
- **Zero Blender dependency.** Parametric solids (`CAD-01` helical ABF, `CAD-02` Murray's-law bifurcation chip + PDMS mold, `CAD-03` DRIVE retinal phantom, `CAD-04` 3-axis Helmholtz / 8-coil rig) export validated STLs (`results/cad/`; exact OpenCASCADE `.step` available with optional `build123d` extra).
- **`magpylib` v6.3.0** (SI meters → Tesla converted cleanly to mT) yields **10.572 mT** center field, **93.36%** uniformity, and **0.0564 T/m** mean gradient across the 100 mm ROI.
- Optional `CAD-05` FreeCAD FEM macro: `results/cad/cad05_freecad_fem_macro.py`.

## 5. Dataset Provenance & Non-Redistribution Table
| Dataset | Source / Citation | License | Tracked in Git? |
| --- | --- | --- | --- |
| DRIVE | Staal et al. (2004), HF `Zomba/DRIVE-...` | Custom academic | NO (gitignored; offline fallback + Kaggle fetch verified) |
| STARE | Hoover et al. (2000), HF `Zomba/STARE-...` | Custom academic | NO |
| CHASE_DB1 | Fraz et al. (2012), HF `Zomba/CHASE_DB1-...` | Custom academic | NO (Kaggle fetch verified: 56 files) |
| HRF | Budai et al. (2013), FAU Erlangen | Custom academic | NO |
| FIVES | Jin et al. (2022), 800 images (4 conditions) | **CC-BY-4.0** | NO (URL adapter wired) |
| RAVIR | Hatamizadeh et al. (2022) artery/vein | Verify upstream | NO |

## 6. Visual Atlas, Study PDFs, App & Cloud Pipelines
- **55-Image Novel Scientific Atlas**: `results/figures/atlas_55/FIG-01_*.png` through `FIG-55_atlas_contact_sheet.png` (Okubo-Weiss, Cauchy-Green eigenvectors, neural `cFTLE` breathing, policy divergence/curl/stiffness, `12×2` autograd saliency, `dB/dt` operating plane, 5-axis radar, Fåhræus–Lindqvist curve, 3-slice Magpylib).
- **Stage-2 Real GPU Visuals & Animated GIF**: `results/gpu_stage2/figures/` (`OUT-03` real masks, `OUT-24` noise curriculum, `OUT-26` GIF, `OUT-31` exact neural `cFTLE`, `OUT-34` autograd saliency, `OUT-35` trained Pareto frontier).
- **6-Volume Team Study PDFs (`results/study_pdfs/`, `OUT-57`)**: Vol 01 (Intuition & Glossary) through Vol 06 (FDA/ICNIRP Safety + **40-Question Viva Bank**).
- **7-Tab Interactive Streamlit App (`app/Home.py`)** + **6 Colab Notebooks (`notebooks/00_`–`05_`)**.

## 7. Biomedical Safety Disclaimer & Translational Scope
All magnetic safety figures reference **device-level analogies only** (FDA June 2014 Docket `FDA-2020-D-0957`, AAPM 2002 legacy MRI `dB/dt` slides, ICNIRP 2009 static & 2020 RF guidelines)—**NOT clinical clearance**. At `1 kHz`, PNS (`dB/dt`) dominates over GHz RF SAR. ICNIRP `1 Hz–100 kHz` and unextracted constants from `arXiv:2404.02171v2` remain marked `TODO_VERIFY_FROM_PDF`. Unmodeled constraints: immune clearance, biodegradability, hemolysis shear limits, compliant FSI walls, and non-Newtonian capillary hematocrit effects.

## 8. Repository Map & Contributing
- `src/microrl_lcs/` (`envs`, `lcs`, `agents`, `cad`, `emag_safety`, `eval`, `viz`), `configs/`, `.agents/` (rules + skills, no deprecated workflows), `docs/`, `notebooks/` (`00_`–`05_`), `scripts/` (`colab_stage2/`, `colab_stage3/`, `build_kaggle_bundle.py`), `study_pdfs/`, `app/`, `tests/`, `results/`.
- Commits follow Conventional Commits (`feat:`, `fix:`, `exp:`, `cad:`, `docs:`). Run `scripts/push_check.py` before pushing.

## 9. Dual License Matrix
- **Original source code**: MIT (`LICENSE`). **Original docs & study PDFs**: CC-BY-4.0. **External retinal datasets**: Upstream academic terms (raw non-CC-BY images excluded).

## 10. Citation (BibTeX)
```bibtex
@software{surfblood_lcs_2026,
  title={SurfBlood-LCS: Variable-Throttle RL, Controlled FTLE, and Safe Magnetic Actuation for Microrobot Bloodstream Navigation},
  author={SurfBlood-LCS Research Team},
  year={2026},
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
