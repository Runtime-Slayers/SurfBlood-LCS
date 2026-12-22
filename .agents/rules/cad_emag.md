---
trigger: glob
globs: "src/microrl_lcs/cad/**, src/microrl_lcs/emag_safety/**, tests/test_cad_*.py, tests/test_safety_*.py"
---

# CAD-as-Code & Electromagnetic Safety Rules

- **NO Blender**. Pure Python OpenCASCADE BREP CAD-as-code (`build123d` when installed, with watertight trimesh/analytic BREP-equivalent STL/GLB fallback documented honestly in `docs/CAD_DECISIONS.md`), `gmsh`/`cadgmsh`, and `magpylib>=6.3`.
- **Kernel Scale Hygiene**: Model microscale `CAD-01` in numeric **micrometers (`1 unit = 1 µm`, `scale_to_mm = 0.001`)**, exporting both native `µm` and `1000×` magnified display `mm` models. Model `CAD-02`, `CAD-03`, and `CAD-04` directly in **millimeters (`mm`)**.
- **Single Source of Truth**: Read all parametric dimensions, materials, coil specs, and safety limits from `configs/cad_params.yaml`.
- **Magpylib v6 API**: Always use SI meters (`m`) and convert returned Tesla (`T`) to `mT` (`* 1e3`). Verify 1-axis Helmholtz center field matches `(4/5)^(3/2) * mu_0 * N * I / R` within `0.5%`.
- **Biomedical Safety**: Device-level engineering analogies ONLY (NOT clinical clearance). Distinguish **peak `|dB/dt|`**, **vector-norm RMS `|dB/dt|`**, and **single-axis scalar RMS `dB/dt`**. `1 kHz` sits below the `100 kHz–300 GHz` ICNIRP RF SAR regime so PNS `dB/dt` dominates.
