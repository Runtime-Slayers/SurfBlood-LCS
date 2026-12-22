# SurfBlood-LCS CAD & Electromagnetic Architecture (`CAD_ARCHITECTURE.md`)

- **Zero Blender**: Pure Python parametric CAD-as-code (`trimesh` + `gmsh` 5.0 + `magpylib>=6.3`, plus optional OpenCASCADE `build123d` & FreeCAD 1.1 CalculiX FEM).
- **Scale Hygiene**:
  - `CAD-01` (Helical ABF): native **micrometers (`1 CAD unit = 1 µm`, `scale_to_mm = 0.001`)** + `display_mm` GLB/STL exports.
  - `CAD-02` (Murray's-law bifurcation chip, PDMS mold & 3 pathology variants), `CAD-03` (extruded DRIVE retinal phantom), `CAD-04` (8-coil OctoMag-style rig + Helmholtz pair): native **millimeters (`mm`)**.
- **Verification**:
  - `CAD-04` collision audit checks all 8 coils vs. `100 mm` ROI sphere, top `34 mm Ø` microscope objective cylinder, and neighbor coils (`overlaps == 0`).
  - `Magpylib` v6.3 analytical Helmholtz check enforces `< 0.5%` relative error vs. `(4/5)^(3/2) * mu_0 * N * I / R`.
  - Real `Gmsh` v4.1 tetrahedral CFD meshing applies `Distance` + `Threshold` refinement around the bifurcation apex and asserts all elements have positive Jacobian.
- **Interactive Outputs**:
  - `results/cad/cad_showcase.html` (dark-slate self-contained browser dashboard with live vanilla-JS `dB/dt` & Joule calculator).
  - `app/cad_page.py` (`streamlit run app/cad_page.py`).
  - `results/cad/interactive/OUT-50_emag_magpylib_bfield_3d.html` and `cad03_drive_phantom_3d.html`.
- **Limitations**: Unextracted `arXiv:2404.02171v2` constants (`head_diameter_um`, `helix_pitch_um`, `magnetic_moment_Nm_per_T`) are flagged `TODO_VERIFY_FROM_PDF` in `configs/cad_params.yaml`. `CAD-03` uses procedural Murray fallback (`[SYNTHETIC_FALLBACK]`) until raw DRIVE masks are staged locally under `data/raw/`. Safety thresholds are device-level analogies (NOT clinical clearance).
