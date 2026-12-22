---
name: cad-validate
description: Build, validate, render, mesh, and export parametric OpenCASCADE BREP solids (CAD-01..CAD-04) without Blender using build123d and cadgmsh.
---

# CAD Validate Skill

1. Read parametric dimensions from `configs/cad_coil_safety.yaml`.
2. Build CAD-01 (ABF microrobot), CAD-02 (Murray's-law bifurcation chip + PDMS mold), CAD-03 (DRIVE retinal phantom), and CAD-04 (3-axis Helmholtz / 8-coil rig).
3. Check solid validity (positive volume, bounding box, manifoldness, capillary clearance ratio, printability wall thickness).
4. Export STEP + STL + orthographic PNG previews into `results/cad/`.
5. Run `pytest tests/test_cad_valid.py tests/test_safety_dbdt.py` and record BOM/checks in `results/tables/docs_cad_bom_and_validation.csv`.
