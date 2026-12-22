# CAD Suite Build State (`CAD_STATE.md`)

- **Stage**: ALL STAGES (0–6) COMPLETE & VERIFIED
- **Suite Runtime**: `scripts/run_cad_suite.py --stage all --quick` -> **15.4 s** (`OK`)
- **Verified Checks**:
  - `CAD-01`: `valid=True`, `vol=107.28 um^3` (Bishop parallel-transport helix), `CR@12um=0.417` (SAFE), corkscrew animation (`MP4`+`GIF`)
  - `CAD-02`: `valid=True`, `vol=72.86 uL`, mold err `0.0`, exploded animation, **real Gmsh v4.1 (`5.0.0`)** healthy `3,011` tets (`minSICN=0.2681`, all positive Jacobians)
  - `CAD-03`: `valid=True`, `1` connected component, `vol=46.67 uL`, interactive Plotly 3D HTML (`[SYNTHETIC_FALLBACK]`)
  - `CAD-04`: `0` overlaps vs ROI/objective/neighbor coils, **Helmholtz analytical err = `0.0000%`**, `P_75C=1247.21 W`, rotating `B(t)` animation, interactive 3D Magpylib HTML
  - `CAD-05`: RPC offline -> analytical fallback `SF=146.2x` vs Al 6061-T6 (`276 MPa`)
- **Showcase**: `results/cad/cad_showcase.html` (live JS `dB/dt` + Joule calculator) & `app/cad_page.py`
- **Tests**: `pytest tests/test_cad_valid.py tests/test_safety_dbdt.py` -> **4/4 passed**
