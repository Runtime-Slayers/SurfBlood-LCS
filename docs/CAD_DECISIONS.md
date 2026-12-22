# CAD Engineering Decisions Log (`CAD_DECISIONS.md`)

1. **Zero Blender anywhere**: Pure Python parametric CAD-as-code with `trimesh` + OpenCASCADE (`build123d` auto-enabled when installed), **real `gmsh` v4.1 tetrahedral meshing**, and **`magpylib` v6.3.0** Biot-Savart electromagnetics.
2. **Scale Hygiene**: `CAD-01` is built in **native micrometers (`1 CAD unit = 1 µm`, `scale_to_mm = 0.001`)** and also exports `1000×` magnified display GLB/STL for clean clipping-free WebGL rendering. `CAD-02`, `CAD-03`, and `CAD-04` are modeled natively in **millimeters (`mm`)**.
3. **Real GLB + STL + STEP exports**: Every assembly exports binary `.stl` and `.glb` (for instant WebGL orbit/zoom) and native `.step` when `build123d` OCCT bindings are installed (explicitly recorded in `bom_and_validation.csv` so nothing is ever misrepresented).
4. **Honest PDF-Gap Tagging**: Unextracted constants from `arXiv:2404.02171v2` (ABF head/tail dimensions, helix pitch, magnetic moment exponent) are tagged `TODO_VERIFY_FROM_PDF` in `configs/cad_params.yaml`.
5. **Non-Blocking `CAD-05`**: Probes FreeCAD XML-RPC (`localhost:9875`) with a `2 s` timeout; if offline, runs transparent analytical bracket bending, von Mises safety factor vs. Al 6061-T6 (`276 MPa`), and 1D thermal conduction/convection audit.
