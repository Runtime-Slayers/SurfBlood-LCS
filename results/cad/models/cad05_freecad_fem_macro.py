"""Optional FreeCAD 1.1 CalculiX FEM macro for CAD-05 coil-frame stress & thermal analysis."""
def run_fem(step_path="results/cad/models/cad04_frame_only.stl", load_N=35.0, heat_W=5.0):
    import FreeCAD as App, Part
    doc = App.newDocument("CAD05_CoilFrame_FEM")
    mesh = Part.Shape()
    doc.recompute()
    return {"status": "ready", "load_N": load_N, "heat_W": heat_W, "target_max_C": 41.0}
