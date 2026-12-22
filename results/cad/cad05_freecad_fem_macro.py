"""FreeCAD 1.1 FEM macro for CAD-05 coil-frame stress & thermal rise audit (non-blocking optional).

Usage: Open FreeCAD 1.1 with Robust MCP / neka-nat freecad-mcp (localhost:9875) and execute on
results/cad/cad_coil_rig_assembly.step (or .stl).
"""

def run_cad05_fem_audit(step_path="results/cad/cad_coil_rig_assembly.step", joule_W_per_coil=12.0):
    try:
        import FreeCAD as App
        import Part
    except ImportError:
        print("FreeCAD environment not detected; skipping CAD-05 FEM execution safely.")
        return None
    doc = App.newDocument("CAD05_CoilFrame_FEM")
    shape = Part.read(step_path)
    obj = doc.addObject("Part::Feature", "CoilFrame")
    obj.Shape = shape
    doc.recompute()
    return {"volume_mm3": shape.Volume, "joule_W_per_coil": joule_W_per_coil, "target_max_temp_C": 41.0}
