"""Optional CAD-05 FreeCAD FEM structural & thermal macro (runs only when FreeCAD RPC is live)."""

FREECAD_FEM_TEMPLATE = '''"""FreeCAD 1.1 FEM macro for CAD-05 coil-frame stress & thermal rise audit (non-blocking optional).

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
'''


def write_cad05_macro(out_path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(FREECAD_FEM_TEMPLATE, encoding="utf-8")
