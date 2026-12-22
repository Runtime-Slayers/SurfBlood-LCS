"""Strict validation tests for CAD-01..CAD-05, collisions, mold complementarity & real Gmsh v4.1 mesh."""

from pathlib import Path

from microrl_lcs.cad.abf import run_cad01_stage
from microrl_lcs.cad.bifurcation_chip import run_cad02_stage
from microrl_lcs.cad.coil_rig import octomag_coil_poses, run_collision_audit
from microrl_lcs.cad.mesh_gmsh import run_gmsh_bifurcation_mesh
from microrl_lcs.cad.retinal_phantom import run_cad03_stage
from microrl_lcs.cad.utils import ensure_cad_dirs


def test_cad04_zero_collisions():
    poses = octomag_coil_poses(112.0)
    audit = run_collision_audit(poses, coil_outer_r=37.0, roi_r=50.0, obj_r=17.0, obj_z0=32.0)
    assert audit["overlaps"] == 0
    assert audit["passed"] is True
    assert audit["min_roi_clearance_mm"] > 0.0
    assert audit["min_objective_clearance_mm"] > 0.0


def test_cad_assemblies_and_gmsh_suite():
    dirs = ensure_cad_dirs()
    c1 = run_cad01_stage(dirs, quick=True)
    assert c1["valid"] is True and c1["volume_um3"] > 0
    assert c1["clearance_12um"] < 0.50
    assert Path(c1["files"]["glb"]).stat().st_size > 0
    assert Path(c1["files"]["stl"]).stat().st_size > 0

    c2 = run_cad02_stage(dirs, quick=True)
    assert c2["valid"] is True and c2["mold_complementarity_err"] < 1e-3
    assert c2["healthy_priming_vol_uL"] > 0

    c3 = run_cad03_stage(dirs)
    assert c3["valid"] is True and c3["connected_components"] == 1

    gm = run_gmsh_bifurcation_mesh(dirs)
    for var in ("healthy", "stenosis_50", "aneurysm_saccular"):
        assert gm["variants"][var]["n_tetrahedra"] > 100
        assert gm["variants"][var]["all_positive_jacobian"] is True
