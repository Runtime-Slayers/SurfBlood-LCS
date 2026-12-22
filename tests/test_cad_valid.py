"""Validation tests for CAD-01..CAD-04 STL/STEP geometry & mesh QA."""

from microrl_lcs.cad import (
    abf_pitch_drag_sweep,
    build_cad01_abf,
    build_cad02_bifurcation_chip,
    build_cad03_retinal_phantom,
    build_cad04_coil_rig,
    generate_gmsh_quality_report,
)


def test_cad_assemblies_valid(tmp_path):
    r1 = build_cad01_abf(tmp_path)
    r2 = build_cad02_bifurcation_chip(tmp_path)
    r3 = build_cad03_retinal_phantom(tmp_path)
    r4 = build_cad04_coil_rig(tmp_path)
    for r in (r1, r2, r3, r4):
        assert r["valid"] is True
        assert r["volume_mm3"] > 0
        assert r["n_triangles"] > 20
    sweep = abf_pitch_drag_sweep()
    assert len(sweep) == 6
    assert all(row["rft_speed_proxy"] > 0 for row in sweep)
    mqa = generate_gmsh_quality_report(tmp_path)
    assert mqa["mean_ortho_quality"] > 0.6
