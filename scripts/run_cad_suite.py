#!/usr/bin/env python3
"""Unified CLI for SurfBlood-LCS Parametric CAD, Gmsh, Magpylib & Safety Suite (zero Blender)."""

from __future__ import annotations

import argparse
import json
import time

from microrl_lcs.cad.abf import run_cad01_stage
from microrl_lcs.cad.bifurcation_chip import run_cad02_stage
from microrl_lcs.cad.build_showcase import build_cad_showcase
from microrl_lcs.cad.coil_rig import run_cad04_stage
from microrl_lcs.cad.freecad_fem_coil_frame import run_cad05_stage
from microrl_lcs.cad.mesh_gmsh import run_gmsh_bifurcation_mesh
from microrl_lcs.cad.retinal_phantom import run_cad03_stage
from microrl_lcs.cad.utils import ensure_cad_dirs
from microrl_lcs.emag_safety.magpylib_sim import run_magpylib_octomag_sim
from microrl_lcs.emag_safety.safety_audit import run_safety_and_thermal_audit


def main() -> None:
    ap = argparse.ArgumentParser(description="Run SurfBlood-LCS CAD, Gmsh, Magpylib & Safety Suite")
    ap.add_argument("--stage", default="all", choices=["all", "cad01", "cad02", "cad03", "cad04", "cad05", "emag", "showcase"])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dirs = ensure_cad_dirs()
    rep: dict = {}

    if args.stage in ("all", "cad01"):
        rep["cad01"] = run_cad01_stage(dirs, quick=args.quick)
        print(f"[CAD-01] valid={rep['cad01']['valid']} | vol={rep['cad01']['volume_um3']} um^3 | CR@12={rep['cad01']['clearance_12um']}")
    if args.stage in ("all", "cad02"):
        rep["cad02"] = run_cad02_stage(dirs, quick=args.quick)
        rep["gmsh"] = run_gmsh_bifurcation_mesh(dirs)
        h = rep["gmsh"]["variants"]["healthy"]
        print(f"[CAD-02] valid={rep['cad02']['valid']} | vol={rep['cad02']['healthy_priming_vol_uL']} uL | Gmsh healthy tets={h['n_tetrahedra']} minSICN={h['min_scaled_jacobian']}")
    if args.stage in ("all", "cad03"):
        rep["cad03"] = run_cad03_stage(dirs)
        print(f"[CAD-03] valid={rep['cad03']['valid']} | comp={rep['cad03']['connected_components']} | vol={rep['cad03']['priming_vol_uL']} uL")
    if args.stage in ("all", "cad04", "emag"):
        rep["cad04"] = run_cad04_stage(dirs, quick=args.quick)
        rep["emag"] = run_magpylib_octomag_sim(dirs, rep["cad04"]["poses"])
        rep["safety"] = run_safety_and_thermal_audit(dirs, rep["emag"]["P_total_75C_W"])
        print(f"[CAD-04] overlaps={rep['cad04']['collision_audit']['overlaps']} | Helmholtz err={rep['emag']['helmholtz_verification']['rel_error_pct']:.4f}% | P_75C={rep['emag']['P_total_75C_W']} W")
    if args.stage in ("all", "cad05"):
        p75 = rep.get("emag", {}).get("P_total_75C_W", 40.0)
        rep["cad05"] = run_cad05_stage(dirs, P_total_75C_W=p75)
        print(f"[CAD-05] {rep['cad05']['freecad_rpc_status']} | SF={rep['cad05']['safety_factor']}x")
    if args.stage == "all":
        sc = build_cad_showcase(dirs, rep)
        print(f"[SHOWCASE] {sc['html']} | elapsed={time.perf_counter()-t0:.1f}s")
    print(json.dumps({"status": "OK", "elapsed_s": round(time.perf_counter() - t0, 2)}))


if __name__ == "__main__":
    main()
