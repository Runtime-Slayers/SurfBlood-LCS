"""CAD-04: 8-Coil OctoMag-Style Rig + Helmholtz Pair + Strict Collision Audit + Rotating B(t) Animation."""

from __future__ import annotations

import math
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from .utils import (
    draw_solid_mesh,
    export_trimesh_formats,
    load_cad_params,
    mesh_metrics,
    render_4view_blueprint,
    save_frames_animation,
    tube_tris,
)


def octomag_coil_poses(r_dist_mm: float = 112.0) -> list[dict[str, Any]]:
    """Return 8 symmetric coil centers & unit axis vectors clearing top objective & side cameras."""
    poses = []
    # Upper ring: 45, 135, 225, 315 deg azimuth, tilted 45 deg from +Z
    for k, az in enumerate([45.0, 135.0, 225.0, 315.0]):
        az_r, pol_r = math.radians(az), math.radians(45.0)
        u = np.array([math.sin(pol_r) * math.cos(az_r), math.sin(pol_r) * math.sin(az_r), math.cos(pol_r)])
        poses.append({"idx": k, "ring": "upper", "azimuth_deg": az, "polar_deg": 45.0, "axis": u, "center_mm": u * r_dist_mm})
    # Lower ring: 0, 90, 180, 270 deg azimuth, tilted 135 deg from +Z
    for k, az in enumerate([0.0, 90.0, 180.0, 270.0], 4):
        az_r, pol_r = math.radians(az), math.radians(135.0)
        u = np.array([math.sin(pol_r) * math.cos(az_r), math.sin(pol_r) * math.sin(az_r), math.cos(pol_r)])
        poses.append({"idx": k, "ring": "lower", "azimuth_deg": az, "polar_deg": 135.0, "axis": u, "center_mm": u * r_dist_mm})
    return poses


def _coil_torus_tris(center: np.ndarray, axis: np.ndarray, mean_r: float = 29.5, tube_r: float = 8.5, n_ang: int = 32) -> np.ndarray:
    ang = np.linspace(0.0, 2.0 * math.pi, n_ang)
    ring_local = np.column_stack([mean_r * np.cos(ang), mean_r * np.sin(ang), np.zeros_like(ang)])
    # Rotate local Z -> axis
    z = np.array([0.0, 0.0, 1.0])
    a = axis / np.linalg.norm(axis)
    v = np.cross(z, a)
    c = float(np.dot(z, a))
    if np.linalg.norm(v) < 1e-8:
        R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        R = Rot.align_vectors([a], [z])[0].as_matrix()
    ring_world = (ring_local @ R.T) + center[None, :]
    return np.asarray(tube_tris(ring_world, tube_r, n_circ=10), dtype=np.float32)


def run_collision_audit(poses: list[dict[str, Any]], coil_outer_r: float = 38.0, roi_r: float = 50.0, obj_r: float = 17.0, obj_z0: float = 32.0) -> dict[str, Any]:
    """Programmatic clearance check vs. 100 mm ROI sphere, top objective cylinder, and neighbor coils."""
    checks = []
    min_roi_cl = 1e9
    min_obj_cl = 1e9
    min_coil_cl = 1e9
    for i, c in enumerate(poses):
        ctr = c["center_mm"]
        # Distance from ROI center minus coil half-length (approx sphere envelope radius 38 mm)
        d_roi = float(np.linalg.norm(ctr)) - 22.0 - roi_r
        min_roi_cl = min(min_roi_cl, d_roi)
        # Distance to top objective cylinder (along +Z for z >= obj_z0)
        radial_xy = float(np.hypot(ctr[0], ctr[1]))
        if ctr[2] + coil_outer_r > obj_z0:
            d_obj = radial_xy - coil_outer_r - obj_r
        else:
            d_obj = (obj_z0 - ctr[2]) - coil_outer_r
        min_obj_cl = min(min_obj_cl, d_obj)
        checks.append({"pair": f"Coil_{i}_vs_ROI", "clearance_mm": round(d_roi, 2), "ok": d_roi > 0.0})
        checks.append({"pair": f"Coil_{i}_vs_Objective", "clearance_mm": round(d_obj, 2), "ok": d_obj > 0.0})
        for j in range(i + 1, len(poses)):
            dc = float(np.linalg.norm(ctr - poses[j]["center_mm"])) - 2.0 * coil_outer_r
            min_coil_cl = min(min_coil_cl, dc)
            if dc < 20.0:
                checks.append({"pair": f"Coil_{i}_vs_Coil_{j}", "clearance_mm": round(dc, 2), "ok": dc > 0.0})
    overlaps = sum(1 for ch in checks if not ch["ok"])
    return {
        "overlaps": overlaps,
        "min_roi_clearance_mm": round(min_roi_cl, 2),
        "min_objective_clearance_mm": round(min_obj_cl, 2),
        "min_coil_to_coil_clearance_mm": round(min_coil_cl, 2),
        "passed": overlaps == 0,
        "checks": checks,
    }


def run_cad04_stage(dirs: dict[str, Any], quick: bool = False) -> dict[str, Any]:
    params = load_cad_params()
    p = params["cad04_coil_rig"]
    poses = octomag_coil_poses(p["coil_radial_dist_mm"])
    coll = run_collision_audit(poses, coil_outer_r=0.5 * p["coil_outer_d_mm"], roi_r=0.5 * p["roi_diameter_mm"],
                               obj_r=0.5 * p["objective_cyl_d_mm"], obj_z0=p["objective_z_start_mm"])

    all_coil_tris = []
    for c in poses:
        all_coil_tris.append(_coil_torus_tris(c["center_mm"], c["axis"], mean_r=29.5, tube_r=8.5, n_ang=28))
    rig_tris = np.concatenate(all_coil_tris, axis=0)
    bobbin_single = _coil_torus_tris(np.zeros(3), np.array([0, 0, 1.0]), mean_r=29.5, tube_r=8.5, n_ang=32)

    # Frame ring (base mounting ring)
    ang = np.linspace(0, 2 * math.pi, 48)
    frame_ring = np.asarray(tube_tris(np.column_stack([128 * np.cos(ang), 128 * np.sin(ang), np.full_like(ang, -112)]), 9.0, 10), dtype=np.float32)
    full_rig = np.concatenate([rig_tris, frame_ring], axis=0)

    # Helmholtz pair export for comparison
    h_r = p["helmholtz_radius_mm"]
    h_tris = np.concatenate([
        _coil_torus_tris(np.array([0, 0, h_r / 2]), np.array([0, 0, 1.0]), h_r, 6.0, 32),
        _coil_torus_tris(np.array([0, 0, -h_r / 2]), np.array([0, 0, 1.0]), h_r, 6.0, 32),
    ], axis=0)

    f_full = export_trimesh_formats(full_rig, dirs["models"] / "cad04_coil_rig_full", (124, 58, 237, 255))
    export_trimesh_formats(bobbin_single, dirs["models"] / "cad04_bobbin_single", (217, 119, 6, 255))
    export_trimesh_formats(frame_ring, dirs["models"] / "cad04_frame_only", (71, 85, 105, 255))
    export_trimesh_formats(h_tris, dirs["models"] / "cad04_helmholtz_pair", (2, 132, 199, 255))

    met = mesh_metrics(full_rig, density_kg_m3=2700.0, unit_to_m=1e-3)
    bp = render_4view_blueprint(
        full_rig, dirs["blueprints"] / "OUT-48_cad04_coil_rig_blueprint.png",
        "8-Coil OctoMag-Style Rig (Zero ROI/Objective Collisions)", "CAD-04", "mm", "#7c3aed",
        {
            "ROI": "100 mm Ø",
            "Overlaps": str(coll["overlaps"]),
            "MinROI": f"{coll['min_roi_clearance_mm']:.1f} mm",
            "MinObj": f"{coll['min_objective_clearance_mm']:.1f} mm",
            "Valid": "PASS" if coll["passed"] else "FAIL",
        },
    )

    # Rotating 3D B(t) vector inside translucent 8-coil rig animation
    n_frames = 12 if quick else 20
    frames = []
    fig = plt.figure(figsize=(6.2, 4.8), facecolor="#0f172a")
    for k in range(n_frames):
        th = 2.0 * math.pi * k / n_frames
        ax = fig.add_subplot(111, projection="3d", facecolor="#0f172a")
        draw_solid_mesh(ax, rig_tris, color="#7c3aed", elev=22, azim=-40, alpha=0.35, equal_aspect=True)
        # Rotating B-field vector arrow in XY plane
        bx, by = 52.0 * math.cos(th), 52.0 * math.sin(th)
        ax.quiver(0, 0, 0, bx, by, 0, color="#facc15", linewidth=3.8, arrow_length_ratio=0.22)
        ax.set_title(f"CAD-04 Rotating B(t) = 4 mT @ 1 kHz | θ={math.degrees(th):.0f}°", color="white", fontsize=10)
        ax.set(xlabel="x", ylabel="y", zlabel="z")
        ax.tick_params(colors="#94a3b8")
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        fig.clf()
    plt.close(fig)
    anim = save_frames_animation(
        frames,
        dirs["animations"] / "cad04_rotating_bfield_rig.gif",
        dirs["animations"] / "cad04_rotating_bfield_rig.mp4",
        fps=10,
    )

    return {
        "id": "CAD-04",
        "name": "8-Coil OctoMag-Style Rig + Helmholtz Mode",
        "valid": bool(met["valid"] and coll["passed"]),
        "n_triangles": met["n_triangles"],
        "volume_mm3": round(met["volume"], 1),
        "collision_audit": coll,
        "poses": poses,
        "files": {**f_full, "blueprint": str(bp), **anim},
    }
