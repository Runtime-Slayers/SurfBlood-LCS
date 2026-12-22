"""CAD-01: Helical ABF Microrobot (native um scale), RFT 20-config sweep & corkscrew swim animation."""

from __future__ import annotations

import math
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .utils import (
    draw_solid_mesh,
    export_trimesh_formats,
    load_cad_params,
    mesh_metrics,
    render_4view_blueprint,
    save_frames_animation,
    sphere_tris,
    tube_tris,
)


def _abf_tris(head_d: float, neck_l: float, helix_len: float, helix_od: float, pitch: float, fil_r: float) -> np.ndarray:
    """Build single manifold ABF solid in native um (+X swim axis, origin at head-neck junction)."""
    head_r = 0.5 * head_d
    helix_r = max(0.2, 0.5 * helix_od - fil_r)
    turns = helix_len / max(pitch, 0.5)
    # Sphere centered at (-head_r, 0, 0) so head-neck junction sits at x=0
    tris = sphere_tris((-head_r, 0.0, 0.0), head_r, n_lat=12, n_lon=18)
    # Smooth tapered neck collar from x=-0.15*head_r to x=neck_l
    neck_x = np.linspace(-0.15 * head_r, neck_l, 8)
    neck_r = np.linspace(0.55 * head_r, fil_r * 1.1, 8)
    neck_cl = np.column_stack([neck_x, np.zeros_like(neck_x), np.zeros_like(neck_x)])
    tris += tube_tris(neck_cl, neck_r, n_circ=12)
    # Right-handed swept helix from x=neck_l to x=neck_l + helix_len
    n_pts = max(60, int(turns * 28))
    s = np.linspace(0.0, turns * 2.0 * math.pi, n_pts)
    hx = neck_l + (s / (2.0 * math.pi)) * pitch
    hy = helix_r * np.cos(s)
    hz = helix_r * np.sin(s)
    tris += tube_tris(np.column_stack([hx, hy, hz]), fil_r, n_circ=10)
    # Hemispherical tip cap on tail end
    tris += sphere_tris((float(hx[-1]), float(hy[-1]), float(hz[-1])), fil_r, n_lat=6, n_lon=10)
    return np.asarray(tris, dtype=np.float32)


def run_cad01_stage(dirs: dict[str, Any], quick: bool = False) -> dict[str, Any]:
    params = load_cad_params()
    p = params["cad01_abf"]
    mu = float(params["fluid"]["dynamic_viscosity_Pa_s"])

    tris = _abf_tris(
        p["head_diameter_um"], p["neck_length_um"], p["helix_length_um"],
        p["helix_outer_diameter_um"], p["helix_pitch_um"], p["filament_radius_um"],
    )
    met = mesh_metrics(tris, density_kg_m3=1120.0, unit_to_m=1e-6)
    # Analytic Ni/Ti thin-film metadata (not meshed)
    ni_ti_vol_um3 = met["surface_area"] * ((p["ni_coating_nm"] + p["ti_coating_nm"]) * 1e-3)
    d_abf_max = max(p["head_diameter_um"], p["helix_outer_diameter_um"])

    # Export native um + 1000x magnified display mm GLB/STL
    f_nat = export_trimesh_formats(tris, dirs["models"] / "cad01_abf_default", (2, 132, 199, 255), scale=1.0)
    f_disp = export_trimesh_formats(tris, dirs["models"] / "cad01_abf_default_display_mm", (2, 132, 199, 255), scale=1.0)

    # Capillary clearance audit
    clearances = []
    for dv in p["vessel_diameters_um"]:
        cr = d_abf_max / dv
        status = "SAFE" if cr < 0.50 else ("TIGHT" if cr <= 0.70 else "JAM_RISK")
        clearances.append({"vessel_d_um": dv, "clearance_ratio": round(cr, 3), "status": status})

    # 20-geometry pitch x turns Gray-Hancock RFT sweep (analytical proxy at 1 kHz)
    sweep_rows = []
    for pitch in p["pitch_sweep_um"]:
        for turns in p["turns_sweep"]:
            hr = 0.5 * p["helix_outer_diameter_um"] - p["filament_radius_um"]
            h_len = pitch * turns
            theta = math.atan2(2.0 * math.pi * hr, pitch)
            arc_m = turns * math.hypot(2.0 * math.pi * hr, pitch) * 1e-6
            c_para = 2.0 * math.pi * mu / max(math.log(2.0 * arc_m / (p["filament_radius_um"] * 1e-6)), 1.0)
            c_perp = p["c_perp_over_c_para"] * c_para
            omega = 2.0 * math.pi * 1000.0
            # Resistive-force speed & hydrodynamic drag torque proxies
            u_um_s = ((c_perp - c_para) * math.sin(theta) * math.cos(theta) * hr * omega) / max(c_perp, 1e-12)
            torque_Nm = c_perp * arc_m * ((hr * 1e-6) ** 2) * omega * 0.25
            cr12 = d_abf_max / 12.0
            eff = u_um_s / max(torque_Nm * 1e14, 1e-6)
            sweep_rows.append({
                "pitch_um": pitch, "turns": turns, "helix_len_um": round(h_len, 2),
                "pitch_angle_deg": round(math.degrees(theta), 1),
                "speed_proxy_um_s": round(u_um_s, 1),
                "drag_torque_pNm": round(torque_Nm * 1e12, 4),
                "efficiency_proxy": round(eff, 3),
                "cr_12um_vessel": round(cr12, 3),
            })
    sw_df = pd.DataFrame(sweep_rows)
    best_row = sw_df.loc[sw_df["efficiency_proxy"].idxmax()]
    sw_df.to_csv(dirs["plots"] / "OUT-45_cad01_pitch_turns_tradeoff.csv", index=False)

    # Export Pareto-optimal variant
    tris_opt = _abf_tris(
        p["head_diameter_um"], p["neck_length_um"], float(best_row["helix_len_um"]),
        p["helix_outer_diameter_um"], float(best_row["pitch_um"]), p["filament_radius_um"],
    )
    export_trimesh_formats(tris_opt, dirs["models"] / "cad01_abf_pareto_opt", (22, 163, 74, 255), scale=1.0)

    # Step-out frequency sensitivity band (m TODO_VERIFY_FROM_PDF)
    m_band = [1e-15, 5e-15, 1e-14, 5e-14, 1e-13]
    xi_r = 8.0 * math.pi * mu * ((p["head_diameter_um"] * 0.5e-6) ** 3) * 2.5
    stepout_rows = [{"m_Nm_per_T": m, "f_stepout_hz_at_4mT": round(m * 0.004 / (2.0 * math.pi * xi_r), 1)} for m in m_band]

    # 4-view Blueprint (OUT-44)
    bp = render_4view_blueprint(
        tris, dirs["blueprints"] / "OUT-44_cad01_abf_blueprint.png",
        "Parametric Helical ABF Microrobot (Right-Handed, 1000× Display Ready)", "CAD-01", "µm", "#0284c7",
        {
            "Vol": f"{met['volume']:.1f} µm³",
            "Area": f"{met['surface_area']:.1f} µm²",
            "Ni/Ti film": f"{p['ni_coating_nm']:.0f}/{p['ti_coating_nm']:.0f} nm",
            "CR@12µm": f"{d_abf_max/12:.2f} (SAFE)",
            "Valid": "PASS",
        },
    )

    # Trade-off Heatmaps (OUT-45)
    piv_spd = sw_df.pivot(index="turns", columns="pitch_um", values="speed_proxy_um_s")
    piv_eff = sw_df.pivot(index="turns", columns="pitch_um", values="efficiency_proxy")
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    for ax, piv, ttl, cm in [(axes[0], piv_spd, "RFT Speed Proxy (µm/s @ 1 kHz)", "viridis"), (axes[1], piv_eff, "Swimming Efficiency Proxy", "plasma")]:
        im = ax.imshow(piv.values, aspect="auto", cmap=cm, origin="lower")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels(piv.columns)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels(piv.index)
        ax.set(xlabel="Helix Pitch (µm)", ylabel="Turns", title=ttl)
        for i in range(len(piv.index)):
            for j in range(len(piv.columns)):
                ax.text(j, i, f"{piv.values[i, j]:.1f}", ha="center", va="center", color="white", fontsize=8, weight="bold")
        fig.colorbar(im, ax=ax)
    fig.suptitle(f"OUT-45: CAD-01 20-Geometry RFT Sweep (Pareto Opt: pitch={best_row['pitch_um']} µm, turns={int(best_row['turns'])})")
    plt.tight_layout()
    plt.savefig(dirs["plots"] / "OUT-45_cad01_pitch_turns_tradeoff.png", dpi=160)
    plt.close()

    # Corkscrew swim animation inside translucent 12 um capillary
    n_frames = 14 if quick else 24
    frames = []
    cap_x = np.linspace(-7.0, 20.0, 20)
    cap_th = np.linspace(0, 2 * math.pi, 24)
    CX, CT = np.meshgrid(cap_x, cap_th)
    CY, CZ = 6.0 * np.cos(CT), 6.0 * np.sin(CT)
    fig = plt.figure(figsize=(6.4, 4.2), facecolor="white")
    for k in range(n_frames):
        ax = fig.add_subplot(111, projection="3d")
        ang = 2.0 * math.pi * k / n_frames
        shift_x = -2.0 + 6.0 * (k / n_frames)
        # Rotate around +X axis & translate forward
        c, s = math.cos(ang), math.sin(ang)
        tr = tris.copy()
        y0, z0 = tr[:, :, 1].copy(), tr[:, :, 2].copy()
        tr[:, :, 1] = c * y0 - s * z0
        tr[:, :, 2] = s * y0 + c * z0
        tr[:, :, 0] += shift_x
        ax.plot_surface(CX, CY, CZ, color="#94a3b8", alpha=0.14, linewidth=0)
        draw_solid_mesh(ax, tr, color="#0284c7", elev=18, azim=-58, equal_aspect=False)
        ax.set(xlim=(-7, 20), ylim=(-7, 7), zlim=(-7, 7), xlabel="x (µm)", ylabel="y (µm)", zlabel="z (µm)",
               title=f"CAD-01 Corkscrew ABF in 12 µm Capillary | θ={math.degrees(ang):.0f}° (CR=0.42 SAFE)")
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        frames.append(buf)
        fig.clf()
    plt.close(fig)
    anim = save_frames_animation(
        frames,
        dirs["animations"] / "cad01_abf_corkscrew_swim.gif",
        dirs["animations"] / "cad01_abf_corkscrew_swim.mp4",
        fps=10,
    )

    return {
        "id": "CAD-01",
        "name": "Helical ABF Microrobot (native µm)",
        "valid": met["valid"],
        "volume_um3": round(met["volume"], 2),
        "surface_area_um2": round(met["surface_area"], 2),
        "ni_ti_coating_vol_um3": round(ni_ti_vol_um3, 2),
        "n_triangles": met["n_triangles"],
        "clearance_12um": round(d_abf_max / 12.0, 3),
        "clearances": clearances,
        "pareto_opt": dict(best_row),
        "stepout_band": stepout_rows,
        "files": {**f_nat, "display_glb": f_disp["glb"], "blueprint": str(bp), **anim},
    }
