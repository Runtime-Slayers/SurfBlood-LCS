"""Magpylib >=6.3 electromagnetic solver: Helmholtz verification (<0.5%), 8-coil pseudoinverse & 3D Plotly HTML."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from scipy.spatial.transform import Rotation as Rot

from ..cad.coil_rig import octomag_coil_poses
from ..cad.utils import load_cad_params

MU_0 = 4.0 * math.pi * 1e-7


def verify_helmholtz_analytical(radius_mm: float = 80.0, turns: int = 160, current_A: float = 1.0) -> dict[str, float]:
    """Compare Magpylib v6 center field vs exact analytical Helmholtz formula (4/5)^(3/2) * mu0 * N * I / R."""
    import magpylib as magpy

    r_m = radius_mm * 1e-3
    c1 = magpy.current.Circle(current=current_A * turns, diameter=2.0 * r_m, position=(0.0, 0.0, r_m / 2.0))
    c2 = magpy.current.Circle(current=current_A * turns, diameter=2.0 * r_m, position=(0.0, 0.0, -r_m / 2.0))
    B_sim_T = float(np.linalg.norm(magpy.Collection(c1, c2).getB((0.0, 0.0, 0.0))))
    B_ana_T = ((4.0 / 5.0) ** 1.5) * MU_0 * turns * current_A / r_m
    rel_err = abs(B_sim_T - B_ana_T) / max(B_ana_T, 1e-18)
    return {
        "B_magpylib_mT": round(B_sim_T * 1e3, 6),
        "B_analytical_mT": round(B_ana_T * 1e3, 6),
        "rel_error_pct": round(rel_err * 100.0, 6),
        "passed_0p5pct": bool(rel_err < 0.005),
    }


def _build_octomag_collection(poses: list[dict[str, Any]], currents_A: np.ndarray, turns: int, mean_d_m: float) -> Any:
    import magpylib as magpy

    z_hat = np.array([0.0, 0.0, 1.0])
    coils = []
    for p, I_A in zip(poses, currents_A):
        axis = p["axis"] / np.linalg.norm(p["axis"])
        ori = Rot.align_vectors([axis], [z_hat])[0] if abs(np.dot(axis, z_hat)) < 0.9999 else Rot.identity()
        coils.append(
            magpy.current.Circle(
                current=float(I_A) * turns,
                diameter=mean_d_m,
                position=(p["center_mm"] * 1e-3).tolist(),
                orientation=ori,
            )
        )
    return magpy.Collection(*coils)


def run_magpylib_octomag_sim(dirs: dict[str, Path], poses: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    params = load_cad_params()
    pc = params["cad04_coil_rig"]
    mat_cu = params["materials"]["copper_wire"]
    if poses is None:
        poses = octomag_coil_poses(pc["coil_radial_dist_mm"])

    helm = verify_helmholtz_analytical(pc["helmholtz_radius_mm"], pc["helmholtz_turns"], 1.0)
    turns = int(pc["turns_per_coil"])
    mean_d_mm = 0.5 * (pc["coil_inner_d_mm"] + pc["coil_outer_d_mm"])
    mean_d_m = mean_d_mm * 1e-3

    # Build linear 3 x 8 actuation matrix A: B(origin, T) = A @ I
    A = np.zeros((3, 8), dtype=np.float64)
    for j in range(8):
        I_vec = np.zeros(8)
        I_vec[j] = 1.0
        coll = _build_octomag_collection(poses, I_vec, turns, mean_d_m)
        A[:, j] = coll.getB((0.0, 0.0, 0.0))

    B_target_T = np.array([pc["target_B_mT"] * 1e-3, 0.0, 0.0], dtype=np.float64)
    I_opt = np.linalg.pinv(A) @ B_target_T
    coll_opt = _build_octomag_collection(poses, I_opt, turns, mean_d_m)

    # 3D ROI slices (100 mm cube -> [-50, +50] mm)
    n_g = 21
    xs = np.linspace(-50.0, 50.0, n_g)
    zs = np.linspace(-50.0, 50.0, n_g)
    X, Z = np.meshgrid(xs, zs)
    obs_xz = np.stack([X, np.zeros_like(X), Z], axis=-1) * 1e-3
    B_xz_mT = coll_opt.getB(obs_xz) * 1e3
    B_mag_mT = np.linalg.norm(B_xz_mT, axis=-1)
    dx_m = (xs[1] - xs[0]) * 1e-3
    dz_g, dx_g = np.gradient(B_mag_mT * 1e-3, dx_m, dx_m)
    grad_T_m = np.hypot(dx_g, dz_g)

    # Fine 20 mm clinical ROI uniformity
    xf = np.linspace(-10.0, 10.0, 11)
    Xf, Zf = np.meshgrid(xf, xf)
    Bf_mT = np.linalg.norm(coll_opt.getB(np.stack([Xf, np.zeros_like(Xf), Zf], axis=-1) * 1e-3) * 1e3, axis=-1)
    B_ctr_mT = float(np.linalg.norm(coll_opt.getB((0.0, 0.0, 0.0))) * 1e3)
    unif_100 = float(100.0 * (1.0 - np.std(B_mag_mT) / max(np.mean(B_mag_mT), 1e-9)))
    unif_20 = float(100.0 * (1.0 - np.std(Bf_mT) / max(np.mean(Bf_mT), 1e-9)))

    # Electrical reality check: wire length, R_20C, R_75C, Joule power, inductance L (Wheeler), reactive V_peak @ 1 kHz
    wire_len_m = turns * math.pi * mean_d_m
    wire_area_m2 = math.pi * ((pc["wire_diameter_mm"] * 1e-3 / 2.0) ** 2)
    R_20 = mat_cu["resistivity_20C_ohm_m"] * wire_len_m / wire_area_m2
    R_75 = R_20 * (1.0 + mat_cu["temp_coeff_per_K"] * (75.0 - 20.0))
    P_20 = float(np.sum((I_opt**2) * R_20))
    P_75 = float(np.sum((I_opt**2) * R_75))
    I_peak = float(np.max(np.abs(I_opt)))
    J_density = I_peak / (wire_area_m2 * 1e6)  # A/mm^2
    # Wheeler multilayer air-core coil inductance estimate (mH)
    r_in = 0.5 * mean_d_mm / 25.4
    l_in = pc["coil_length_mm"] / 25.4
    d_in = 0.5 * (pc["coil_outer_d_mm"] - pc["coil_inner_d_mm"]) / 25.4
    L_uH = 0.8 * (r_in**2) * (turns**2) / max(6.0 * r_in + 9.0 * l_in + 10.0 * d_in, 1e-3)
    L_H = L_uH * 1e-6
    omega = 2.0 * math.pi * pc["rotation_freq_hz"]
    V_peak = math.sqrt((I_peak * R_75) ** 2 + (omega * L_H * I_peak) ** 2)

    # Save static slice plot (OUT-50)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    im0 = axes[0].contourf(xs, zs, B_mag_mT, levels=20, cmap="plasma")
    axes[0].set(title=f"|B| XZ Slice (ctr={B_ctr_mT:.2f} mT, unif={unif_100:.1f}% / 20mm={unif_20:.1f}%)", xlabel="x (mm)", ylabel="z (mm)")
    fig.colorbar(im0, ax=axes[0], label="mT")
    im1 = axes[1].contourf(xs, zs, grad_T_m, levels=20, cmap="viridis")
    axes[1].set(title=f"|∇B| Gradient (mean={float(np.mean(grad_T_m)):.3f} T/m)", xlabel="x (mm)", ylabel="z (mm)")
    fig.colorbar(im1, ax=axes[1], label="T/m")
    fig.suptitle(f"OUT-50: Magpylib v6 OctoMag 8-Coil Field (Helmholtz err={helm['rel_error_pct']:.4f}%)")
    plt.tight_layout()
    png_p = dirs["plots"] / "OUT-50_emag_bfield_slices.png"
    plt.savefig(png_p, dpi=170)
    plt.close()

    # Interactive 3D Plotly HTML (OUT-50)
    fig3 = go.Figure()
    fig3.add_trace(go.Surface(x=X, y=np.zeros_like(X), z=Z, surfacecolor=B_mag_mT, colorscale="Plasma", colorbar=dict(title="|B| mT"), opacity=0.88))
    fig3.add_trace(go.Cone(
        x=X[::4, ::4].ravel(), y=np.zeros_like(X[::4, ::4]).ravel(), z=Z[::4, ::4].ravel(),
        u=B_xz_mT[::4, ::4, 0].ravel(), v=B_xz_mT[::4, ::4, 1].ravel(), w=B_xz_mT[::4, ::4, 2].ravel(),
        sizemode="scaled", sizeref=1.6, showscale=False, colorscale="Blues",
    ))
    for p in poses:
        cx, cy, cz = p["center_mm"]
        fig3.add_trace(go.Scatter3d(x=[cx], y=[cy], z=[cz], mode="markers+text", marker=dict(size=7, color="#facc15"), text=[f"C{p['idx']}"], showlegend=False))
    fig3.update_layout(
        title=f"OUT-50 Interactive Magpylib 3D Field | B_ctr={B_ctr_mT:.2f} mT | P_75C={P_75:.1f} W | V_pk={V_peak:.0f} V",
        scene=dict(aspectmode="data", xaxis_title="x (mm)", yaxis_title="y (mm)", zaxis_title="z (mm)"),
        template="plotly_dark", height=640,
    )
    html_p = dirs["interactive"] / "OUT-50_emag_magpylib_bfield_3d.html"
    fig3.write_html(str(html_p), include_plotlyjs="cdn")

    summary = {
        "helmholtz_verification": helm,
        "B_center_mT": round(B_ctr_mT, 3),
        "uniformity_100mm_pct": round(unif_100, 2),
        "uniformity_20mm_pct": round(unif_20, 2),
        "mean_grad_T_m": round(float(np.mean(grad_T_m)), 4),
        "I_opt_A": [round(float(x), 3) for x in I_opt],
        "I_peak_A": round(I_peak, 3),
        "J_density_A_mm2": round(J_density, 2),
        "R_coil_20C_ohm": round(R_20, 3),
        "R_coil_75C_ohm": round(R_75, 3),
        "P_total_20C_W": round(P_20, 2),
        "P_total_75C_W": round(P_75, 2),
        "L_coil_est_mH": round(L_uH * 1e-3, 3),
        "V_peak_1kHz_V": round(V_peak, 1),
        "files": {"slice_png": str(png_p), "interactive_html": str(html_p)},
    }
    (dirs["reports"] / "OUT-50_emag_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
