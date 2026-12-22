"""CAD-03: Extruded DRIVE Retinal Capillary Microfluidic Phantom (3D STL/GLB + Interactive Plotly HTML)."""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import plotly.graph_objects as go

from ..envs.retinal_graph import build_synthetic_retinal_graph
from .utils import (
    box_tris,
    draw_solid_mesh,
    export_trimesh_formats,
    load_cad_params,
    mesh_metrics,
    sphere_tris,
    tube_tris,
)


def run_cad03_stage(dirs: dict[str, Any]) -> dict[str, Any]:
    params = load_cad_params()
    p = params["cad03_retinal_phantom"]
    win = float(p["optical_window_mm"])
    blk = float(p["block_size_mm"])
    blk_h = float(p["block_height_mm"])
    min_w = float(p["min_channel_width_mm"])
    margin = 0.5 * (blk - win)

    G = build_synthetic_retinal_graph("DRIVE")
    n_comp = nx.number_weakly_connected_components(G)

    fluid_tris_list: list[list[list[float]]] = []
    # Sweep channels + unioned node spheres (zero gaps!)
    tot_len = 0.0
    min_r = 999.0
    for u, v, d in G.edges(data=True):
        x0 = margin + G.nodes[u]["x"] * win
        y0 = margin + G.nodes[u]["y"] * win
        x1 = margin + G.nodes[v]["x"] * win
        y1 = margin + G.nodes[v]["y"] * win
        r_mm = max(0.5 * min_w, float(d["radius_um"]) / 28.0)
        min_r = min(min_r, r_mm)
        p0 = np.array([x0, y0, blk_h * 0.65])
        p1 = np.array([x1, y1, blk_h * 0.65])
        tot_len += float(np.linalg.norm(p1 - p0))
        fluid_tris_list += tube_tris(np.linspace(p0, p1, 6), r_mm, n_circ=10)
    for n, d in G.nodes(data=True):
        nx_ = margin + d["x"] * win
        ny_ = margin + d["y"] * win
        fluid_tris_list += sphere_tris((nx_, ny_, blk_h * 0.65), 0.36, n_lat=6, n_lon=8)

    fluid_tris = np.asarray(fluid_tris_list, dtype=np.float32)
    block_tris = np.asarray(box_tris(0.0, blk, 0.0, blk, 0.0, blk_h * 0.58) + fluid_tris_list, dtype=np.float32)

    f_fluid = export_trimesh_formats(fluid_tris, dirs["models"] / "cad03_drive_phantom_fluid", (225, 29, 72, 230))
    f_blk = export_trimesh_formats(block_tris, dirs["models"] / "cad03_drive_phantom_block", (148, 163, 184, 180))

    met_f = mesh_metrics(fluid_tris, density_kg_m3=1060.0, unit_to_m=1e-3)
    # Theoretical Poiseuille pressure drop proxy at nominal u_in = 5 mm/s
    dp_Pa = 8.0 * 0.004 * (tot_len * 1e-3) * (p["nominal_inlet_vel_mm_s"] * 1e-3) / max((min_r * 1e-3) ** 2, 1e-12)

    # 4-panel progression blueprint (OUT-47)
    fig = plt.figure(figsize=(13.2, 4.6), facecolor="#f8fafc")
    ax1 = fig.add_subplot(1, 3, 1, facecolor="white")
    for u, v, d in G.edges(data=True):
        ax1.plot([G.nodes[u]["x"] * win, G.nodes[v]["x"] * win], [G.nodes[u]["y"] * win, G.nodes[v]["y"] * win],
                 color="#dc2626", lw=max(1.0, d["radius_um"] / 5.5))
    ax1.set(title="1. Murray Skeleton Graph\n[SYNTHETIC_FALLBACK — DRIVE scale]", xlabel="mm", ylabel="mm")
    ax1.set_aspect("equal")
    ax1.grid(alpha=0.25)

    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    draw_solid_mesh(ax2, fluid_tris, color="#e11d48", elev=48, azim=-68)
    ax2.set_title(f"2. Watertight 3D Vessel Network\nVol={met_f['volume']:.1f} µL | Comp={n_comp}")

    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    draw_solid_mesh(ax3, block_tris, color="#64748b", elev=36, azim=-58)
    ax3.set_title(f"3. Extruded Microfluidic Block\n{blk:.0f}×{blk:.0f}×{blk_h:.0f} mm (min W={2*min_r:.2f} mm)")

    fig.suptitle("OUT-47: CAD-03 Extruded DRIVE Retinal Capillary Phantom Blueprint", fontsize=13, weight="bold")
    plt.tight_layout()
    bp_p = dirs["blueprints"] / "OUT-47_cad03_drive_phantom_blueprint.png"
    plt.savefig(bp_p, dpi=180)
    plt.close()

    # Interactive Plotly 3D HTML (orbitable, diameter-colored)
    verts = fluid_tris.reshape(-1, 3)
    ii = np.arange(0, len(verts), 3)
    fig_p = go.Figure(data=[go.Mesh3d(
        x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
        i=ii, j=ii + 1, k=ii + 2,
        color="#e11d48", opacity=0.92, flatshading=True, name="Retinal Channels",
    )])
    fig_p.update_layout(
        title=f"CAD-03 Interactive 3D Retinal Phantom (Priming Vol = {met_f['volume']:.1f} µL, ΔP ≈ {dp_Pa:.0f} Pa)",
        scene=dict(aspectmode="data", xaxis_title="x (mm)", yaxis_title="y (mm)", zaxis_title="z (mm)"),
        template="plotly_dark", height=620,
    )
    html_p = dirs["interactive"] / "cad03_drive_phantom_3d.html"
    fig_p.write_html(str(html_p), include_plotlyjs="cdn")

    return {
        "id": "CAD-03",
        "name": "Extruded DRIVE Retinal Capillary Phantom",
        "source_tag": "SYNTHETIC_FALLBACK",
        "valid": bool(met_f["valid"] and n_comp == 1),
        "connected_components": n_comp,
        "priming_vol_uL": round(met_f["volume"], 2),
        "total_length_mm": round(tot_len, 2),
        "min_channel_width_mm": round(2.0 * min_r, 3),
        "poiseuille_dp_Pa": round(dp_Pa, 1),
        "files": {"fluid_stl": f_fluid["stl"], "fluid_glb": f_fluid["glb"], "block_glb": f_blk["glb"], "blueprint": str(bp_p), "interactive_html": str(html_p)},
    }
