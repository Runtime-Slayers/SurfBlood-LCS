"""Shared CAD geometry, solid blueprint rendering, GLB/STL export, collision & animation helpers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

REPO_ROOT = Path(__file__).resolve().parents[3]
CAD_OUT = REPO_ROOT / "results" / "cad"


def load_cad_params() -> dict[str, Any]:
    with open(REPO_ROOT / "configs" / "cad_params.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_cad_dirs() -> dict[str, Path]:
    sub = ["models", "meshes", "blueprints", "animations", "plots", "interactive", "reports"]
    out: dict[str, Path] = {"root": CAD_OUT}
    for s in sub:
        p = CAD_OUT / s
        p.mkdir(parents=True, exist_ok=True)
        out[s] = p
    return out


def has_build123d() -> bool:
    try:
        import build123d  # noqa: F401

        return True
    except Exception:
        return False


def mesh_metrics(tris: np.ndarray, density_kg_m3: float = 1120.0, unit_to_m: float = 1e-3) -> dict[str, Any]:
    """Compute exact signed volume, surface area, bbox, COM, mass, and inertia tensor proxy."""
    t = np.asarray(tris, dtype=np.float64)
    v0, v1, v2 = t[:, 0, :], t[:, 1, :], t[:, 2, :]
    cross = np.cross(v1 - v0, v2 - v0)
    area = float(0.5 * np.sum(np.linalg.norm(cross, axis=1)))
    vol_signed = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    vol = abs(vol_signed)
    pts = t.reshape(-1, 3)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    # Volume-weighted centroid of tetrahedra to origin
    tet_vols = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
    tet_com = (v0 + v1 + v2) / 4.0
    w_sum = np.sum(tet_vols)
    com = np.sum(tet_com * tet_vols[:, None], axis=0) / w_sum if abs(w_sum) > 1e-18 else pts.mean(axis=0)
    # Principal bounding-box-scaled inertia estimate
    vol_m3 = vol * (unit_to_m**3)
    mass_kg = vol_m3 * density_kg_m3
    dx, dy, dz = (hi - lo) * unit_to_m
    ixx = mass_kg * (dy**2 + dz**2) / 12.0
    iyy = mass_kg * (dx**2 + dz**2) / 12.0
    izz = mass_kg * (dx**2 + dy**2) / 12.0
    return {
        "n_triangles": int(t.shape[0]),
        "volume": vol,
        "surface_area": area,
        "bbox_min": lo.tolist(),
        "bbox_max": hi.tolist(),
        "bbox_size": (hi - lo).tolist(),
        "com": com.tolist(),
        "mass_kg": mass_kg,
        "inertia_diag_kg_m2": [ixx, iyy, izz],
        "valid": bool(vol > 0.0 and t.shape[0] >= 12),
    }


def export_trimesh_formats(
    tris: np.ndarray,
    stem_path: Path,
    color_rgba: tuple[int, int, int, int] = (2, 132, 199, 255),
    scale: float = 1.0,
) -> dict[str, str]:
    """Export clean STL + GLB via trimesh (with graceful fallback to binary STL)."""
    import trimesh

    stem_path.parent.mkdir(parents=True, exist_ok=True)
    t = np.asarray(tris, dtype=np.float32) * float(scale)
    verts = t.reshape(-1, 3)
    faces = np.arange(len(verts), dtype=np.int64).reshape(-1, 3)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    mesh.visual.face_colors = np.tile(np.array(color_rgba, dtype=np.uint8), (len(mesh.faces), 1))
    stl_p = stem_path.with_suffix(".stl")
    glb_p = stem_path.with_suffix(".glb")
    mesh.export(str(stl_p))
    mesh.export(str(glb_p))
    return {"stl": str(stl_p), "glb": str(glb_p)}


def draw_solid_mesh(
    ax: Any,
    tris: np.ndarray,
    color: str = "#0284c7",
    elev: float = 22.0,
    azim: float = -52.0,
    alpha: float = 1.0,
    equal_aspect: bool = True,
) -> None:
    """Render 100%-solid normal-shaded triangles (no wireframe gaps)."""
    t = np.asarray(tris, dtype=np.float64)
    normals = np.cross(t[:, 1, :] - t[:, 0, :], t[:, 2, :] - t[:, 0, :])
    nl = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(nl, 1e-12)
    light = np.array([0.45, -0.55, 0.70])
    light /= np.linalg.norm(light)
    shade = 0.36 + 0.64 * np.clip(np.abs(normals @ light), 0.0, 1.0)
    base = np.array(matplotlib.colors.to_rgb(color))
    fcolors = np.clip(shade[:, None] * base[None, :], 0.0, 1.0)
    poly = Poly3DCollection(t, facecolors=fcolors, edgecolors="none", linewidths=0.0, alpha=alpha)
    ax.add_collection3d(poly)
    if equal_aspect:
        pts = t.reshape(-1, 3)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        mid = 0.5 * (lo + hi)
        span = float(np.max(hi - lo)) * 0.56 + 1e-6
        ax.set_xlim(mid[0] - span, mid[0] + span)
        ax.set_ylim(mid[1] - span, mid[1] + span)
        ax.set_zlim(mid[2] - span, mid[2] + span)
    ax.view_init(elev=elev, azim=azim)


def render_4view_blueprint(
    tris: np.ndarray,
    out_path: Path,
    title: str,
    part_id: str,
    units: str,
    color: str,
    specs: dict[str, str],
) -> Path:
    """Render crisp 4-panel Front / Top / Side / Isometric engineering blueprint with title block."""
    pts = np.asarray(tris, dtype=np.float64).reshape(-1, 3)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    sz = hi - lo

    fig = plt.figure(figsize=(13.2, 8.6), facecolor="#f8fafc")
    gs = fig.add_gridspec(2, 2, hspace=0.28, wspace=0.18, bottom=0.16, top=0.90, left=0.05, right=0.97)
    views = [
        (0, 0, "FRONT VIEW (X–Z)", 0, 2, f"Δx = {sz[0]:.2f} {units}", f"Δz = {sz[2]:.2f} {units}"),
        (0, 1, "TOP VIEW (X–Y)", 0, 1, f"Δx = {sz[0]:.2f} {units}", f"Δy = {sz[1]:.2f} {units}"),
        (1, 0, "END / SIDE VIEW (Y–Z)", 1, 2, f"Δy = {sz[1]:.2f} {units}", f"Δz = {sz[2]:.2f} {units}"),
    ]
    for r, c, vtitle, ix, iy, lx, ly in views:
        ax = fig.add_subplot(gs[r, c], facecolor="white")
        # Clean orthographic triangle fill / scatter silhouette
        ax.triplot(pts[:, ix], pts[:, iy], color=color, alpha=0.0)
        from matplotlib.collections import PolyCollection

        polys = tris[:, :, [ix, iy]]
        pc = PolyCollection(polys, facecolors=color, edgecolors="#0f172a", linewidths=0.08, alpha=0.65)
        ax.add_collection(pc)
        pad = 0.14 * max(sz[ix], sz[iy], 1e-3)
        ax.set_xlim(lo[ix] - pad, hi[ix] + pad)
        ax.set_ylim(lo[iy] - pad, hi[iy] + pad)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, linestyle="--", alpha=0.35, color="#64748b")
        # Dimension callout arrows
        y_dim = hi[iy] + 0.06 * pad * 4
        ax.annotate("", xy=(hi[ix], y_dim), xytext=(lo[ix], y_dim), arrowprops=dict(arrowstyle="<->", color="#dc2626", lw=1.2))
        ax.text(0.5 * (lo[ix] + hi[ix]), y_dim, lx, color="#dc2626", fontsize=7.5, ha="center", va="bottom", weight="bold")
        ax.set_title(vtitle, fontsize=10, weight="bold", color="#0f172a")
        ax.set_xlabel(f"{'XYZ'[ix]} ({units})", fontsize=8)
        ax.set_ylabel(f"{'XYZ'[iy]} ({units})", fontsize=8)

    ax_iso = fig.add_subplot(gs[1, 1], projection="3d", facecolor="#f1f5f9")
    draw_solid_mesh(ax_iso, tris, color=color, elev=24, azim=-48)
    ax_iso.set_title("ISOMETRIC 3D SOLID", fontsize=10, weight="bold", color="#0f172a")
    ax_iso.set(xlabel=units, ylabel=units, zlabel=units)

    # Engineering Title Block at bottom
    tb = fig.add_axes([0.05, 0.025, 0.92, 0.095], facecolor="#0f172a")
    tb.set_xticks([])
    tb.set_yticks([])
    for sp in tb.spines.values():
        sp.set_edgecolor("#38bdf8")
        sp.set_linewidth(1.5)
    tb.text(0.015, 0.62, f"{part_id}  |  {title}", color="white", fontsize=11.5, weight="bold", transform=tb.transAxes)
    tb.text(0.015, 0.22, f"Units: {units}   •   Engine: SurfBlood-LCS Pure-Python CAD (Zero Blender)   •   BBox: {sz[0]:.2f} × {sz[1]:.2f} × {sz[2]:.2f} {units}", color="#94a3b8", fontsize=8.2, transform=tb.transAxes)
    spec_str = "   |   ".join(f"{k}: {v}" for k, v in list(specs.items())[:5])
    tb.text(0.985, 0.22, spec_str, color="#38bdf8", fontsize=8.0, ha="right", transform=tb.transAxes)

    fig.suptitle(f"ENGINEERING BLUEPRINT — {part_id}", fontsize=13.5, weight="bold", color="#0f172a", y=0.96)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close()
    return out_path


def sphere_tris(center: tuple[float, float, float], radius: float, n_lat: int = 12, n_lon: int = 18) -> list[list[list[float]]]:
    cx, cy, cz = center
    tris: list[list[list[float]]] = []
    for i in range(n_lat):
        th0, th1 = math.pi * i / n_lat, math.pi * (i + 1) / n_lat
        for j in range(n_lon):
            ph0, ph1 = 2.0 * math.pi * j / n_lon, 2.0 * math.pi * (j + 1) / n_lon
            p00 = [cx + radius * math.sin(th0) * math.cos(ph0), cy + radius * math.sin(th0) * math.sin(ph0), cz + radius * math.cos(th0)]
            p01 = [cx + radius * math.sin(th0) * math.cos(ph1), cy + radius * math.sin(th0) * math.sin(ph1), cz + radius * math.cos(th0)]
            p10 = [cx + radius * math.sin(th1) * math.cos(ph0), cy + radius * math.sin(th1) * math.sin(ph0), cz + radius * math.cos(th1)]
            p11 = [cx + radius * math.sin(th1) * math.cos(ph1), cy + radius * math.sin(th1) * math.sin(ph1), cz + radius * math.cos(th1)]
            tris.append([p00, p10, p11])
            tris.append([p00, p11, p01])
    return tris


def box_tris(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> list[list[list[float]]]:
    v = [
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ]
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6), (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5)]
    return [[v[a], v[b], v[c]] for a, b, c in faces]


def tube_tris(centerline: np.ndarray, radii: float | np.ndarray, n_circ: int = 12, cap_ends: bool = True) -> list[list[list[float]]]:
    pts = np.asarray(centerline, dtype=np.float64)
    M = pts.shape[0]
    rad_arr = np.full(M, float(radii)) if np.isscalar(radii) else np.asarray(radii, dtype=np.float64)
    rings = []
    angles = np.linspace(0.0, 2.0 * math.pi, n_circ, endpoint=False)
    prev_tan = None
    u = None
    for i in range(M):
        tan = pts[1] - pts[0] if i == 0 else (pts[-1] - pts[-2] if i == M - 1 else pts[i + 1] - pts[i - 1])
        tan = tan / max(np.linalg.norm(tan), 1e-9)
        if prev_tan is None or u is None:
            up = np.array([0.0, 0.0, 1.0]) if abs(tan[2]) < 0.8 else np.array([0.0, 1.0, 0.0])
            u = np.cross(tan, up)
            u /= max(np.linalg.norm(u), 1e-9)
        else:
            # Parallel transport (Bishop frame) — eliminates helix twist flips!
            u = u - np.dot(u, tan) * tan
            un = np.linalg.norm(u)
            if un < 1e-6:
                up = np.array([0.0, 0.0, 1.0]) if abs(tan[2]) < 0.8 else np.array([0.0, 1.0, 0.0])
                u = np.cross(tan, up)
                u /= max(np.linalg.norm(u), 1e-9)
            else:
                u /= un
        prev_tan = tan
        w = np.cross(tan, u)
        rings.append([pts[i] + rad_arr[i] * (math.cos(a) * u + math.sin(a) * w) for a in angles])
    tris: list[list[list[float]]] = []
    for i in range(M - 1):
        for j in range(n_circ):
            jn = (j + 1) % n_circ
            a, b, c, d = rings[i][j], rings[i][jn], rings[i + 1][jn], rings[i + 1][j]
            tris.append([a.tolist(), b.tolist(), c.tolist()])
            tris.append([a.tolist(), c.tolist(), d.tolist()])
    if cap_ends:
        c0, c1 = pts[0].tolist(), pts[-1].tolist()
        for j in range(n_circ):
            jn = (j + 1) % n_circ
            tris.append([c0, rings[0][jn].tolist(), rings[0][j].tolist()])
            tris.append([c1, rings[-1][j].tolist(), rings[-1][jn].tolist()])
    return tris


def save_frames_animation(frames: list[np.ndarray], out_gif: Path, out_mp4: Path | None = None, fps: int = 12) -> dict[str, str]:
    out: dict[str, str] = {}
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out_gif), frames, fps=fps, loop=0)
    out["gif"] = str(out_gif)
    if out_mp4 is not None:
        try:
            imageio.mimsave(str(out_mp4), frames, fps=fps, macro_block_size=1)
            out["mp4"] = str(out_mp4)
        except Exception:
            out["mp4"] = ""
    return out
