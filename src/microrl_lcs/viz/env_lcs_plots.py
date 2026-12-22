"""Visualizations & data exports for OUT-01 through OUT-17 (Environments & LCS Diagnostics)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..envs import (
    COHORT_SPECS,
    BifurcationFlow,
    DoubleGyreFlow,
    RBCNoiseModel,
    RetinalFlowField,
    build_synthetic_retinal_graph,
)
from ..envs.retinal_graph import mask_to_retinal_graph, synthetic_fundus_and_mask
from ..lcs import (
    benchmark_ftle_runtime,
    compute_ftle_field,
    compute_ile_field,
    compute_lavd_tra_fields,
    compute_phase_space_barrier_escape,
    extract_ftle_ridges,
)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.facecolor": "white"})


def _savefig(path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()


def _to_latex_table(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = "l" + "r" * (len(df.columns) - 1)
    header = " & ".join(str(c).replace("_", "\\_") for c in df.columns) + " \\\\"
    rows = []
    for _, row in df.iterrows():
        rows.append(" & ".join(str(v).replace("_", "\\_") for v in row.values) + " \\\\")
    body = "\n".join(rows)
    return f"\\begin{{table}}[ht]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\begin{{tabular}}{{{cols}}}\n\\hline\n{header}\n\\hline\n{body}\n\\hline\n\\end{{tabular}}\n\\end{{table}}\n"


def generate_out01_to_out17(dirs: dict[str, Path], nx: int = 41, ny: int = 21, dpi: int = 130) -> dict[str, Any]:
    fig_dir = dirs["figures"]
    tab_dir = dirs["tables"]
    tag = "[SMOKE]"

    dg = DoubleGyreFlow()
    bif = BifurcationFlow()
    ret = RetinalFlowField("DRIVE")
    xs_dg = np.linspace(0.0, 2.0, nx)
    ys_dg = np.linspace(0.0, 1.0, ny)
    Xdg, Ydg = np.meshgrid(xs_dg, ys_dg)
    pts_dg = np.stack([Xdg, Ydg], axis=-1)

    # OUT-01: Double-gyre snapshots
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.2))
    for ax, t in zip(axes.ravel(), [0.0, 2.5, 5.0, 7.5]):
        v = dg.velocity(pts_dg, t)
        w = dg.vorticity(pts_dg, t)
        im = ax.contourf(Xdg, Ydg, w, levels=20, cmap="RdBu_r")
        ax.streamplot(xs_dg, ys_dg, v[..., 0], v[..., 1], color="k", linewidth=0.6, density=0.9)
        ax.axvline(dg.saddle_x(t), color="gold", ls="--", lw=1.2)
        ax.set_title(f"Double-Gyre t = {t:.1f}s (saddle x={dg.saddle_x(t):.2f})")
    fig.suptitle(f"OUT-01 {tag} Double-Gyre Streamlines, Vorticity & Oscillating Saddle")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="Vorticity (1/s)")
    _savefig(fig_dir / "OUT-01_env_double_gyre_snapshots.png", dpi)

    # OUT-02: Pulsatile bifurcation waveforms
    ts = np.linspace(0, 2.0 * bif.period, 200)
    ws = [bif.inlet_waveform(float(t)) for t in ts]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(ts / bif.period, ws, lw=2, color="#1f77b4")
    axes[0].set(xlabel="Cardiac Cycles", ylabel="Inlet Velocity (norm.)", title="3-Harmonic Cardiac Inlet Waveform")
    axes[0].grid(alpha=0.3)
    r_vals = np.linspace(-1, 1, 100)
    for ph_frac, lbl in [(0.15, "Peak Systole"), (0.45, "Deceleration"), (0.80, "Diastole")]:
        amp = bif.inlet_waveform(ph_frac * bif.period)
        axes[1].plot(r_vals, amp * (1.0 - r_vals**2), lw=2, label=f"{lbl} (U={amp:.2f})")
    axes[1].set(xlabel="Normalized Radial Coord y/R", ylabel="Axial Velocity", title="Womersley-like Profile Evolution (50/50 split)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.suptitle(f"OUT-02 {tag} Pulsatile Murray's-Law Bifurcation Waveforms")
    _savefig(fig_dir / "OUT-02_env_pulsatile_bifurcation_waveforms.png", dpi)

    # OUT-03: 4-panel DRIVE mask -> graph pipeline
    fundus, mask = synthetic_fundus_and_mask((160, 160), "DRIVE")
    G_mask, skel, dist_map = mask_to_retinal_graph(mask)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    axes[0].imshow(fundus)
    axes[0].set_title("1. Fundus (Offline Proxy)")
    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("2. Binary Vessel Mask")
    axes[2].imshow(dist_map, cmap="magma")
    axes[2].set_title("3. Distance Radius Map")
    axes[3].imshow(np.zeros_like(mask), cmap="gray")
    for u, v, d in G_mask.edges(data=True):
        axes[3].plot(
            [G_mask.nodes[u]["x"] * 159, G_mask.nodes[v]["x"] * 159],
            [G_mask.nodes[u]["y"] * 159, G_mask.nodes[v]["y"] * 159],
            color="cyan",
            lw=max(0.8, d["radius_um"] / 12.0),
        )
    axes[3].set_title(f"4. Skeleton Graph ({G_mask.number_of_edges()} edges)")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"OUT-03 {tag} DRIVE Mask-to-Poiseuille Graph Pipeline")
    _savefig(fig_dir / "OUT-03_env_drive_mask_to_graph_pipeline.png", dpi)

    # OUT-04: Poiseuille resistance map + CSV
    rows_r = []
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    G_d = ret.graph
    ress = [d["resistance"] for _, _, d in G_d.edges(data=True)]
    r_max = max(ress)
    for idx, (u, v, d) in enumerate(G_d.edges(data=True)):
        x0, y0 = G_d.nodes[u]["x"], G_d.nodes[u]["y"]
        x1, y1 = G_d.nodes[v]["x"], G_d.nodes[v]["y"]
        col = plt.cm.plasma(math.log10(d["resistance"] + 1) / math.log10(r_max + 1))
        ax.plot([x0, x1], [y0, y1], color=col, lw=max(1.5, d["radius_um"] / 3.8))
        rows_r.append(
            {
                "edge_id": idx,
                "u": u,
                "v": v,
                "radius_um": round(d["radius_um"], 2),
                "length_um": round(d["length_m"] * 1e6, 2),
                "resistance_Pa_s_m3": round(d["resistance"], 2),
                "flow_m3_s": d["flow_m3_s"],
                "velocity_m_s": round(d["velocity_m_s"], 6),
                "wall_shear_Pa": round(d["wall_shear_Pa"], 4),
            }
        )
    pd.DataFrame(rows_r).to_csv(tab_dir / "OUT-04_env_poiseuille_resistance_map.csv", index=False)
    ax.set(title=f"OUT-04 {tag} DRIVE Poiseuille Hydraulic Resistance & Shear Map", xlabel="x (norm.)", ylabel="y (norm.)")
    ax.grid(alpha=0.25)
    _savefig(fig_dir / "OUT-04_env_poiseuille_resistance_map.png", dpi)

    # OUT-05: Dimensionless numbers table CSV + LaTeX
    dim_rows = [dg.dimensionless(), bif.dimensionless(), ret.dimensionless()]
    for c in ["STARE", "CHASE_DB1", "HRF", "FIVES_DR", "FIVES_AMD", "FIVES_Glaucoma"]:
        dim_rows.append(RetinalFlowField(c).dimensionless())
    dim_df = pd.DataFrame(dim_rows)
    dim_df.to_csv(tab_dir / "OUT-05_env_dimensionless_numbers_table.csv", index=False)
    (tab_dir / "OUT-05_env_dimensionless_numbers_table.tex").write_text(
        _to_latex_table(dim_df[["env_name", "Re", "Wo", "St", "Pe", "wall_model"]], "Dimensionless Flow Numbers (SI blood properties from PMC3886852)", "tab:dimensionless"),
        encoding="utf-8",
    )

    # OUT-06: Divergence & no-slip audit
    divs = [float(np.max(np.abs(dg.divergence(pts_dg, t)))) for t in np.linspace(0, 10, 20)]
    pts_ext = np.array([[0.2, 0.65], [0.5, -0.65], [1.8, 0.0], [1.0, 0.72]])
    noslip_res = float(np.max(np.abs(bif.velocity(pts_ext, 0.3))))
    audit = {"max_double_gyre_div": max(divs), "bifurcation_exterior_noslip_max_v": noslip_res, "passed": max(divs) < 1e-10 and noslip_res == 0.0}
    (tab_dir / "OUT-06_env_divergence_and_noslip_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    ax.semilogy(np.linspace(0, 10, 20), np.maximum(divs, 1e-16), "o-", color="#2ca02c")
    ax.axhline(1e-10, color="r", ls="--", label="Tolerance 1e-10")
    ax.set(xlabel="Time t (s)", ylabel="max |div v|", title=f"OUT-06 {tag} Double-Gyre Divergence-Free Audit (No-Slip={noslip_res:.1e})")
    ax.legend()
    ax.grid(alpha=0.3)
    _savefig(fig_dir / "OUT-06_env_divergence_and_noslip_audit.png", dpi)

    # OUT-07: RBC noise calibration histogram
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for sc, col in [(1.0, "#1f77b4"), (5.0, "#ff7f0e"), (20.0, "#d62728")]:
        samples = RBCNoiseModel(base_std=0.015, scale=sc).sample_batch(rng, 2500, 0.1)[:, 0]
        ax.hist(samples, bins=45, alpha=0.45, density=True, label=f"{sc:.0f}x RBC noise", color=col)
    ax.set(xlabel="Displacement Perturbation dx", ylabel="Density", title=f"OUT-07 {tag} Stochastic RBC Heavy-Tailed Perturbation Distribution")
    ax.legend()
    ax.grid(alpha=0.25)
    _savefig(fig_dir / "OUT-07_env_rbc_noise_calibration_hist.png", dpi)

    # OUT-08: Cross-cohort gallery
    cohorts = list(COHORT_SPECS.keys())[:9]
    fig, axes = plt.subplots(3, 3, figsize=(9.5, 8.2))
    for ax, c in zip(axes.ravel(), cohorts):
        Gc = build_synthetic_retinal_graph(c)
        for u, v, d in Gc.edges(data=True):
            ax.plot([Gc.nodes[u]["x"], Gc.nodes[v]["x"]], [Gc.nodes[u]["y"], Gc.nodes[v]["y"]], lw=max(0.8, d["radius_um"] / 7.5), color="#c0392b")
        ax.set(title=f"{c} (E={Gc.number_of_edges()})", xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    fig.suptitle(f"OUT-08 {tag} Retinal Vascular Cohort Topology Gallery (Offline Synthetic Fallback)")
    _savefig(fig_dir / "OUT-08_env_cross_cohort_gallery.png", dpi)

    # --- Phase 2: LCS, FTLE, Elliptic & Phase-Space (OUT-09 to OUT-17) ---
    def bg_dg(pts, t):
        return dg.velocity(pts, t)
    ftle_fwd, _, _ = compute_ftle_field(bg_dg, xs_dg, ys_dg, 0.0, 5.0, n_steps=20)
    ftle_bwd, _, _ = compute_ftle_field(bg_dg, xs_dg, ys_dg, 5.0, -5.0, n_steps=20)

    # OUT-09: Forward vs Backward FTLE
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    im0 = axes[0].contourf(Xdg, Ydg, ftle_fwd, levels=20, cmap="inferno")
    axes[0].set_title("Forward FTLE (tau=+5s, Repelling LCS)")
    fig.colorbar(im0, ax=axes[0])
    im1 = axes[1].contourf(Xdg, Ydg, ftle_bwd, levels=20, cmap="viridis")
    axes[1].set_title("Backward FTLE (tau=-5s, Attracting LCS)")
    fig.colorbar(im1, ax=axes[1])
    fig.suptitle(f"OUT-09 {tag} Double-Gyre Forward vs. Backward FTLE Fields")
    _savefig(fig_dir / "OUT-09_lcs_double_gyre_ftle_fwd_bwd.png", dpi)

    # OUT-10: Ridge extraction
    ridges = extract_ftle_ridges(ftle_fwd, quantile=0.78)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.contourf(Xdg, Ydg, ftle_fwd, levels=18, cmap="Greys")
    ry, rx = np.nonzero(ridges)
    ax.scatter(xs_dg[rx], ys_dg[ry], c="crimson", s=16, label="Extracted Hyperbolic Ridges")
    v0 = dg.velocity(pts_dg, 0.0)
    ax.quiver(Xdg[::2, ::3], Ydg[::2, ::3], v0[::2, ::3, 0], v0[::2, ::3, 1], color="steelblue", alpha=0.7)
    ax.set_title(f"OUT-10 {tag} Hessian/Steger FTLE Ridge Extraction")
    ax.legend()
    _savefig(fig_dir / "OUT-10_lcs_ftle_ridge_extraction.png", dpi)

    # OUT-11: Integration time sensitivity
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.2))
    for ax, frac in zip(axes.ravel(), [0.25, 0.5, 1.0, 1.5]):
        f_tau, _, _ = compute_ftle_field(bg_dg, xs_dg, ys_dg, 0.0, frac * dg.period * 0.5, n_steps=16)
        im = ax.contourf(Xdg, Ydg, f_tau, levels=16, cmap="plasma")
        ax.set_title(f"|tau| = {frac:.2f} x 0.5 T_cycle")
        fig.colorbar(im, ax=ax)
    fig.suptitle(f"OUT-11 {tag} FTLE Integration-Time Sensitivity")
    _savefig(fig_dir / "OUT-11_lcs_integration_time_sensitivity.png", dpi)

    # OUT-12: Bifurcation separation LCS
    xs_b = np.linspace(0.05, 1.95, 45)
    ys_b = np.linspace(-0.70, 0.70, 33)
    Xb, Yb = np.meshgrid(xs_b, ys_b)
    ftle_bif_bwd, _, _ = compute_ftle_field(lambda p, t: bif.velocity(p, t), xs_b, ys_b, 0.85, -0.45, n_steps=16, bounds=((0.0, 2.0), (-0.75, 0.75)))
    inside_b = bif.in_domain(np.stack([Xb, Yb], axis=-1))
    ftle_bif_masked = np.where(inside_b, ftle_bif_bwd, np.nan)
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    im = ax.contourf(Xb, Yb, ftle_bif_masked, levels=18, cmap="viridis")
    fig.colorbar(im, ax=ax, label="Backward FTLE (1/s)")
    ax.axvline(bif.fork_x, color="gold", ls="--", lw=1.2, label="Carina / Fork")
    ax.set(title=f"OUT-12 {tag} Bifurcation Sinus Separation & Attracting LCS (Shadden-Taylor Spirit)", xlabel="x (norm.)", ylabel="y (norm.)")
    ax.legend()
    _savefig(fig_dir / "OUT-12_lcs_bifurcation_separation_lcs.png", dpi)

    # OUT-13: DRIVE retinal FTLE corridors
    xs_r = np.linspace(0.02, 0.98, 35)
    ys_r = np.linspace(0.02, 0.98, 35)
    Xr, Yr = np.meshgrid(xs_r, ys_r)
    ftle_ret, _, _ = compute_ftle_field(lambda p, t: ret.velocity(p, t), xs_r, ys_r, 0.5, -0.35, n_steps=14, bounds=((0, 1), (0, 1)))
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    im = ax.contourf(Xr, Yr, ftle_ret, levels=18, cmap="magma")
    for u, v, d in ret.graph.edges(data=True):
        ax.plot([ret.graph.nodes[u]["x"], ret.graph.nodes[v]["x"]], [ret.graph.nodes[u]["y"], ret.graph.nodes[v]["y"]], color="cyan", alpha=0.55, lw=1.0)
    fig.colorbar(im, ax=ax, label="Backward FTLE")
    ax.set(title=f"OUT-13 {tag} DRIVE Retinal Capillary FTLE 'Space Highways'", xlabel="x (norm.)", ylabel="y (norm.)")
    _savefig(fig_dir / "OUT-13_lcs_drive_retinal_ftle_corridors.png", dpi)

    # OUT-14: LAVD & TRA elliptic traps
    lavd, tra = compute_lavd_tra_fields(bg_dg, xs_dg, ys_dg, 0.0, 5.0, n_steps=16)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    im0 = axes[0].contourf(Xdg, Ydg, lavd, levels=18, cmap="cividis")
    axes[0].set_title("LAVD (Coherent Vortex Cores)")
    fig.colorbar(im0, ax=axes[0])
    im1 = axes[1].contourf(Xdg, Ydg, tra, levels=18, cmap="twilight_shifted")
    axes[1].set_title("TRA (Trajectory Rotation Average)")
    fig.colorbar(im1, ax=axes[1])
    fig.suptitle(f"OUT-14 {tag} Elliptic LCS Trapping Diagnostics (LAVD & TRA)")
    _savefig(fig_dir / "OUT-14_lcs_lavd_and_tra_elliptic_traps.png", dpi)

    # OUT-15: iLE vs FTLE
    ile_field = compute_ile_field(bg_dg, xs_dg, ys_dg, 0.0)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    im0 = axes[0].contourf(Xdg, Ydg, ile_field, levels=18, cmap="plasma")
    axes[0].set_title("Eulerian iLE (Instantaneous, O(1) cost)")
    fig.colorbar(im0, ax=axes[0])
    im1 = axes[1].contourf(Xdg, Ydg, ftle_fwd, levels=18, cmap="inferno")
    axes[1].set_title("Lagrangian FTLE (Finite-Time tau=5s)")
    fig.colorbar(im1, ax=axes[1])
    fig.suptitle(f"OUT-15 {tag} Eulerian iLE vs. Lagrangian FTLE Speed-Accuracy Trade-off")
    _savefig(fig_dir / "OUT-15_lcs_ile_eulerian_vs_lagrangian.png", dpi)

    # OUT-16: Phase-space barrier escape
    ps_maps = compute_phase_space_barrier_escape(bg_dg, xs_dg, ys_dg, 0.0, 4.0, [0.0, 0.08, 0.22], np.array([1.75, 0.75]), n_steps=14)
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.4))
    for ax, (u, f_map) in zip(axes, ps_maps.items()):
        im = ax.contourf(Xdg, Ydg, f_map, levels=16, cmap="inferno")
        ax.set_title(f"Active Thrust u={u:.2f}" + (" (Passive γ_f)" if u == 0 else " (Barrier γ)"))
        fig.colorbar(im, ax=ax)
    fig.suptitle(f"OUT-16 {tag} Passive Flow LCS vs. Active Phase-Space Barrier Escape")
    _savefig(fig_dir / "OUT-16_lcs_phase_space_barrier_escape.png", dpi)

    # OUT-17: Runtime benchmark
    bench_rows = benchmark_ftle_runtime(bg_dg)
    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(tab_dir / "OUT-17_lcs_numbacs_runtime_benchmark.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.plot(bench_df["grid_points"], bench_df["runtime_ms"], "o-", lw=2, color="#9467bd")
    ax.axhline(100.0, color="r", ls="--", label="10 Hz Closed-Loop Budget (100 ms)")
    ax.set(xlabel="Grid Points (nx * ny)", ylabel="Runtime (ms)", title=f"OUT-17 {tag} FTLE Solver Runtime vs. Grid Resolution")
    ax.legend()
    ax.grid(alpha=0.3)
    _savefig(fig_dir / "OUT-17_lcs_numbacs_runtime_benchmark.png", dpi)

    return {
        "xs_dg": xs_dg,
        "ys_dg": ys_dg,
        "ftle_fwd": ftle_fwd,
        "ftle_bwd": ftle_bwd,
        "ile_dg": ile_field,
        "lavd_dg": lavd,
        "tra_dg": tra,
        "ftle_bif_masked": ftle_bif_masked,
        "xs_b": xs_b,
        "ys_b": ys_b,
        "ftle_ret": ftle_ret,
        "xs_r": xs_r,
        "ys_r": ys_r,
        "dim_df": dim_df,
    }
