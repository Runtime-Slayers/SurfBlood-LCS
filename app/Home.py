#!/usr/bin/env python3
"""SurfBlood-LCS — 8-Tab Interactive Research Lab (Streamlit + Plotly 3D CAD + 55-Image Atlas)."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"
FIG_DIR = RESULTS / "figures"
ATLAS_DIR = FIG_DIR / "atlas_55"
STAGE2_FIG = RESULTS / "gpu_stage2" / "figures"
TAB_DIR = RESULTS / "tables"
GPU_TAB = TAB_DIR / "gpu_full"
CAD_DIR = RESULTS / "cad"
PDF_DIR = REPO_ROOT / "study_pdfs"
REPLAY_PATH = RESULTS / "data" / "OUT-55_replay_bundle.npz"

st.set_page_config(page_title="SurfBlood-LCS Interactive Lab", layout="wide")
st.title("SurfBlood-LCS: Surfing Bloodstream 'Space Highways'")
st.caption(
    "Verified **Tesla T4 GPU** (Colab 5-seed + Kaggle Stage 2–3) • **55-Image Novel Atlas** • "
    "**Blender-Free 3D CAD** • **Magpylib v6.3** • **FDA/ICNIRP dB/dt Safety Meter**"
)


@st.cache_data
def load_replay() -> dict[str, np.ndarray] | None:
    if not REPLAY_PATH.exists():
        return None
    data = np.load(REPLAY_PATH)
    return {k: data[k] for k in data.files}


@st.cache_data
def load_csv(name: str, prefer_gpu: bool = True) -> pd.DataFrame | None:
    if prefer_gpu and (GPU_TAB / name).exists():
        return pd.read_csv(GPU_TAB / name)
    p = TAB_DIR / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_stl_mesh(stl_path_str: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = Path(stl_path_str).read_bytes()
    n = struct.unpack_from("<I", data, 80)[0]
    tris = np.empty((n, 3, 3), dtype=np.float32)
    off = 84
    for i in range(n):
        vals = struct.unpack_from("<12fH", data, off)
        tris[i] = np.array(vals[3:12], dtype=np.float32).reshape(3, 3)
        off += 50
    if n > 6000:
        idx = np.linspace(0, n - 1, 6000, dtype=int)
        tris = tris[idx]
    verts = tris.reshape(-1, 3)
    m = tris.shape[0]
    ii = np.arange(0, 3 * m, 3)
    return verts[:, 0], verts[:, 1], verts[:, 2], ii, ii + 1, ii + 2


replay = load_replay()
master_df = load_csv("OUT-54_data_benchmark_summary_master.csv")
stats_df = load_csv("OUT-53_stats_hypothesis_tests_table.csv")
rand_stats_df = load_csv("OUT-53_nondegenerate_random_start_stats.csv")
noise_df = load_csv("OUT-24_noise_curriculum_vs_0x_vs_greedy.csv")
obs_df = load_csv("OUT-20_real_sac_obs_ablation_colab.csv")
lam_df = load_csv("OUT-21_real_sac_lambdaE_pareto_colab.csv")
sal_df = load_csv("OUT-34_sac_autograd_saliency.csv")
bif_df = load_csv("OUT-40_bifurcation_pathology_colab.csv")
lat_df = load_csv("OUT-41_latency_stress_colab.csv")
step_df = load_csv("OUT-42_stepout_stress_colab.csv")
safety_df = load_csv("OUT-51_safety_dbdt_fda_icnirp_audit.csv")
bom_df = load_csv("OUT-59_docs_cad_bom_and_validation.csv", prefer_gpu=False)

tabs = st.tabs([
    "1. Concept & Hero GIF",
    "2. Flow & LCS Explorer",
    "3. GPU Benchmarks & Radar",
    "4. cFTLE & Saliency",
    "5. Noise, Pareto & Stress",
    "6. Interactive 3D CAD & EM",
    "7. Real Retinal & Pathology",
    "8. 55-Image Atlas, PDFs & Quiz",
])

# --- TAB 1 ---
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("PPO/SAC Energy Saved", "89.9%", "vs V-RACER (250 eps)")
    c2.metric("RMS |dB/dt| Drop", "93.5%", "25.13 → 1.63 T/s")
    c3.metric("Random-Start p-value", "2.49×10⁻²⁶", "Cliff's δ = -0.9901")
    c4.metric("20× Noise Recovery", "90.0%", "up from 65.0% (0× SAC)")
    st.markdown(
        "Magnetic helical microrobots (ABFs) swim inside pulsatile vessels. "
        "**Fighting blood flow at full power** wastes coil Joule energy ($I^2R$) and pushes `1 kHz / 4 mT` rotating fields to `25.13 T/s`. "
        "**Variable-throttle RL (`u ∈ [0, 1]`)** coasts inside attracting FTLE 'space highways' and pulses briefly near forks."
    )
    col_a, col_b = st.columns([1.2, 1.0])
    with col_a:
        ga_p = ATLAS_DIR / "FIG-29_graphical_abstract.png"
        if ga_p.exists():
            st.image(str(ga_p), caption="FIG-29: Executive 4-Panel Graphical Abstract [Tesla T4 GPU]")
    with col_b:
        gif_p = STAGE2_FIG / "OUT-26_hero_greedy_vs_sac_animation.gif"
        if gif_p.exists():
            st.image(str(gif_p), caption="OUT-26: Animated Greedy Fighter vs. SAC Highway Surfer")
    if replay is not None:
        prog = st.slider("Interactive Double-Gyre Trajectory Playback (%)", 10, 100, 100, 5)
        fig = go.Figure()
        fig.add_trace(go.Contour(x=replay["xs_dg"], y=replay["ys_dg"], z=replay["ftle_bwd"], colorscale="Greys", showscale=False, opacity=0.5))
        ng = max(2, int(len(replay["greedy_pos"]) * prog / 100))
        ns = max(2, int(len(replay["surf_pos"]) * prog / 100))
        fig.add_trace(go.Scatter(x=replay["greedy_pos"][:ng, 0], y=replay["greedy_pos"][:ng, 1], mode="lines+markers", name="Greedy Fighter", line=dict(color="#dc2626", width=2.5)))
        fig.add_trace(go.Scatter(x=replay["surf_pos"][:ns, 0], y=replay["surf_pos"][:ns, 1], mode="lines+markers", name="Variable-Throttle Surfer", line=dict(color="#0284c7", width=2.5)))
        fig.update_layout(height=360, xaxis_title="x", yaxis_title="y")
        st.plotly_chart(fig, use_container_width=True)

# --- TAB 2 ---
with tabs[1]:
    st.subheader("Interactive Flow & Lagrangian Coherent Structures (LCS)")
    if replay is not None:
        field_choice = st.selectbox("Diagnostic Field", ["Backward FTLE (Attracting)", "Forward FTLE (Repelling)", "Eulerian iLE", "LAVD (Vortex Cores)", "TRA (Rotation Average)", "Bifurcation FTLE"])
        cscale = st.selectbox("Colorscale", ["Viridis", "Inferno", "Plasma", "Cividis", "Turbo", "RdBu"])
        mapping = {
            "Backward FTLE (Attracting)": ("xs_dg", "ys_dg", "ftle_bwd"),
            "Forward FTLE (Repelling)": ("xs_dg", "ys_dg", "ftle_fwd"),
            "Eulerian iLE": ("xs_dg", "ys_dg", "ile_dg"),
            "LAVD (Vortex Cores)": ("xs_dg", "ys_dg", "lavd_dg"),
            "TRA (Rotation Average)": ("xs_dg", "ys_dg", "tra_dg"),
            "Bifurcation FTLE": ("xs_b", "ys_b", "ftle_bif"),
        }
        xk, yk, zk = mapping[field_choice]
        fig = go.Figure(go.Contour(x=replay[xk], y=replay[yk], z=replay[zk], colorscale=cscale))
        fig.update_layout(height=420, title=field_choice)
        st.plotly_chart(fig, use_container_width=True)

# --- TAB 3 ---
with tabs[2]:
    st.subheader("Verified Tesla T4 Multi-Seed Benchmarks & Radar Dominance")
    if master_df is not None:
        st.dataframe(master_df, use_container_width=True)
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(px.bar(master_df, x="policy", y="mean_joule_proxy", color="vec_rms_dbdt_T_s", title="Joule Proxy (∫B²dt) Colored by RMS dB/dt"), use_container_width=True)
        with col2:
            rad = ATLAS_DIR / "FIG-30_radar_5axis.png"
            if rad.exists():
                st.image(str(rad), caption="FIG-30: 5-Axis Normalized Radar Dominance")
    if rand_stats_df is not None:
        st.markdown("#### Non-Degenerate 150-Episode Random-Start Statistics (5× RBC Noise)")
        st.dataframe(rand_stats_df, use_container_width=True)
    if stats_df is not None:
        st.markdown("#### Multi-Seed Paired Wilcoxon Tests (`OUT-53`)")
        st.dataframe(stats_df, use_container_width=True)

# --- TAB 4 ---
with tabs[3]:
    st.subheader("Exact Neural-Policy cFTLE & PyTorch Autograd Saliency")
    c1, c2 = st.columns(2)
    with c1:
        p31 = STAGE2_FIG / "OUT-31_true_neural_sac_cftle.png"
        if p31.exists():
            st.image(str(p31), caption="OUT-31: Exact Closed-Loop SAC_NoiseCurr cFTLE vs Passive FTLE")
    with c2:
        p19 = ATLAS_DIR / "FIG-19_policy_decision_field.png"
        if p19.exists():
            st.image(str(p19), caption="FIG-19: Full-Domain Learned Throttle Field & Quiver")
    if sal_df is not None:
        st.plotly_chart(px.bar(sal_df.sort_values("autograd_saliency", ascending=True), x="autograd_saliency", y="feature", orientation="h", title="OUT-34: Exact PyTorch Autograd Saliency (SAC_NoiseCurr)", color="autograd_saliency"), use_container_width=True)
    if obs_df is not None:
        st.markdown("#### Trained 6-Tier Observability Ablation (`OUT-20`, 5× Noise)")
        st.dataframe(obs_df, use_container_width=True)

# --- TAB 5 ---
with tabs[4]:
    st.subheader("Noise Curriculum, λ_E Pareto Phase Transition & Hardware Stress")
    if noise_df is not None:
        fig_n = go.Figure()
        fig_n.add_trace(go.Scatter(x=noise_df["noise_scale"], y=noise_df["greedy_arr"], name="Greedy (u=1)", mode="lines+markers"))
        fig_n.add_trace(go.Scatter(x=noise_df["noise_scale"], y=noise_df["sac_0x_arr"], name="SAC (0× trained)", mode="lines+markers"))
        fig_n.add_trace(go.Scatter(x=noise_df["noise_scale"], y=noise_df["sac_curr_arr"], name="SAC Noise-Curriculum", mode="lines+markers", line=dict(width=3)))
        fig_n.update_layout(title="OUT-24 / OUT-37: RBC Noise Robustness (0×–30×)", xaxis_title="RBC Noise Scale (×)", yaxis_title="Arrival Rate (%)")
        st.plotly_chart(fig_n, use_container_width=True)
    if lam_df is not None:
        st.plotly_chart(px.scatter(lam_df, x="mean_joule_proxy", y="median_time_s", size="duty_cycle_pct", color="peak_dbdt_T_s", text="lambda_E", title="OUT-21 / OUT-35: Trained SAC λ_E Pareto Phase Transition"), use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        if lat_df is not None:
            st.plotly_chart(px.line(lat_df, x="lag_ms_proxy", y="arrival_pct", markers=True, title="OUT-41: Imaging/Control Latency Stress"), use_container_width=True)
    with c2:
        if step_df is not None:
            st.plotly_chart(px.line(step_df, x="f_stepout_hz", y="arrival_pct", markers=True, title="OUT-42: ABF Viscous Step-Out Cap Stress"), use_container_width=True)

# --- TAB 6: INTERACTIVE 3D CAD & LIVE dB/dt SAFETY ---
with tabs[5]:
    st.subheader("Interactive 3D Blender-Free CAD Assemblies & FDA/ICNIRP dB/dt Meter")
    cad_options = {
        "CAD-01: Helical ABF Microrobot (1000×)": (CAD_DIR / "models" / "cad01_abf_default_display_mm.stl", "#0284c7"),
        "CAD-02: Murray's-Law Bifurcation Chip & Mold": (CAD_DIR / "models" / "cad02_pdms_mold.stl", "#16a34a"),
        "CAD-03: Extruded DRIVE Retinal Phantom": (CAD_DIR / "models" / "cad03_drive_phantom_block.stl", "#e11d48"),
        "CAD-04: 3-Axis Helmholtz / 8-Coil Rig": (CAD_DIR / "models" / "cad04_coil_rig_full.stl", "#7c3aed"),
    }
    chosen_cad = st.selectbox("Inspect 3D STL Assembly (rotate, zoom, pan!)", list(cad_options.keys()))
    stl_file, col_hex = cad_options[chosen_cad]
    if stl_file.exists():
        vx, vy, vz, ii, jj, kk = load_stl_mesh(str(stl_file))
        fig3d = go.Figure(data=[go.Mesh3d(x=vx, y=vy, z=vz, i=ii, j=jj, k=kk, color=col_hex, opacity=0.92, flatshading=True)])
        fig3d.update_layout(scene=dict(aspectmode="data", xaxis_title="x (mm)", yaxis_title="y (mm)", zaxis_title="z (mm)"), height=460, title=chosen_cad)
        st.plotly_chart(fig3d, use_container_width=True)
    if bom_df is not None:
        st.dataframe(bom_df, use_container_width=True)

    st.divider()
    st.markdown("### Live FDA / AAPM / ICNIRP `dB/dt` Safety Simulator")
    s1, s2, s3 = st.columns(3)
    B_mT = s1.slider("Field Amplitude B (mT)", 0.5, 10.0, 4.0, 0.5)
    freq_hz = s2.slider("Rotation Frequency f (Hz)", 50, 2000, 1000, 50)
    duty = s3.slider("Active Duty Cycle", 0.1, 1.0, 0.30, 0.05)
    peak_dbdt = 2.0 * math.pi * freq_hz * (B_mT * 1e-3)
    vec_rms = peak_dbdt * math.sqrt(duty)
    scalar_rms = vec_rms / math.sqrt(2.0)
    tau_ms = 500.0 / max(freq_hz, 1)
    hyp_lim = 0.8 * 20.0 * (1.0 + 0.36 / tau_ms)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Peak |dB/dt|", f"{peak_dbdt:.2f} T/s", f"{peak_dbdt/hyp_lim*100:.1f}% of hyp. lim")
    m2.metric("Vector-Norm RMS", f"{vec_rms:.2f} T/s")
    m3.metric("Scalar-Axis RMS", f"{scalar_rms:.2f} T/s")
    m4.metric("Hyperbolic Proxy Lim", f"{hyp_lim:.2f} T/s", f"τ={tau_ms:.2f} ms")
    if replay is not None:
        f_b = go.Figure(go.Contour(x=replay["em_xs"], y=replay["em_zs"], z=replay["em_B"], colorscale="Plasma"))
        f_b.update_layout(height=340, xaxis_title="x (mm)", yaxis_title="z (mm)", title="Magpylib v6.3 |B| Slice (mT, center=10.57 mT, unif=93.4%)")
        st.plotly_chart(f_b, use_container_width=True)
    if safety_df is not None:
        st.dataframe(safety_df, use_container_width=True)

# --- TAB 7: REAL RETINAL MASKS & PATHOLOGY ---
with tabs[6]:
    st.subheader("Real Clinical Retinal Masks & Arterial Pathology Generalization")
    p_real = STAGE2_FIG / "OUT-03_real_retinal_masks_to_graphs.png"
    if p_real.exists():
        st.image(str(p_real), caption="OUT-03: Real Clinical DRIVE & CHASE_DB1 Vessel Masks → Skeleton Graphs")
    if bif_df is not None:
        st.markdown("#### Pulsatile Arterial Bifurcation Zero-Shot Pathology (`OUT-40`)")
        st.dataframe(bif_df, use_container_width=True)
    p40 = ATLAS_DIR / "FIG-40_bifurcation_pathology_maps.png"
    if p40.exists():
        st.image(str(p40), caption="FIG-40: Healthy vs 40% Stenosis vs 35% Aneurysm Flow Maps")

# --- TAB 8: 55-IMAGE ATLAS, 7 STUDY PDFS & 10-Q QUIZ ---
with tabs[7]:
    st.subheader("55-Image Novel Atlas Browser, Study PDFs & 10-Question Self-Check Quiz")
    atlas_imgs = sorted(ATLAS_DIR.glob("*.png")) if ATLAS_DIR.exists() else []
    st.write(f"Loaded **{len(atlas_imgs)}** novel 220-DPI images in `results/figures/atlas_55/`.")
    series_filter = st.selectbox("Filter Atlas Series", ["All (55)", "A: Fluid & LCS (FIG-01..10)", "B: cFTLE & Phase (FIG-11..18)", "C: Policy Anatomy (FIG-19..28)", "D: Benchmarks & Safety (FIG-29..39)", "E: Retinal & Swarm (FIG-40..48)", "F: CAD, Magpylib & Bio (FIG-49..55)"])
    ranges = {"A": (1, 10), "B": (11, 18), "C": (19, 28), "D": (29, 39), "E": (40, 48), "F": (49, 55)}
    if series_filter.startswith("All"):
        filtered = atlas_imgs
    else:
        lo, hi = ranges[series_filter[0]]
        filtered = [p for p in atlas_imgs if p.name.startswith("FIG-") and lo <= int(p.name[4:6]) <= hi]
    picked = st.multiselect("Select images to inspect", [p.name for p in filtered], default=[p.name for p in filtered[:6]])
    cols = st.columns(2)
    for idx, nm in enumerate(picked):
        cols[idx % 2].image(str(ATLAS_DIR / nm), caption=nm)

    st.divider()
    pdfs = sorted(PDF_DIR.glob("*.pdf")) if PDF_DIR.exists() else []
    st.markdown(f"### Study PDF Library (**{len(pdfs)}** Volumes)")
    for pdf in pdfs:
        st.download_button(f"Download {pdf.name}", pdf.read_bytes(), file_name=pdf.name, mime="application/pdf", key=pdf.name)

    if master_df is not None:
        st.download_button("Download GPU Master CSV (OUT-54)", master_df.to_csv(index=False), "OUT-54_gpu_master.csv", "text/csv")
        st.download_button("Download GPU Master JSON (OUT-54)", json.dumps(master_df.to_dict(orient="records"), indent=2), "OUT-54_gpu_master.json", "application/json")

    st.divider()
    st.markdown("### 10-Question Self-Check Quiz")
    qs = [
        ("1. Backward FTLE (tau < 0) highlights:", ["Attracting LCS highways", "Repelling LCS walls"], "Attracting LCS highways"),
        ("2. Continuous 1 kHz / 4 mT peak |dB/dt| is:", ["25.13 T/s", "4.0 T/s", "90.0 T/s"], "25.13 T/s"),
        ("3. Dominant safety mechanism at 1 kHz:", ["Peripheral Nerve Stimulation (dB/dt)", "GHz RF SAR Heating"], "Peripheral Nerve Stimulation (dB/dt)"),
        ("4. Bang-bang 30% duty cuts:", ["Joule power 70% (peak dB/dt stays 25.13 T/s)", "Peak dB/dt by 70%"], "Joule power 70% (peak dB/dt stays 25.13 T/s)"),
        ("5. Which retinal dataset is confirmed CC-BY-4.0?", ["FIVES", "DRIVE", "STARE"], "FIVES"),
        ("6. Exact closed-loop neural cFTLE (OUT-31) showed SAC:", ["Straightens & locks the saddle ridge", "Eliminates all shear"], "Straightens & locks the saddle ridge"),
        ("7. Noise curriculum (0×→20×) raised 20× arrival from 65% to:", ["90.0%", "40.0%", "55.0%"], "90.0%"),
        ("8. Raising λ_E from 0.0 to 2.0 dropped peak dB/dt to:", ["12.75 T/s", "25.13 T/s", "32.0 T/s"], "12.75 T/s"),
        ("9. In Magpylib v6.3, what SI unit does getB() return?", ["Tesla (T)", "Gauss", "milliTesla (mT)"], "Tesla (T)"),
        ("10. Non-degenerate SAC_NoiseCurr vs Greedy p-value (5× noise, 150 eps):", ["2.49×10⁻²⁶", "0.42", "0.08"], "2.49×10⁻²⁶"),
    ]
    score = 0
    for qtxt, opts, ans in qs:
        pick = st.radio(qtxt, opts, index=None, key=qtxt)
        if pick == ans:
            score += 1
    if st.button("Grade 10-Question Quiz"):
        st.success(f"Score: {score} / 10 (See Vol 06 PDF for the 40-question Viva Bank & Vol 07 for the Complete 55-Image Atlas Guide!)")
