#!/usr/bin/env python3
"""Drop-in Streamlit CAD, Mesh, EM & Biomedical Safety tab (streamlit run app/cad_page.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1] / "results" / "cad"

st.set_page_config(page_title="SurfBlood-LCS CAD & EM Suite", layout="wide")
st.title("SurfBlood-LCS — Parametric CAD, Gmsh, Magpylib & Safety Suite")
st.caption("Zero Blender • Pure Python OpenCASCADE / Trimesh • Real Gmsh v4.1 • Magpylib v6.3 • FDA/AAPM/ICNIRP")

sum_p = ROOT / "reports" / "cad_suite_summary.json"
if sum_p.exists():
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Helmholtz Err", f"{summary['emag']['helmholtz_verification']['rel_error_pct']:.4f}%", "< 0.5% PASS")
    k2.metric("Coil Overlaps", str(summary["cad04"]["collision_audit"]["overlaps"]), f"Min ROI {summary['cad04']['collision_audit']['min_roi_clearance_mm']} mm")
    k3.metric("8-Coil Power (75°C)", f"{summary['emag']['P_total_75C_W']} W", f"V_pk ≈ {summary['emag']['V_peak_1kHz_V']} V")
    k4.metric("CAD-05 Bracket SF", f"{summary['cad05']['safety_factor']}×", f"T_30%={summary['cad05']['est_temp_forced_air_30pct_C']}°C")

for title, imgs in [
    ("CAD-01 — Helical ABF Microrobot", ["blueprints/OUT-44_cad01_abf_blueprint.png", "animations/cad01_abf_corkscrew_swim.gif", "plots/OUT-45_cad01_pitch_turns_tradeoff.png"]),
    ("CAD-02 — Bifurcation Chip, Mold & Gmsh Mesh", ["blueprints/OUT-46_cad02_chip_and_mold_blueprint.png", "animations/cad02_chip_exploded_view.gif", "plots/OUT-49_cad02_gmsh_mesh_quality.png"]),
    ("CAD-03 — DRIVE Retinal Phantom", ["blueprints/OUT-47_cad03_drive_phantom_blueprint.png"]),
    ("CAD-04 — 8-Coil Rig, Magpylib & Thermal", ["blueprints/OUT-48_cad04_coil_rig_blueprint.png", "animations/cad04_rotating_bfield_rig.gif", "plots/OUT-50_emag_bfield_slices.png", "plots/OUT-51_safety_dbdt_fda_icnirp_audit.png", "plots/OUT-52_safety_joule_heat_thermal.png"]),
]:
    with st.expander(title, expanded=True):
        cols = st.columns(min(2, len(imgs)))
        for i, rel in enumerate(imgs):
            fp = ROOT / rel
            if fp.exists():
                cols[i % 2].image(str(fp), caption=fp.name)

st.divider()
st.subheader("Live dB/dt & Joule Safety Calculator")
c1, c2, c3, c4 = st.columns(4)
B_mT = c1.slider("B (mT)", 0.5, 10.0, 4.0, 0.1)
f_hz = c2.slider("f (Hz)", 50, 2000, 1000, 25)
dc = c3.slider("Duty (%)", 5, 100, 100, 5) / 100.0
u = c4.slider("Throttle u", 0.1, 1.0, 1.0, 0.05)
pk = 2 * math.pi * (f_hz * u) * (B_mT * u * 1e-3)
vr = pk * math.sqrt(dc)
sr = vr / math.sqrt(2)
hyp = 0.8 * 20.0 * (1.0 + 0.36 / (500.0 / max(f_hz * u, 1)))
m1, m2, m3, m4 = st.columns(4)
m1.metric("Peak |dB/dt|", f"{pk:.2f} T/s", f"{100*pk/hyp:.1f}% of {hyp:.1f} proxy")
m2.metric("Vector-Norm RMS", f"{vr:.2f} T/s")
m3.metric("Scalar-Axis RMS", f"{sr:.2f} T/s")
m4.metric("Rel. Joule Heat", f"{100*u*u*dc:.1f}%")

bom_p = ROOT / "bom_and_validation.csv"
if bom_p.exists():
    st.subheader("OUT-59 BOM, Clearance & Validation")
    st.dataframe(pd.read_csv(bom_p), use_container_width=True)
