#!/usr/bin/env python3
"""Compile the 6-volume progressive team study PDF pack (OUT-57: Vol 01 - Vol 06).

Uses ReportLab cleanly for deterministic zero-system-dep PDF compilation (WeasyPrint optional).
Embeds live generated figures from results/figures/.
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "results" / "figures"
OUT_DIR = REPO_ROOT / "study_pdfs"
RESULTS_PDF_DIR = REPO_ROOT / "results" / "study_pdfs"

VIVA_40_QA = [
    ("Q01. Why can't we just fight blood flow at full magnetic power?", "Full continuous thrust wastes Joule energy (I^2 R), heats coils, and pushes 1 kHz / 4 mT peak dB/dt to 25.13 T/s (above legacy 20 T/s normal mode)."),
    ("Q02. What is an FTLE field in plain language?", "A map showing how quickly neighboring water particles stretch apart (forward, repelling ridges) or pile together (backward, attracting highways)."),
    ("Q03. What distinguishes forward vs. backward FTLE?", "Forward (tau > 0) reveals repelling LCS separatrices; backward (tau < 0) reveals attracting LCS transport highways."),
    ("Q04. Why stop particle advection early when it exits a blood vessel?", "Per Shadden & Taylor (2008), dividing by actual elapsed exit time prevents artificial boundary distortion."),
    ("Q05. Why include a discrete-loss / MPC baseline (arXiv:2506.15902)?", "Reviewers will ask why RL is needed when velocity fields are known; MPC isolates where stochastic RL wins under heavy RBC noise."),
    ("Q06. What is controlled FTLE (cFTLE)?", "FTLE computed on closed-loop controlled trajectories (flow + RL policy) exposing cost-to-goal separatrices that shift with lambda_E."),
    ("Q07. How does variable throttle differ from bang-bang duty cycling?", "Bang-bang at 30% duty slashes Joule heat 70% yet keeps peak pulse dB/dt at 25.13 T/s; continuous throttle u in [0,1] cuts BOTH peak dB/dt and Joule heat."),
    ("Q08. Which frequency regime dominates at f = 1 kHz?", "Below 100 kHz, ICNIRP RF SAR heating does not apply; induced electric-field peripheral nerve stimulation (PNS) from dB/dt dominates."),
    ("Q09. Show the 4 mT / 1 kHz peak dB/dt calculation.", "|dB/dt|_peak = 2*pi*f*B = 2*pi*(1000)*(0.004) = 25.133 T/s."),
    ("Q10. What is the first-order hyperbolic normal-mode proxy at tau = 0.5 ms?", "0.8 * 20 * (1 + 0.36 / 0.5) = 27.52 T/s, so continuous 4 mT / 1 kHz consumes 91.3% of that proxy threshold."),
    ("Q11. Why distinguish vector-norm RMS vs. single-axis scalar RMS dB/dt?", "A circularly polarized field has vector magnitude sqrt(2) times a single axis's RMS; mixing them misstates safety margin."),
    ("Q12. What FDA guidance grounds the static and SAR limits?", "FDA Final Guidance (June 2014, Docket FDA-2020-D-0957, 21 CFR 892.1000): >8 T adult, >4 T neonate, >4 W/kg WB SAR, >3.2 W/kg head SAR."),
    ("Q13. What regulatory document is still pending verification?", "ICNIRP's intermediate low-frequency (1 Hz–100 kHz) guideline is marked TODO_VERIFY_FROM_PDF for final thesis submission."),
    ("Q14. What blood properties did Shadden & Taylor (2008) use?", "rho = 1060 kg/m^3, Newtonian mu = 0.004 Pa*s (nu = 3.77e-6 m^2/s), rigid walls."),
    ("Q15. What did PMC3886852 omit that we explicitly report?", "Reynolds (Re) and Womersley (Wo) numbers; OUT-05 computes Re, Wo, St, and Pe for every environment."),
    ("Q16. Why do capillaries challenge the Newtonian assumption?", "Hematocrit and the Fåhræus–Lindqvist effect alter apparent viscosity below ~300 um diameter."),
    ("Q17. What is Murray's law at arterial bifurcations?", "r_parent^3 = r_d1^3 + r_d2^3, minimizing combined viscous and metabolic cost; for equal splits r_d = r_0 / 2^(1/3)."),
    ("Q18. How is the helical ABF designed to avoid RBC jamming?", "Amoudruz et al. (2025) pair a spherical head with a helical tail driven by a uniform rotating magnetic field."),
    ("Q19. Which base-paper parameters remain TODO_VERIFY_FROM_PDF?", "Exact ABF head/tail radii, helix pitch, magnetic moment exponent, Mirheo RBC calibration constants, and exact noise-sweep arrival %."),
    ("Q20. What RL algorithm did Amoudruz et al. (2025) use?", "Off-policy actor-critic V-RACER implemented in Korali, trained in reduced-order flow and transferred to DPD+RBC."),
    ("Q21. How do we emulate V-RACER in our benchmark?", "A constant-throttle (u = 1.0) PPO proxy baseline without coasting penalty."),
    ("Q22. Why avoid training a U-Net on DRIVE first?", "DRIVE ships manual binary vessel masks; skeletonizing manual masks directly saves GPU/tokens and eliminates segmentation error confounding."),
    ("Q23. Which retinal dataset allows redistribution under CC-BY-4.0?", "FIVES (800 images across Normal, AMD, DR, Glaucoma). DRIVE/STARE/CHASE_DB1/HRF remain gitignored."),
    ("Q24. What is the 'Price of Partial Observability'?", "The performance/energy gap comparing Oracle global FTLE vs. Pre-scan cardiac template vs. Local reactive sensing."),
    ("Q25. How do phase-space LCS differ from passive 2D flow LCS?", "Phase-space LCS couple fluid velocity with bounded active swimming velocity, explaining vortex trapping escape."),
    ("Q26. What are LAVD and TRA?", "Lagrangian Averaged Vorticity Deviation and Trajectory Rotation Average — objective elliptic LCS diagnostics for vortex traps."),
    ("Q27. What is Eulerian iLE's trade-off vs. Lagrangian FTLE?", "iLE uses the instantaneous strain tensor (O(1) cost, fast for sensing) but misses finite-time transport memory."),
    ("Q28. Why does zero-shot transfer matter clinically?", "Retinal vessels vary widely across Normal, DR, AMD, and Glaucoma morphologies; a policy must generalize without per-patient retraining."),
    ("Q29. How do you model magnetic actuation lag and step-out?", "FIFO action delay buffer and capping rotation frequency at f_stepout with speed collapse above step-out."),
    ("Q30. Distinguish magnetic force on saturated ferromagnetic vs. paramagnetic swimmers.", "Saturated ferromagnetic scales with |grad B|; unsaturated paramagnetic scales with B . grad B."),
    ("Q31. Why skip Blender completely?", "OpenCASCADE BREP CAD-as-code (build123d) preserves exact analytic geometry, volumes, clearances, STEP export, and Gmsh meshing."),
    ("Q32. What does Magpylib v6 compute for CAD-04?", "Vectorized analytical 3D B(x) and |grad B| across the 100 mm ROI plus Joule power I^2 R proxies."),
    ("Q33. Why use paired Wilcoxon signed-rank tests + Cliff's delta?", "RL rollouts and arrival metrics are non-Gaussian; non-parametric paired tests + 95% bootstrap CIs avoid normality violations."),
    ("Q34. What prevents reward hacking via drifting indefinitely?", "A positive arrival bonus paired with per-step time penalty dominates the energy savings of stalling."),
    ("Q35. What are typical failure modes logged in OUT-33?", "Elliptic vortex trap capture, wrong-branch lock-in at bifurcations, wall stalling, and timeout."),
    ("Q36. Why run smoke tests locally and full runs on Colab?", "Low-dim Gymnasium sweeps stay fast locally in --smoke mode; 10-seed full evaluations and CNN sweeps leverage Colab GPUs."),
    ("Q37. How is DS-PPO integrated as a Chapter-4 extension?", "OUT-43 implements a permutation-invariant centroid-plus-repulsion multi-ABF swarm prototype inspired by PRE 10.1103/bdjn-fvyd."),
    ("Q38. What unmodeled biomedical constraints bound our claims?", "Immune clearance, biodegradability, hemolysis shear limits, real-time imaging latency, compliant FSI walls, and 3D capillary depth."),
    ("Q39. Why are .agents/workflows/ avoided in this repo?", "Antigravity deprecated legacy workflows in favor of progressive-disclosure Agent Skills in .agents/skills/*/SKILL.md."),
    ("Q40. What ensures this repo is fully reproducible?", "Pinned pyproject.toml, seeded configs, OUT-56 manifest JSON, offline synthetic dataset fallback, CI pytest/ruff gates, and Colab notebooks."),
]


def _add_fig(story: list, filename: str, caption: str, width: float = 6.2) -> None:
    candidates = [
        REPO_ROOT / "results" / "figures" / "atlas_55" / filename,
        REPO_ROOT / "results" / "gpu_stage2" / "figures" / filename,
        FIG_DIR / filename,
    ]
    p = next((c for c in candidates if c.exists()), None)
    if p is not None:
        img = Image(str(p), width=width * inch, height=width * 0.50 * inch, kind="proportional")
        story.append(img)
        story.append(Paragraph(f"<i>{caption}</i>", getSampleStyleSheet()["Italic"]))
        story.append(Spacer(1, 0.14 * inch))


def _build_vol(filename: str, vol_num: str, title: str, subtitle: str, sections: list[tuple[str, list[str], str | None]]) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / filename
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Title"], textColor=colors.HexColor("#0f172a"), fontSize=20, spaceAfter=6)
    sub = ParagraphStyle("Sub", parent=styles["Normal"], textColor=colors.HexColor("#475569"), fontSize=11, spaceAfter=18)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], textColor=colors.HexColor("#0369a1"), spaceBefore=12, spaceAfter=6)
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.6, leading=13.5, spaceAfter=6)

    doc = SimpleDocTemplate(str(out_path), pagesize=letter, leftMargin=0.65 * inch, rightMargin=0.65 * inch, topMargin=0.65 * inch, bottomMargin=0.65 * inch)
    story: list = [
        Paragraph(f"SurfBlood-LCS Team Study Curriculum — {vol_num}", sub),
        Paragraph(title, h1),
        Paragraph(subtitle, sub),
        Spacer(1, 0.12 * inch),
    ]
    for heading, paras, fig in sections:
        story.append(Paragraph(heading, h2))
        for txt in paras:
            story.append(Paragraph(txt, body))
        if fig:
            _add_fig(story, fig[0], fig[1])
    doc.build(story)
    return out_path


def build_all_volumes() -> list[Path]:
    built: list[Path] = []
    built.append(_build_vol(
        "Vol_01_Kayaking_Through_Rapids_Intuition_Glossary.pdf",
        "Volume 01",
        "Kayaking Through Rapids: Intuition & Visual Glossary",
        "For new teammates & undergrads — analogies, terms, and reading roadmap.",
        [
            ("1. The Big Idea: Surfing Instead of Fighting", [
                "Imagine kayaking down a branching river toward a specific dock. Paddling flat-out against every eddy exhausts you immediately. Instead, smart kayakers spot fast-moving currents ('space highways'), glide passively with them, and paddle briefly only when crossing a divide near a fork.",
                "In SurfBlood-LCS, a magnetic helical microrobot (Artificial Bacterial Flagellum, ABF) navigates pulsatile bloodstream flows using the same principle: coast inside attracting Lagrangian Coherent Structures (LCS) and pulse magnetic fields briefly near hyperbolic saddles."
            ], ("FIG-29_graphical_abstract.png", "Figure 1.1: Executive Graphical Abstract — Space Highways, Fight vs Surf, Decision Map & Safety [Tesla T4 GPU].")),
            ("2. Core Glossary", [
                "<b>FTLE (Finite-Time Lyapunov Exponent):</b> Measures stretching of nearby fluid particles. Forward (tau &gt; 0) marks repelling walls; backward (tau &lt; 0) marks attracting highways.",
                "<b>cFTLE (Controlled FTLE):</b> FTLE computed on closed-loop controlled trajectories (flow + RL policy) revealing cost-to-goal barriers.",
                "<b>ABF:</b> Helical microswimmer driven by a rotating uniform magnetic field (f = 1 kHz, ~4 mT representative rig).",
                "<b>dB/dt &amp; PNS:</b> Time rate of change of magnetic field inducing electric fields that can stimulate peripheral nerves at 1 kHz.",
                "<b>Murray's Law:</b> Biological branching rule r_parent^3 = r_d1^3 + r_d2^3 balancing drag and metabolic cost."
            ], ("OUT-01_env_double_gyre_snapshots.png", "Figure 1.2: Time-periodic double-gyre streamlines, vorticity & oscillating saddle [SMOKE].")),
            ("3. Recommended Reading Roadmap", [
                "Week 1: This Volume 01 + interactive Concept Lab tab in the Streamlit app. Week 2: Volume 02 (Amoudruz et al. 2025) and Volume 03 (Shadden &amp; Taylor 2008). Week 3: Volume 04 (2024–2026 novelty) + Volume 05 (Code/CAD/Colab). Defense Prep: Volume 06 (FDA/ICNIRP safety &amp; 40 Q&amp;As)."
            ], None),
        ],
    ))
    built.append(_build_vol(
        "Vol_02_Deep_Dive_Amoudruz_2025_ABF_DPD.pdf",
        "Volume 02",
        "Deep Dive: Amoudruz, Litvinov & Koumoutsakos (2025)",
        "Helical ABF physics, Mirheo DPD+RBC transfer, V-RACER, and PDF verification checklist.",
        [
            ("1. Primary Paper Overview (arXiv:2404.02171v2)", [
                "Posted v1 Mar 29, 2024; revised v2 May 13, 2025 (Harvard SEAS). Investigates a helical ABF (spherical head + helical tail) designed to avoid jamming inside red blood cells (RBCs) simulated via Mirheo dissipative particle dynamics (DPD).",
                "Training directly in DPD blood simulations is prohibitively expensive, so policies are learned with off-policy actor-critic V-RACER (Korali) in a reduced-order stochastic retinal capillary model reconstructed from a fundus mask, then transferred to fine-grained DPD."
            ], ("OUT-03_real_retinal_masks_to_graphs.png", "Figure 2.1: Real clinical DRIVE & CHASE_DB1 vessel masks converted to skeleton Poiseuille graphs [Kaggle T4 GPU].")),
            ("2. Missing Primary-PDF Parameters (TODO_VERIFY_FROM_PDF)", [
                "Before finalizing journal manuscripts, verify directly inside docs/papers/2404.02171v2.pdf: (a) final journal venue &amp; DOI, (b) ABF head/tail radii &amp; helix pitch, (c) magnetic moment exponent (1e[?] N*m/T), (d) Mirheo RBC calibration constants, (e) exact reward shaping coefficients, and (f) exact noise-sweep arrival percentages."
            ], ("OUT-07_env_rbc_noise_calibration_hist.png", "Figure 2.2: Heavy-tailed stochastic RBC perturbation scale comparison [SMOKE].")),
        ],
    ))
    built.append(_build_vol(
        "Vol_03_Shadden_Taylor_2008_LCS_Math.pdf",
        "Volume 03",
        "Deep Dive: Shadden & Taylor (2008) & LCS Mathematics",
        "Cauchy-Green tensor, FTLE exit-time handling, elliptic LAVD/TRA, and retinal highways.",
        [
            ("1. Cardiovascular FTLE Formulation (PMC3886852)", [
                "Given flow map phi_t^{t+tau}(x), the right Cauchy-Green deformation tensor is S = (d phi/dx)^T (d phi/dx), and scalar FTLE is sigma(x, t, tau) = (1 / |tau|) ln(sqrt(lambda_max(S))). Forward tau &gt; 0 exposes repelling LCS; backward tau &lt; 0 exposes attracting LCS.",
                "Blood properties verified from PMC3886852: rho = 1060 kg/m^3, Newtonian mu = 0.004 Pa*s, rigid walls. Early exit-time advection prevents artificial boundary ridges. Explicit Re, Wo, St, and Pe are added in OUT-05."
            ], ("OUT-09_lcs_double_gyre_ftle_fwd_bwd.png", "Figure 3.1: Forward (repelling) vs. backward (attracting) FTLE fields [SMOKE].")),
            ("2. Vascular Separation & Elliptic Trapping", [
                "Our pulsatile Murray's-law bifurcation captures carotid-sinus-like separation LCS, while LAVD and Trajectory Rotation Average (TRA) highlight coherent elliptic recirculation traps."
            ], ("OUT-12_lcs_bifurcation_separation_lcs.png", "Figure 3.2: Bifurcation sinus separation & attracting LCS [SMOKE].")),
            ("3. Retinal Capillary Space Highways", [
                "Applied to Poiseuille retinal trees, backward FTLE maps natural high-flow transport highways linking parent inlets to distal lesions."
            ], ("OUT-13_lcs_drive_retinal_ftle_corridors.png", "Figure 3.3: DRIVE retinal backward FTLE corridors [SMOKE].")),
        ],
    ))
    built.append(_build_vol(
        "Vol_04_2024_2026_Frontier_Novelty_Blueprint.pdf",
        "Volume 04",
        "2024–2026 Frontier Survey & Four-Paper PhD Blueprint",
        "cFTLE, phase-space barriers, discrete-loss MPC (2506.15902), DS-PPO/TRA, and cross-cohort transfer.",
        [
            ("1. Positioning Against Competing Literature", [
                "Karnakov, Amoudruz &amp; Koumoutsakos (arXiv:2506.15902) demonstrate deterministic discrete-loss trajectory optimization. We benchmark shooting-MPC directly against variable-throttle RL to isolate stochastic robustness under RBC kicks.",
                "Krishna et al. introduced controlled FTLE (cFTLE) in geophysical flows; we bring cFTLE into pulsatile bifurcating microvessels and tie barrier shifts directly to energy penalty lambda_E."
            ], ("OUT-31_true_neural_sac_cftle.png", "Figure 4.1: Exact closed-loop SAC_NoiseCurr neural cFTLE vs. passive FTLE [Kaggle T4 GPU].")),
            ("2. Four-Paper Dissertation Arc", [
                "<b>Paper 1:</b> Variable-throttle pulse-and-coast RL vs. V-RACER proxy &amp; MPC across 3 environments. <b>Paper 2:</b> Bio-vascular cFTLE &amp; elliptic phase-space barrier breach gamma(t). <b>Paper 3:</b> Zero-shot generalization across DRIVE, STARE, CHASE_DB1, HRF, FIVES (Normal/DR/AMD/Glaucoma), and RAVIR. <b>Paper 4:</b> Blender-free CAD, Magpylib coil testbed, FDA/ICNIRP dB/dt limits, and DS-PPO swarm extension."
            ], ("OUT-39_eval_zero_shot_retinal_matrix.png", "Figure 4.2: Zero-shot cross-cohort retinal transfer heatmap [SMOKE].")),
        ],
    ))
    built.append(_build_vol(
        "Vol_05_Hands_On_Code_CAD_Colab_Playbook.pdf",
        "Volume 05",
        "Hands-On Code, Blender-Free CAD & Colab GPU Playbook",
        "Gymnasium MDP contract, SB3 tuning, build123d + Magpylib workflow, stats & Git hygiene.",
        [
            ("1. Software Architecture & Offline-First Smoke Flow", [
                "All source lives in src/microrl_lcs/ with clean layers: envs, lcs, agents, cad, emag_safety, eval, and viz. Run <code>python scripts/run_smoke.py</code> locally (1 seed, fast grids) and offload 10-seed headline evaluations to Colab notebooks <code>00_</code>–<code>05_</code>."
            ], ("FIG-30_radar_5axis.png", "Figure 5.1: 5-Axis Normalized Radar Dominance across real multi-seed GPU runs [Tesla T4].")),
            ("2. Blender-Free CAD & Magpylib Electromagnetics", [
                "CAD-01 (helical ABF), CAD-02 (Murray's-law bifurcation chip &amp; PDMS mold), CAD-03 (DRIVE phantom), and CAD-04 (3-axis Helmholtz / 8-coil rig) export validated STL/STEP without Blender. Magpylib computes 3D |B| and |grad B| across the 100 mm ROI."
            ], ("OUT-50_emag_magpylib_bfield_3d_slices.png", "Figure 5.2: Magpylib 3D magnetic field & gradient slices [SMOKE].")),
        ],
    ))
    # Vol 06 with 40-question Viva Bank
    qa_rows = [[Paragraph(f"<b>{q}</b>", ParagraphStyle("Q", fontSize=8.0, leading=10)), Paragraph(a, ParagraphStyle("A", fontSize=8.0, leading=10))] for q, a in VIVA_40_QA]
    qa_table = Table(qa_rows, colWidths=[2.65 * inch, 4.45 * inch], repeatRows=0)
    qa_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    v6_path = OUT_DIR / "Vol_06_Safety_Translation_40Q_Viva_Bank.pdf"
    styles = getSampleStyleSheet()
    doc6 = SimpleDocTemplate(str(v6_path), pagesize=letter, leftMargin=0.6 * inch, rightMargin=0.6 * inch, topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    s6 = [
        Paragraph("SurfBlood-LCS Team Study Curriculum — Volume 06", styles["Italic"]),
        Paragraph("Safety, Clinical Translation & 40-Question Viva Bank", styles["Title"]),
        Spacer(1, 0.08 * inch),
        Paragraph("<b>Regulatory Basis (Device-Level Analogies, NOT Clinical Clearance):</b> FDA June 2014 (Docket FDA-2020-D-0957), Legacy AAPM/IEC MRI dB/dt slides (20 T/s normal; hyperbolic 0.8*20*(1+0.36/tau_ms)), ICNIRP Static (2009) &amp; RF (2020, 41°C local limit). At 4 mT / 1 kHz, peak |dB/dt| = 25.133 T/s (91.3% of 27.52 T/s proxy limit).", styles["Normal"]),
        Spacer(1, 0.10 * inch),
    ]
    _add_fig(s6, "OUT-51_safety_dbdt_fda_icnirp_audit.png", "Figure 6.1: Peak vs. vector-RMS vs. scalar-RMS dB/dt audit [SMOKE].", width=5.9)
    s6.append(PageBreak())
    s6.append(Paragraph("40-Question PhD Defense / Viva Preparation Bank", styles["Heading2"]))
    s6.append(Spacer(1, 0.06 * inch))
    s6.append(qa_table)
    doc6.build(s6)
    built.append(v6_path)

    # Vol 07: Complete 55-Image Atlas, 3D CAD Simulations & Verified Tesla T4 GPU Results Guide
    v7 = _build_vol(
        "Vol_07_Complete_Output_Atlas_CAD_and_GPU_Results_Guide.pdf",
        "Volume 07",
        "Complete Output Atlas, 3D CAD & Verified Tesla T4 Results Guide",
        "Visual walkthrough of all 60+ outputs, 55-image novel atlas (Series A–F), real clinical masks, and 3D Blender-free CAD simulations.",
        [
            ("1. Executive Results Summary (Tesla T4 GPU — Real Executed Runs)", [
                "<b>5-Seed Double-Gyre Benchmark (OUT-54, 250 eps/RL):</b> PPO = 100.0% arrival, J=9.198 (-89.9% vs V-RACER 90.880), 35.1% duty, 6.28 T/s peak / 1.63 T/s RMS dB/dt. SAC = 100.0% arrival, J=9.323 (-89.7%), 34.1% duty, 7.84 T/s peak / 1.89 T/s RMS. Greedy = 100.0%, J=107.200, 25.13 T/s. Discrete-Loss MPC = 100.0%, J=123.587.",
                "<b>Non-Degenerate 150-Episode Random-Start Stats (OUT-53, 5x noise):</b> SAC_NoiseCurr (100.0% arr, 33.775 J) vs Greedy (97.33% arr, 144.896 J), mean_diff=-111.121, 95% CI [-122.172, -101.338], Cliff's delta=-0.9901, p=2.49e-26.",
                "<b>Noise-Curriculum Recovery (OUT-24 / OUT-37):</b> 20x RBC noise improved from 65.0% (0x SAC) to <b>90.0%</b> (SAC_NoiseCurr, 51.74 J vs 129.12 J Greedy). 30x RBC noise: 85.0% at 47.91 J (63.5% energy savings).",
                "<b>lambda_E Pareto Phase Transition (OUT-21):</b> Raising lambda_E from 0.0 to 2.0 keeps 100% arrival while reducing Joule 63.48 -&gt; 6.05, duty 99.55% -&gt; 14.61%, and peak |dB/dt| 25.13 -&gt; 12.75 T/s."
            ], ("FIG-55_atlas_contact_sheet.png", "Figure 7.1: 9-panel highlights contact sheet indexing the 55-image novel scientific atlas.")),
            ("2. Guide to the 55-Image Novel Atlas (Series A through F)", [
                "<b>Series A (FIG-01–FIG-10):</b> Fluid physics — Okubo-Weiss Q, vorticity, Cauchy-Green eigenvectors, forward/backward FTLE, saddle profile, multi-horizon sharpening, LAVD, TRA, iLE vs FTLE residual, residence time.",
                "<b>Series B (FIG-11–FIG-18):</b> Active cFTLE &amp; phase-space barriers — neural SAC cFTLE, 4-phase breathing mosaic, phase-space trap breach gamma(t), tailwind map, hexbin u vs FTLE, departure phase cost, stochastic cFTLE std, cost-to-goal landscape.",
                "<b>Series C (FIG-19–FIG-28):</b> Policy anatomy — full-domain throttle field, 4-phase breathing, policy divergence/curl, KDE, control stiffness, alignment polar rose, 35-start funnel bundle, exact 12x2 autograd Jacobian saliency, divergence timeline.",
                "<b>Series D (FIG-29–FIG-39):</b> Benchmarks &amp; safety — graphical abstract, 5-axis radar, telemetry ribbon, bars, (B, f) safe-zone operating plane, peak/vec-RMS/scalar-RMS bars, thermal margin, noise-curriculum curves, Pareto bubble, savings waterfall, 5x noise violin.",
                "<b>Series E (FIG-40–FIG-48):</b> Arterial bifurcations, retinal cohorts &amp; swarm — pathology maps (healthy/stenosis/aneurysm), wall shear, bifurcation FTLE, pulse rose (schematic), cohort fingerprint, zero-shot bars, Poiseuille r^-4 surge, 10-ABF swarm trajectories &amp; CDF.",
                "<b>Series F (FIG-49–FIG-55):</b> Hardware, Magpylib 3D &amp; biophysics — 3-slice |B| maps, |grad B| force vectors, 3D coil geometry, ABF pitch x radius RFT map, Fahraeus-Lindqvist viscosity curve, operability heatmap (analytical), contact sheet."
            ], ("OUT-24_noise_curriculum_recovery.png", "Figure 7.2: Noise-curriculum recovery across 0x–30x RBC perturbations [Kaggle T4 GPU].")),
            ("3. Blender-Free 3D Parametric CAD Simulations (CAD-01..CAD-04)", [
                "All four assemblies export validated watertight STL meshes (and native OpenCASCADE STEP when build123d extra is installed) with zero Blender dependencies. CAD-01 models the spherical-head helical ABF (1000x demo scale). CAD-02 models the Murray's-law bifurcation microfluidic chip &amp; PDMS mold. CAD-03 extrudes the DRIVE retinal capillary phantom. CAD-04 builds the 3-axis Helmholtz / 8-coil manipulation rig paired with Magpylib v6.3 (10.572 mT center, 93.36% uniformity, 0.0564 T/m mean grad)."
            ], ("OUT-44_cad_abf_microrobot_assembly.png", "Figure 7.3: 3D shaded render of CAD-01 helical ABF microrobot STL.")),
            ("4. Microfluidic Chips, Retinal Phantom & Coil Rig Renders", [
                "CAD-02 and CAD-03 support wet-lab fabrication sizing (internal fluid volume, priming volume, wall thickness) while CAD-04 frames the central 100 mm workspace ROI around the microscope objective clearance bore."
            ], ("OUT-46_cad_bifurcation_chip_and_mold.png", "Figure 7.4: 3D shaded render of CAD-02 Murray's-law bifurcation microfluidic chip.")),
            ("5. Coil Rig Geometry & Real Clinical Mask Validation", [
                "Real DRIVE (80 files -&gt; 23-edge skeleton graph) and CHASE_DB1 (56 files -&gt; 24-edge graph) masks were extracted on Kaggle GPU. STARE mirror returned 0 image matches and is documented transparently in OUT-08_real_retinal_fetch_audit.csv."
            ], ("OUT-48_cad_coil_rig_assembly.png", "Figure 7.5: 3D shaded render of CAD-04 3-axis Helmholtz / OctoMag-style coil rig.")),
        ],
    )
    built.append(v7)
    return built


def main() -> None:
    paths = build_all_volumes()
    print(f"[build_pdfs] Generated {len(paths)} PDFs in {OUT_DIR}:")
    for p in paths:
        print(f"  - {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
