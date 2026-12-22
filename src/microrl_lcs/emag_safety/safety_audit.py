"""Biomedical dB/dt safety auditor (4 profiles, (f,B) contour, thermal sweep) -> OUT-51, OUT-52."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..cad.utils import load_cad_params


def hyperbolic_lim_T_s(tau_ms: float) -> float:
    return 0.8 * 20.0 * (1.0 + 0.36 / max(tau_ms, 1e-6))


def run_safety_and_thermal_audit(dirs: dict[str, Path], P_total_75C_W: float = 40.0) -> dict[str, Any]:
    params = load_cad_params()
    ps = params["em_safety"]
    B_nom_mT, f_nom = 4.0, 1000.0
    peak_nom = 2.0 * math.pi * f_nom * (B_nom_mT * 1e-3)  # 25.133 T/s

    profiles = [
        ("Continuous_100pct", 4.0, 1000.0, 1.0, peak_nom, peak_nom, peak_nom / math.sqrt(2.0), 1.00),
        ("BangBang_30pct_Coast", 4.0, 1000.0, 0.30, peak_nom, peak_nom * math.sqrt(0.30), (peak_nom * math.sqrt(0.30)) / math.sqrt(2.0), 0.30),
        ("VariableThrottle_RL_Proxy", 2.8, 700.0, 0.45, 2 * math.pi * 700 * 0.0028, 2 * math.pi * 700 * 0.0028 * math.sqrt(0.45), (2 * math.pi * 700 * 0.0028 * math.sqrt(0.45)) / math.sqrt(2.0), 0.49 * 0.45),
        ("SafeCapped_20Ts_Throttle", 3.183, 1000.0, 0.60, 20.0, 20.0 * math.sqrt(0.60), (20.0 * math.sqrt(0.60)) / math.sqrt(2.0), (3.183 / 4.0) ** 2 * 0.60),
    ]
    rows = []
    for mode, B_mT, f_hz, dc, pk, vrms, srms, j_rel in profiles:
        tau_ms = 500.0 / f_hz
        h_lim = hyperbolic_lim_T_s(tau_ms)
        rows.append({
            "mode": mode, "B_eff_mT": round(B_mT, 3), "f_eff_hz": round(f_hz, 1), "duty_cycle": dc,
            "tau_proxy_ms": round(tau_ms, 3), "peak_dbdt_T_s": round(pk, 3),
            "vec_rms_dbdt_T_s": round(vrms, 3), "scalar_rms_dbdt_T_s": round(srms, 3),
            "hyp_limit_T_s": round(h_lim, 3), "util_legacy_20_pct": round(100.0 * pk / 20.0, 2),
            "util_hyp_pct": round(100.0 * pk / h_lim, 2), "rel_joule_heat_pct": round(100.0 * j_rel, 2),
        })
    aud_df = pd.DataFrame(rows)
    csv_p = dirs["plots"] / "OUT-51_safety_dbdt_fda_icnirp_audit.csv"
    aud_df.to_csv(csv_p, index=False)

    # OUT-51: Dual panel bars + (B, f) contour plane
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    xi = np.arange(len(aud_df))
    w = 0.25
    axes[0].bar(xi - w, aud_df["peak_dbdt_T_s"], w, label="Peak |dB/dt|", color="#dc2626")
    axes[0].bar(xi, aud_df["vec_rms_dbdt_T_s"], w, label="Vector-Norm RMS", color="#0284c7")
    axes[0].bar(xi + w, aud_df["scalar_rms_dbdt_T_s"], w, label="Single-Axis Scalar RMS", color="#16a34a")
    axes[0].axhline(20.0, color="orange", ls="--", lw=1.4, label="Legacy 20 T/s")
    axes[0].axhline(27.52, color="purple", ls=":", lw=1.5, label="Hyperbolic 27.52 T/s")
    axes[0].set_xticks(xi)
    axes[0].set_xticklabels([m.replace("_", "\n") for m in aud_df["mode"]], fontsize=7.5)
    axes[0].set(ylabel="dB/dt (T/s)", title="4-Mode Actuation dB/dt Comparison")
    axes[0].legend(fontsize=7.2)
    axes[0].grid(axis="y", alpha=0.25)

    Bs = np.linspace(0.5, 8.0, 50)
    Fs = np.linspace(100, 2000, 50)
    BB, FF = np.meshgrid(Bs, Fs)
    DB = 2.0 * math.pi * FF * (BB * 1e-3)
    im = axes[1].contourf(BB, FF, DB, 22, cmap="YlOrRd")
    cs = axes[1].contour(BB, FF, DB, levels=[20.0, 27.52], colors=["black", "purple"], linewidths=2)
    axes[1].clabel(cs, fmt="%.1f T/s")
    axes[1].plot(4.0, 1000.0, "r*", ms=14, label="4 mT / 1 kHz (25.1 T/s)")
    axes[1].plot(2.8, 700.0, "go", ms=9, label="Var-Throttle Proxy")
    fig.colorbar(im, ax=axes[1], label="Peak |dB/dt| (T/s)")
    axes[1].set(xlabel="B (mT)", ylabel="f (Hz)", title="(B, f) Compliance Envelope (1 kHz < RF SAR)")
    axes[1].legend(fontsize=8)
    fig.suptitle("OUT-51: FDA / AAPM / ICNIRP Biomedical dB/dt Safety Audit (Device-Level Analogy)")
    plt.tight_layout()
    png_51 = dirs["plots"] / "OUT-51_safety_dbdt_fda_icnirp_audit.png"
    plt.savefig(png_51, dpi=170)
    plt.close()

    # OUT-52: Thermal resistance sweep across cooling modes
    P_coil_cont = P_total_75C_W / 8.0
    dcs = np.linspace(0.1, 1.0, 40)
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    for lbl, rth, col in [
        ("Natural Convection (2.2 °C/W)", ps["r_th_natural_C_W"], "#dc2626"),
        ("Forced Air (0.65 °C/W)", ps["r_th_forced_air_C_W"], "#f59e0b"),
        ("Water-Cooled Collar (0.18 °C/W)", ps["r_th_water_cooled_C_W"], "#16a34a"),
    ]:
        ax.plot(dcs * 100.0, ps["ambient_lab_C"] + P_coil_cont * dcs * rth, lw=2.3, color=col, label=lbl)
    ax.axhline(ps["icnirp_local_temp_C"], color="black", ls="--", lw=1.6, label="ICNIRP Local Tissue Ref (41°C)")
    ax.set(xlabel="Active Duty Cycle (%)", ylabel="Steady-State Bobbin Temp (°C)", title=f"OUT-52: Coil Thermal Rise vs. Cooling Mode (P_coil={P_coil_cont:.1f} W @ 75°C)")
    ax.legend(fontsize=8.2)
    ax.grid(alpha=0.3)
    png_52 = dirs["plots"] / "OUT-52_safety_joule_heat_thermal.png"
    plt.tight_layout()
    plt.savefig(png_52, dpi=170)
    plt.close()

    return {"table_df": aud_df, "csv": str(csv_p), "png_51": str(png_51), "png_52": str(png_52)}
