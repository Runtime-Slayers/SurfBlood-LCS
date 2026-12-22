"""Biomedical electromagnetic safety auditor (FDA 2014, AAPM 2002, ICNIRP 2009/2020) & Magpylib coils."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# Regulatory reference constants (see docs/SAFETY_NOTES.md)
FDA_STATIC_ADULT_T = 8.0
FDA_STATIC_NEONATE_T = 4.0
FDA_WB_SAR_W_KG = 4.0
FDA_HEAD_SAR_W_KG = 3.2
LEGACY_NORMAL_DBDT_T_S = 20.0
HYPERBOLIC_RB_T_S = 20.0
ICNIRP_RF_MIN_HZ = 100_000.0
ICNIRP_LOCAL_TEMP_LIMIT_C = 41.0


def hyperbolic_normal_mode_limit(tau_ms: float, r_b: float = HYPERBOLIC_RB_T_S) -> float:
    """AAPM 2002 / legacy IEC-FDA hyperbolic normal-mode curve: 0.8 * r_b * (1 + 0.36 / tau_ms)."""
    return 0.8 * r_b * (1.0 + 0.36 / max(tau_ms, 1e-6))


def compute_dbdt_audit(
    B_mT: float = 4.0,
    freq_hz: float = 1000.0,
    duty_cycle: float = 1.0,
    mode_label: str = "continuous",
    throttle_scale: float = 1.0,
) -> dict[str, Any]:
    """Compute peak |dB/dt|, vector-norm RMS |dB/dt|, single-axis scalar RMS, and utilization %.

    For circularly polarized rotating field B(t) = (B cos(2pi f t), B sin(2pi f t)):
        |dB/dt|_peak = 2 * pi * f * B
    Half-period sinusoidal proxy pulse duration: tau_ms = 500 / f_eff (0.5 ms at 1 kHz).
    """
    u = float(np.clip(throttle_scale, 0.0, 1.0))
    dc = float(np.clip(duty_cycle, 0.0, 1.0))
    B_eff_T = (B_mT * 1e-3) * u
    f_eff = freq_hz * u
    peak_dbdt = 2.0 * math.pi * f_eff * B_eff_T
    vec_rms = peak_dbdt * math.sqrt(dc)
    scalar_rms = vec_rms / math.sqrt(2.0)

    tau_ms = 500.0 / max(f_eff, 1e-3)
    hyp_limit = hyperbolic_normal_mode_limit(tau_ms) if f_eff > 0 else float("inf")
    util_legacy = (peak_dbdt / LEGACY_NORMAL_DBDT_T_S) * 100.0
    util_hyp = (peak_dbdt / hyp_limit) * 100.0 if math.isfinite(hyp_limit) else 0.0
    # Relative Joule power (I^2 R ~ B^2 * duty_cycle) normalized to full continuous 4 mT
    joule_rel = (u**2) * dc

    return {
        "mode": mode_label,
        "B_eff_mT": round(B_eff_T * 1e3, 3),
        "freq_eff_hz": round(f_eff, 1),
        "duty_cycle": round(dc, 3),
        "tau_proxy_ms": round(tau_ms, 4),
        "peak_dbdt_T_s": round(peak_dbdt, 3),
        "vec_rms_dbdt_T_s": round(vec_rms, 3),
        "scalar_rms_dbdt_T_s": round(scalar_rms, 3),
        "legacy_20_limit_T_s": LEGACY_NORMAL_DBDT_T_S,
        "hyperbolic_normal_limit_T_s": round(hyp_limit, 3) if math.isfinite(hyp_limit) else -1.0,
        "util_legacy_pct": round(util_legacy, 2),
        "util_hyperbolic_pct": round(util_hyp, 2),
        "below_rf_sar_regime": bool(f_eff < ICNIRP_RF_MIN_HZ),
        "relative_joule_power": round(joule_rel, 4),
        "static_ok_adult": bool(B_eff_T <= FDA_STATIC_ADULT_T),
        "static_ok_neonate": bool(B_eff_T <= FDA_STATIC_NEONATE_T),
    }


def simulate_helmholtz_octomag_magpylib(
    grid_n: int = 21,
    roi_half_mm: float = 50.0,
    coil_radius_mm: float = 75.0,
    turns: int = 180,
    current_A: float = 4.0,
    wire_diam_mm: float = 1.2,
    rho_cu: float = 1.72e-8,
) -> dict[str, Any]:
    """Compute real 3D magnetic field B(x) & gradient via Magpylib for 3-axis Helmholtz + OctoMag-style rig."""
    import magpylib as magpy

    # 3 orthogonal Helmholtz pairs — Magpylib v6 uses SI meters (m) and returns Tesla (T)!
    diam_m = 2.0 * coil_radius_mm * 1e-3
    sep_m = coil_radius_mm * 1e-3
    coils = []
    for pos in [(0, 0, sep_m / 2), (0, 0, -sep_m / 2)]:
        coils.append(magpy.current.Circle(current=current_A * turns, diameter=diam_m, position=pos))
    from scipy.spatial.transform import Rotation as R

    for offset in (-sep_m / 2, sep_m / 2):
        coils.append(
            magpy.current.Circle(
                current=current_A * turns * 0.5,
                diameter=diam_m,
                position=(offset, 0, 0),
                orientation=R.from_euler("y", 90, degrees=True),
            )
        )
        coils.append(
            magpy.current.Circle(
                current=current_A * turns * 0.5,
                diameter=diam_m,
                position=(0, offset, 0),
                orientation=R.from_euler("x", 90, degrees=True),
            )
        )
    coll = magpy.Collection(*coils)

    xs = np.linspace(-roi_half_mm, roi_half_mm, grid_n)
    zs = np.linspace(-roi_half_mm, roi_half_mm, grid_n)
    X, Z = np.meshgrid(xs, zs)
    obs_m = np.stack([X, np.zeros_like(X), Z], axis=-1) * 1e-3  # (N, N, 3) in meters

    # Magpylib v6 returns B in Tesla -> convert to mT
    B_vec_T = coll.getB(obs_m)  # (N, N, 3) T
    B_vec = B_vec_T * 1e3  # mT
    B_mag = np.linalg.norm(B_vec, axis=-1)  # mT
    dx_m = (xs[1] - xs[0]) * 1e-3
    dB_dz, dB_dx = np.gradient(B_mag * 1e-3, dx_m, dx_m)  # T/m
    grad_mag = np.hypot(dB_dx, dB_dz)

    # Winding resistance & Joule power I^2 R across 6 coils
    wire_len_m = len(coils) * turns * (2.0 * math.pi * coil_radius_mm * 1e-3)
    wire_area_m2 = math.pi * ((wire_diam_mm * 1e-3 / 2.0) ** 2)
    R_total = rho_cu * wire_len_m / wire_area_m2
    joule_W_cont = (current_A**2) * R_total

    # Magnetic torque & force proxies on helical ABF (m = 1e-14 N*m/T placeholder TODO_VERIFY_FROM_PDF)
    m_abf = 1.0e-14
    B_center_T = float(B_mag[grid_n // 2, grid_n // 2]) * 1e-3
    torque_Nm = m_abf * B_center_T
    force_N = m_abf * float(np.mean(grad_mag))

    return {
        "xs_mm": xs,
        "zs_mm": zs,
        "B_vec_mT": B_vec,
        "B_mag_mT": B_mag,
        "grad_B_T_m": grad_mag,
        "B_center_mT": B_center_T * 1e3,
        "B_uniformity_pct": float(100.0 * (1.0 - np.std(B_mag) / max(np.mean(B_mag), 1e-9))),
        "mean_grad_T_m": float(np.mean(grad_mag)),
        "R_total_ohm": round(R_total, 3),
        "joule_W_continuous": round(joule_W_cont, 2),
        "joule_W_30pct_duty": round(joule_W_cont * 0.30, 2),
        "temp_rise_cont_C": round(0.45 * joule_W_cont / len(coils), 2),
        "temp_rise_30pct_C": round(0.45 * joule_W_cont * 0.30 / len(coils), 2),
        "torque_proxy_Nm": torque_Nm,
        "force_proxy_N": force_N,
        "magpylib_version": magpy.__version__,
    }
