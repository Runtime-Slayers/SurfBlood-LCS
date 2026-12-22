"""Strict safety & electromagnetic verification tests (Helmholtz <0.5%, dB/dt 4 modes, RMS, Joule)."""

import math

from microrl_lcs.cad.utils import ensure_cad_dirs
from microrl_lcs.emag_safety.magpylib_sim import verify_helmholtz_analytical
from microrl_lcs.emag_safety.safety_audit import hyperbolic_lim_T_s, run_safety_and_thermal_audit


def test_helmholtz_matches_analytical_within_0p5pct():
    res = verify_helmholtz_analytical(radius_mm=80.0, turns=160, current_A=1.0)
    assert res["passed_0p5pct"] is True
    assert res["rel_error_pct"] < 0.5


def test_dbdt_exact_four_mode_audit():
    dirs = ensure_cad_dirs()
    out = run_safety_and_thermal_audit(dirs, P_total_75C_W=40.0)
    df = out["table_df"].set_index("mode")

    # Continuous 4 mT / 1 kHz
    c = df.loc["Continuous_100pct"]
    assert math.isclose(c["peak_dbdt_T_s"], 25.133, abs_tol=0.1)
    assert math.isclose(c["vec_rms_dbdt_T_s"], 25.133, abs_tol=0.1)
    assert math.isclose(c["scalar_rms_dbdt_T_s"], 17.772, abs_tol=0.1)
    assert math.isclose(hyperbolic_lim_T_s(0.5), 27.52, abs_tol=0.1)
    assert math.isclose(c["rel_joule_heat_pct"], 100.0, abs_tol=0.5)

    # Bang-Bang 30% duty keeps peak UNCHANGED while vector RMS & Joule drop!
    bb = df.loc["BangBang_30pct_Coast"]
    assert math.isclose(bb["peak_dbdt_T_s"], 25.133, abs_tol=0.1)
    assert math.isclose(bb["vec_rms_dbdt_T_s"], 13.766, abs_tol=0.1)
    assert math.isclose(bb["rel_joule_heat_pct"], 30.0, abs_tol=0.5)

    # Variable throttle reduces BOTH peak dB/dt AND Joule heat!
    vt = df.loc["VariableThrottle_RL_Proxy"]
    assert vt["peak_dbdt_T_s"] < 15.0
    assert vt["rel_joule_heat_pct"] < 30.0
