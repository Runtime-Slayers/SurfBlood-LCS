"""Safety verification tests for 1 kHz / 4 mT dB/dt, RMS, and hyperbolic normal-mode threshold."""

import math

from microrl_lcs.emag_safety import compute_dbdt_audit, hyperbolic_normal_mode_limit


def test_1khz_4mt_peak_and_hyperbolic_limit():
    audit = compute_dbdt_audit(B_mT=4.0, freq_hz=1000.0, duty_cycle=1.0, mode_label="continuous")
    # Assert 25.13 +- 0.1 T/s and 27.52 +- 0.1 T/s
    assert math.isclose(audit["peak_dbdt_T_s"], 25.133, abs_tol=0.1)
    lim = hyperbolic_normal_mode_limit(0.5)
    assert math.isclose(lim, 27.52, abs_tol=0.1)
    assert math.isclose(audit["util_hyperbolic_pct"], 91.33, abs_tol=0.2)
    assert audit["below_rf_sar_regime"] is True


def test_bangbang_vs_variable_throttle():
    bb = compute_dbdt_audit(B_mT=4.0, freq_hz=1000.0, duty_cycle=0.30, throttle_scale=1.0, mode_label="bangbang_30")
    vt = compute_dbdt_audit(B_mT=4.0, freq_hz=1000.0, duty_cycle=1.0, throttle_scale=0.55, mode_label="variable_throttle")
    # Bang-bang keeps peak dB/dt high even though RMS & Joule drop
    assert math.isclose(bb["peak_dbdt_T_s"], 25.133, abs_tol=0.1)
    assert math.isclose(bb["relative_joule_power"], 0.30, abs_tol=1e-3)
    assert bb["vec_rms_dbdt_T_s"] < bb["peak_dbdt_T_s"]
    assert bb["scalar_rms_dbdt_T_s"] < bb["vec_rms_dbdt_T_s"]
    # Variable throttle cuts BOTH peak dB/dt AND Joule power
    assert vt["peak_dbdt_T_s"] < 10.0
    assert vt["relative_joule_power"] < 0.35
