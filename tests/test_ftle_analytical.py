"""Analytical verification of FTLE, iLE, ridges, and cFTLE."""

import numpy as np

from microrl_lcs.lcs import (
    analytic_throttle_policy_vel,
    analytical_saddle_ftle,
    compute_cftle_field,
    compute_ftle_field,
    dummy_uniform_flow,
    extract_ftle_ridges,
    linear_saddle_flow,
)


def test_uniform_flow_zero_ftle():
    xs = np.linspace(0.0, 2.0, 15)
    ys = np.linspace(0.0, 1.0, 11)
    ftle, _, _ = compute_ftle_field(dummy_uniform_flow, xs, ys, t0=0.0, tau=2.0, n_steps=10)
    assert float(np.max(np.abs(ftle))) < 1e-6


def test_linear_saddle_exact_rate():
    alpha = 0.45
    tau = 2.0
    xs = np.linspace(-1.0, 1.0, 21)
    ys = np.linspace(-1.0, 1.0, 21)
    ftle, _, _ = compute_ftle_field(linear_saddle_flow(alpha), xs, ys, t0=0.0, tau=tau, n_steps=20)
    interior = ftle[3:-3, 3:-3]
    expected = analytical_saddle_ftle(alpha, tau)
    assert np.allclose(interior, expected, atol=0.03)


def test_cftle_and_ridge_extraction():
    xs = np.linspace(-1.0, 1.0, 17)
    ys = np.linspace(-1.0, 1.0, 17)
    pol = analytic_throttle_policy_vel(np.array([0.8, 0.4]), max_speed=0.2, energy_weight=0.3)
    p, a, delta = compute_cftle_field(linear_saddle_flow(0.4), pol, xs, ys, t0=0.0, tau=1.5, n_steps=12)
    assert p.shape == a.shape == delta.shape
    ridges = extract_ftle_ridges(a, quantile=0.75)
    assert ridges.dtype == bool
