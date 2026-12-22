"""Tests for flow invariants, divergence-free property, SI units & Murray's law."""

import math

import numpy as np

from microrl_lcs.envs import (
    MU_BLOOD,
    NU_BLOOD,
    RHO_BLOOD,
    BifurcationFlow,
    DoubleGyreFlow,
    build_synthetic_retinal_graph,
    compute_dimensionless_numbers,
    murray_daughter_radius,
    poiseuille_resistance,
)


def test_si_blood_constants():
    assert math.isclose(RHO_BLOOD, 1060.0)
    assert math.isclose(MU_BLOOD, 0.004)
    assert math.isclose(NU_BLOOD, 0.004 / 1060.0, rel_tol=1e-9)


def test_double_gyre_divergence_free():
    flow = DoubleGyreFlow()
    xs = np.linspace(0.05, 1.95, 15)
    ys = np.linspace(0.05, 0.95, 9)
    X, Y = np.meshgrid(xs, ys)
    pts = np.stack([X, Y], axis=-1)
    for t in (0.0, 1.5, 3.7, 7.2):
        div = flow.divergence(pts, t)
        assert float(np.max(np.abs(div))) < 1e-10


def test_murray_law_and_poiseuille():
    r0 = 3.0
    r1, r2 = murray_daughter_radius(r0, 0.5)
    assert math.isclose(r0**3, r1**3 + r2**3, rel_tol=1e-9)
    R_small = poiseuille_resistance(1e-3, 10e-6)
    R_large = poiseuille_resistance(1e-3, 20e-6)
    assert math.isclose(R_small / R_large, 16.0, rel_tol=1e-9)


def test_bifurcation_exterior_noslip():
    flow = BifurcationFlow()
    pts_outside = np.array([[0.2, 0.65], [0.5, -0.65], [1.8, 0.0]])
    v = flow.velocity(pts_outside, 0.2)
    assert np.allclose(v, 0.0)
    dim = compute_dimensionless_numbers("bif", 0.006, 0.15, 0.85)
    assert dim.Re > 100.0 and dim.Wo > 1.0


def test_retinal_graph_pressures_solved():
    G = build_synthetic_retinal_graph("DRIVE")
    assert G.number_of_nodes() >= 6
    for _, _, d in G.edges(data=True):
        assert d["resistance"] > 0
        assert d["flow_m3_s"] > 0
        assert d["wall_shear_Pa"] > 0
