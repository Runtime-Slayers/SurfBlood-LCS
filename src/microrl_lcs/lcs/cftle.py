"""Active controlled FTLE (cFTLE, Krishna et al. spirit) for closed-loop steering policies."""

from __future__ import annotations

from typing import Callable

import numpy as np

from .ftle import compute_ftle_field

VelocityFn = Callable[[np.ndarray, float], np.ndarray]
PolicyVelFn = Callable[[np.ndarray, float], np.ndarray]


def compute_cftle_field(
    bg_vel_fn: VelocityFn,
    policy_vel_fn: PolicyVelFn,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    t0: float,
    tau: float,
    n_steps: int = 20,
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute passive FTLE and active controlled FTLE (cFTLE) on the same grid.

    Returns (passive_ftle, active_cftle, cftle_delta).
    """
    passive, _, _ = compute_ftle_field(bg_vel_fn, x_grid, y_grid, t0, tau, n_steps=n_steps, bounds=bounds)

    def closed_loop(pts: np.ndarray, t: float) -> np.ndarray:
        return bg_vel_fn(pts, t) + policy_vel_fn(pts, t)

    active, _, _ = compute_ftle_field(closed_loop, x_grid, y_grid, t0, tau, n_steps=n_steps, bounds=bounds)
    return passive, active, active - passive


def analytic_throttle_policy_vel(
    goal_xy: np.ndarray,
    max_speed: float = 0.22,
    energy_weight: float = 0.35,
) -> PolicyVelFn:
    """Smooth differentiable proxy of a variable-throttle cost-aware RL controller for cFTLE sweeps."""
    goal = np.asarray(goal_xy, dtype=np.float64)

    def _pol(pts: np.ndarray, t: float) -> np.ndarray:
        rel = goal[None, :] - pts
        dist = np.linalg.norm(rel, axis=1, keepdims=True)
        direction = rel / np.maximum(dist, 1e-8)
        # Higher energy penalty shrinks active authority far from target / separatrix
        gain = 1.0 / (1.0 + 1.8 * float(energy_weight))
        # Pulse stronger near mid-domain hyperbolic saddle (x ~ 1.0)
        saddle_boost = 0.35 + 0.65 * np.exp(-((pts[:, 0:1] - 1.0) ** 2) / 0.14)
        u = np.clip(gain * saddle_boost * np.minimum(1.0, dist / 0.25), 0.0, 1.0)
        return u * max_speed * direction

    return _pol
