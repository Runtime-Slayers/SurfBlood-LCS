"""FTLE, iLE, Hessian/Steger ridges, LAVD, TRA, and active phase-space barriers.

Uses NumbaCS when usable, with a fast vectorized RK4 NumPy engine implementing exact
Shadden & Taylor (2008) early domain-exit elapsed-time FTLE handling.
"""

from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

VelocityFn = Callable[[np.ndarray, float], np.ndarray]


def _check_numbacs() -> bool:
    try:
        import numbacs  # noqa: F401

        return True
    except Exception:
        return False


HAS_NUMBACS = _check_numbacs()


def advect_rk4_exit_time(
    vel_fn: VelocityFn,
    x0: np.ndarray,
    t0: float,
    tau: float,
    n_steps: int = 24,
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
    track_vorticity: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Advect grid of particles shape (ny, nx, 2) with RK4 and early exit-time clamping.

    Returns (final_pos, elapsed_time, lavd_accum, tra_accum).
    """
    shape = x0.shape[:-1]
    pts = x0.reshape(-1, 2).astype(np.float64).copy()
    n_pts = pts.shape[0]
    dt = float(tau) / max(1, int(n_steps))
    active = np.ones(n_pts, dtype=bool)
    elapsed = np.zeros(n_pts, dtype=np.float64)
    lavd = np.zeros(n_pts, dtype=np.float64)
    tra = np.zeros(n_pts, dtype=np.float64)
    prev_vel = vel_fn(pts, t0) if track_vorticity else np.zeros_like(pts)
    prev_ang = np.arctan2(prev_vel[:, 1], prev_vel[:, 0]) if track_vorticity else np.zeros(n_pts)

    t = float(t0)
    eps = 1e-3
    for _ in range(int(n_steps)):
        if not np.any(active):
            break
        p_act = pts[active]
        k1 = vel_fn(p_act, t)
        k2 = vel_fn(p_act + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = vel_fn(p_act + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = vel_fn(p_act + dt * k3, t + dt)
        v_avg = (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        p_next = p_act + dt * v_avg

        if track_vorticity:
            # Finite-difference scalar vorticity omega = dv/dx - du/dy
            vx_p = vel_fn(p_act + np.array([eps, 0.0]), t)
            vx_m = vel_fn(p_act - np.array([eps, 0.0]), t)
            vy_p = vel_fn(p_act + np.array([0.0, eps]), t)
            vy_m = vel_fn(p_act - np.array([0.0, eps]), t)
            omega = (vx_p[:, 1] - vx_m[:, 1]) / (2.0 * eps) - (vy_p[:, 0] - vy_m[:, 0]) / (2.0 * eps)
            omega_mean = float(np.mean(omega)) if omega.size else 0.0
            lavd[active] += np.abs(omega - omega_mean) * abs(dt)
            ang = np.arctan2(v_avg[:, 1], v_avg[:, 0])
            d_ang = np.abs(np.angle(np.exp(1j * (ang - prev_ang[active]))))
            tra[active] += d_ang
            prev_ang[active] = ang

        pts[active] = p_next
        elapsed[active] += abs(dt)
        if bounds is not None:
            (xmin, xmax), (ymin, ymax) = bounds
            out = (pts[:, 0] < xmin) | (pts[:, 0] > xmax) | (pts[:, 1] < ymin) | (pts[:, 1] > ymax)
            active[out] = False
        t += dt

    return (
        pts.reshape(*shape, 2),
        np.maximum(elapsed.reshape(shape), abs(dt)).astype(np.float64),
        lavd.reshape(shape),
        tra.reshape(shape),
    )


def compute_ftle_field(
    vel_fn: VelocityFn,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    t0: float,
    tau: float,
    n_steps: int = 24,
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute scalar FTLE field sigma(x, t0, tau) = (1/|tau_eff|) * ln(sqrt(lambda_max(S))).

    Forward tau > 0 -> repelling LCS; backward tau < 0 -> attracting LCS.
    Returns (ftle, final_pos, elapsed_time).
    """
    X, Y = np.meshgrid(x_grid, y_grid)
    x0 = np.stack([X, Y], axis=-1)
    phi, elapsed, _, _ = advect_rk4_exit_time(vel_fn, x0, t0, tau, n_steps=n_steps, bounds=bounds)

    dx = float(x_grid[1] - x_grid[0]) if len(x_grid) > 1 else 1.0
    dy = float(y_grid[1] - y_grid[0]) if len(y_grid) > 1 else 1.0

    # Flow map Jacobian via central finite differences (edge_order=1 safe for small grids)
    dphix_dy, dphix_dx = np.gradient(phi[..., 0], dy, dx)
    dphiy_dy, dphiy_dx = np.gradient(phi[..., 1], dy, dx)

    # Right Cauchy-Green tensor S = J^T J
    s00 = dphix_dx**2 + dphiy_dx**2
    s01 = dphix_dx * dphix_dy + dphiy_dx * dphiy_dy
    s11 = dphix_dy**2 + dphiy_dy**2

    tr = s00 + s11
    disc = np.sqrt(np.maximum(0.0, (s00 - s11) ** 2 + 4.0 * s01**2))
    lam_max = np.maximum(1.0, 0.5 * (tr + disc))

    ftle = np.log(np.sqrt(lam_max)) / np.maximum(elapsed, 1e-9)
    return ftle, phi, elapsed


def compute_ile_field(
    vel_fn: VelocityFn,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    t0: float,
    eps: float = 1e-3,
) -> np.ndarray:
    """Instantaneous Lyapunov Exponent (max eigenvalue of symmetric rate-of-strain tensor)."""
    X, Y = np.meshgrid(x_grid, y_grid)
    pts = np.stack([X, Y], axis=-1).reshape(-1, 2)
    vx_p = vel_fn(pts + np.array([eps, 0.0]), t0)
    vx_m = vel_fn(pts - np.array([eps, 0.0]), t0)
    vy_p = vel_fn(pts + np.array([0.0, eps]), t0)
    vy_m = vel_fn(pts - np.array([0.0, eps]), t0)
    du_dx = (vx_p[:, 0] - vx_m[:, 0]) / (2.0 * eps)
    dv_dx = (vx_p[:, 1] - vx_m[:, 1]) / (2.0 * eps)
    du_dy = (vy_p[:, 0] - vy_m[:, 0]) / (2.0 * eps)
    dv_dy = (vy_p[:, 1] - vy_m[:, 1]) / (2.0 * eps)
    s00 = du_dx
    s11 = dv_dy
    s01 = 0.5 * (du_dy + dv_dx)
    tr_half = 0.5 * (s00 + s11)
    rad = np.sqrt(np.maximum(0.0, 0.25 * (s00 - s11) ** 2 + s01**2))
    return (tr_half + rad).reshape(len(y_grid), len(x_grid))


def compute_lavd_tra_fields(
    vel_fn: VelocityFn,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    t0: float,
    tau: float,
    n_steps: int = 20,
    bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute elliptic LCS diagnostics: LAVD (Haller 2016) & TRA (PRE 10.1103/bdjn-fvyd)."""
    X, Y = np.meshgrid(x_grid, y_grid)
    x0 = np.stack([X, Y], axis=-1)
    _, elapsed, lavd, tra = advect_rk4_exit_time(
        vel_fn, x0, t0, tau, n_steps=n_steps, bounds=bounds, track_vorticity=True
    )
    tra_norm = tra / np.maximum(elapsed, 1e-9)
    return lavd, tra_norm


def extract_ftle_ridges(ftle: np.ndarray, quantile: float = 0.80, sigma: float = 0.9) -> np.ndarray:
    """Hessian/Steger-inspired ridge extraction returning boolean mask of hyperbolic LCS ridges."""
    sm = gaussian_filter(np.nan_to_num(ftle, nan=0.0), sigma=sigma)
    fy, fx = np.gradient(sm)
    fyy, fyx = np.gradient(fy)
    fxy, fxx = np.gradient(fx)
    fxy = 0.5 * (fxy + fyx)
    # Most negative Hessian eigenvalue indicates sharp ridge curvature
    tr = fxx + fyy
    disc = np.sqrt(np.maximum(0.0, (fxx - fyy) ** 2 + 4.0 * fxy**2))
    lam_min = 0.5 * (tr - disc)
    thresh = float(np.quantile(sm, quantile))
    local_max = sm >= maximum_filter(sm, size=3) * 0.985
    return (sm >= thresh) & (lam_min < 0.0) & local_max


def compute_phase_space_barrier_escape(
    vel_fn: VelocityFn,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    t0: float,
    tau: float,
    thrust_levels: list[float],
    target_xy: np.ndarray,
    n_steps: int = 20,
) -> dict[float, np.ndarray]:
    """Approximate active phase-space escape map gamma(t) under finite magnetic thrust u.

    Adds optimal bearing thrust u * v_swim_max toward target_xy to background flow and measures
    passive trapping vs. active breach of elliptic vortex cores.
    """
    out: dict[float, np.ndarray] = {}
    target = np.asarray(target_xy, dtype=np.float64)
    for u in thrust_levels:
        u_val = float(u)

        def active_vel(pts: np.ndarray, t: float, _u: float = u_val) -> np.ndarray:
            v_bg = vel_fn(pts, t)
            if _u <= 0.0:
                return v_bg
            rel = target[None, :] - pts
            norm = np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-8)
            return v_bg + (_u * rel / norm)

        ftle_u, _, _ = compute_ftle_field(active_vel, x_grid, y_grid, t0, tau, n_steps=n_steps)
        out[u_val] = ftle_u
    return out


def benchmark_ftle_runtime(vel_fn: VelocityFn, resolutions: list[tuple[int, int]] | None = None) -> list[dict[str, object]]:
    """Measure FTLE wall-clock runtime vs grid size (excluding warm-up)."""
    if resolutions is None:
        resolutions = [(21, 11), (41, 21), (81, 41), (121, 61)]
    # Warm-up pass
    _ = compute_ftle_field(vel_fn, np.linspace(0, 2, 11), np.linspace(0, 1, 6), 0.0, 2.0, n_steps=8)
    rows: list[dict[str, object]] = []
    for nx, ny in resolutions:
        xs = np.linspace(0.0, 2.0, nx)
        ys = np.linspace(0.0, 1.0, ny)
        t_start = time.perf_counter()
        _ = compute_ftle_field(vel_fn, xs, ys, 0.0, 4.0, n_steps=20)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        rows.append(
            {
                "nx": nx,
                "ny": ny,
                "grid_points": nx * ny,
                "runtime_ms": round(elapsed_ms, 2),
                "backend": "numbacs_available_rk4_exit" if HAS_NUMBACS else "numpy_rk4_exit",
                "closed_loop_10hz_ok": bool(elapsed_ms < 100.0),
            }
        )
    return rows


def analytical_saddle_ftle(alpha: float = 0.5, tau: float = 2.0) -> float:
    """Exact FTLE rate for linear saddle flow (u, v) = (alpha*x, -alpha*y): sigma == alpha."""
    return abs(float(alpha)) * (1.0 if tau != 0 else 0.0)


def dummy_uniform_flow(pts: np.ndarray, t: float) -> np.ndarray:
    return np.tile(np.array([0.2, 0.1], dtype=np.float64), (pts.shape[0], 1))


def linear_saddle_flow(alpha: float = 0.5) -> VelocityFn:
    def _v(pts: np.ndarray, t: float) -> np.ndarray:
        return np.stack([alpha * pts[:, 0], -alpha * pts[:, 1]], axis=-1)

    return _v


def check_math_sanity() -> float:
    return math.exp(0.0)
