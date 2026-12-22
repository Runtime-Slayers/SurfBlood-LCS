"""Time-periodic analytical Double-Gyre flow and Gymnasium navigation environment."""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .abf_dynamics import ABFActuator
from .physics import compute_dimensionless_numbers
from .rbc_noise import RBCNoiseModel


class DoubleGyreFlow:
    """Standard Shadden et al. (2005) analytically divergence-free double-gyre flow."""

    def __init__(self, A: float = 0.1, epsilon: float = 0.25, omega: float = 2.0 * math.pi / 10.0) -> None:
        self.A = float(A)
        self.epsilon = float(epsilon)
        self.omega = float(omega)
        self.period = 2.0 * math.pi / self.omega
        self.x_bounds = (0.0, 2.0)
        self.y_bounds = (0.0, 1.0)

    def _ab(self, t: float) -> tuple[float, float]:
        s = math.sin(self.omega * t)
        a = self.epsilon * s
        b = 1.0 - 2.0 * self.epsilon * s
        return a, b

    def velocity(self, xy: np.ndarray, t: float) -> np.ndarray:
        """xy shape (..., 2) -> velocity shape (..., 2)."""
        arr = np.asarray(xy, dtype=np.float64)
        x, y = arr[..., 0], arr[..., 1]
        a, b = self._ab(t)
        f = a * x * x + b * x
        df_dx = 2.0 * a * x + b
        u = -math.pi * self.A * np.sin(math.pi * f) * np.cos(math.pi * y)
        v = math.pi * self.A * np.cos(math.pi * f) * np.sin(math.pi * y) * df_dx
        return np.stack([u, v], axis=-1)

    def velocity_gradient(self, xy: np.ndarray, t: float) -> np.ndarray:
        """Exact Jacobian J_ij = dv_i / dx_j; trace(J) == 0 analytically."""
        arr = np.asarray(xy, dtype=np.float64)
        x, y = arr[..., 0], arr[..., 1]
        a, b = self._ab(t)
        f = a * x * x + b * x
        df_dx = 2.0 * a * x + b
        d2f_dx2 = 2.0 * a
        sin_pf = np.sin(math.pi * f)
        cos_pf = np.cos(math.pi * f)
        sin_py = np.sin(math.pi * y)
        cos_py = np.cos(math.pi * y)
        pi2A = (math.pi**2) * self.A

        du_dx = -pi2A * cos_pf * df_dx * cos_py
        du_dy = pi2A * sin_pf * sin_py
        dv_dx = -pi2A * sin_pf * (df_dx**2) * sin_py + math.pi * self.A * cos_pf * sin_py * d2f_dx2
        dv_dy = pi2A * cos_pf * cos_py * df_dx
        return np.stack([np.stack([du_dx, du_dy], axis=-1), np.stack([dv_dx, dv_dy], axis=-1)], axis=-2)

    def vorticity(self, xy: np.ndarray, t: float) -> np.ndarray:
        J = self.velocity_gradient(xy, t)
        return J[..., 1, 0] - J[..., 0, 1]

    def ile(self, xy: np.ndarray, t: float) -> np.ndarray:
        """Instantaneous Lyapunov Exponent (max eigenvalue of symmetric rate-of-strain S)."""
        J = self.velocity_gradient(xy, t)
        S00 = J[..., 0, 0]
        S11 = J[..., 1, 1]
        S01 = 0.5 * (J[..., 0, 1] + J[..., 1, 0])
        tr_half = 0.5 * (S00 + S11)
        rad = np.sqrt(np.maximum(0.0, 0.25 * (S00 - S11) ** 2 + S01**2))
        return tr_half + rad

    def divergence(self, xy: np.ndarray, t: float) -> np.ndarray:
        J = self.velocity_gradient(xy, t)
        return J[..., 0, 0] + J[..., 1, 1]

    def saddle_x(self, t: float) -> float:
        a, b = self._ab(t)
        if abs(a) < 1e-12:
            return 1.0
        # f(x) = 1 -> a x^2 + b x - 1 = 0
        disc = max(0.0, b * b + 4.0 * a)
        return (-b + math.sqrt(disc)) / (2.0 * a)

    def dimensionless(self) -> dict[str, object]:
        return compute_dimensionless_numbers(
            env_name="double_gyre",
            length_scale_m=1.0e-3,
            velocity_scale_m_s=1.0e-3,
            cardiac_period_s=self.period,
            notes="Canonical time-periodic vortex benchmark (div v = 0 exact)",
        ).as_dict()


class DoubleGyreEnv(gym.Env):
    """Gymnasium MDP for surfing the double-gyre with variable-throttle magnetic control."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        obs_mode: str = "ftle_oracle",
        rbc_noise_scale: float = 0.0,
        energy_weight: float = 0.35,
        pns_weight: float = 0.50,
        constant_throttle: float | None = None,
        actuator_lag_steps: int = 0,
        f_stepout_hz: float = 1200.0,
        quantization_levels: int = 0,
        dt: float = 0.1,
        max_steps: int = 200,
        swim_speed_max: float = 0.22,
        goal_radius: float = 0.09,
        start_xy: tuple[float, float] = (0.25, 0.25),
        goal_xy: tuple[float, float] = (1.75, 0.75),
        random_start: bool = False,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.flow = DoubleGyreFlow()
        self.obs_mode = obs_mode
        self.energy_weight = float(energy_weight)
        self.pns_weight = float(pns_weight)
        self.dt = float(dt)
        self.max_steps = int(max_steps)
        self.goal_radius = float(goal_radius)
        self.start_xy = np.array(start_xy, dtype=np.float64)
        self.goal_xy = np.array(goal_xy, dtype=np.float64)
        self.random_start = bool(random_start)

        self.noise = RBCNoiseModel(base_std=0.015, scale=rbc_noise_scale)
        self.actuator = ABFActuator(
            max_swim_speed=swim_speed_max,
            constant_throttle=constant_throttle,
            actuator_lag_steps=actuator_lag_steps,
            f_stepout_hz=f_stepout_hz,
            quantization_levels=quantization_levels,
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        # Compact fixed-width observation vector (12 dims across modes; unused slots zeroed for clean ablation)
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(12,), dtype=np.float32)

        self._pos = self.start_xy.copy()
        self._t = 0.0
        self._step_count = 0
        self._prev_dist = 0.0
        self._rng = np.random.default_rng(seed)

    def _local_ftle_proxy(self, pos: np.ndarray, t: float) -> tuple[float, float, float]:
        """Fast finite-difference local forward/backward stretching proxy & ridge distance."""
        # Exact saddle separatrix distance surrogate + local finite-time strain
        sx = self.flow.saddle_x(t)
        ridge_dist = abs(float(pos[0]) - sx)
        ile_val = float(self.flow.ile(pos, t))
        # Backward attraction peaks near y=0.5/1.0 outflow lobes and moving separatrix
        bwd_proxy = ile_val * (1.0 + 0.35 * math.exp(-((pos[0] - sx) ** 2) / 0.04))
        fwd_proxy = ile_val * (1.0 + 0.35 * math.exp(-((pos[1] - 0.5) ** 2) / 0.06))
        return fwd_proxy, bwd_proxy, ridge_dist

    def _get_obs(self) -> np.ndarray:
        pos = self._pos
        rel = self.goal_xy - pos
        dist = float(np.linalg.norm(rel))
        bearing = rel / max(dist, 1e-8)
        phase = self.flow.omega * self._t
        v = self.flow.velocity(pos, self._t)
        ile_val = float(self.flow.ile(pos, self._t))
        fwd_p, bwd_p, r_dist = self._local_ftle_proxy(pos, self._t)

        obs = np.zeros(12, dtype=np.float32)
        obs[0:2] = np.array([pos[0] / 2.0, pos[1]], dtype=np.float32)
        obs[2:4] = bearing.astype(np.float32)
        obs[4] = np.float32(dist / 2.25)
        obs[5] = np.float32(math.sin(phase))
        obs[6] = np.float32(math.cos(phase))

        if self.obs_mode in ("eulerian_v", "local_ile", "ftle_prescan", "ftle_oracle", "phase_space"):
            obs[7:9] = (v * 3.0).astype(np.float32)
        if self.obs_mode in ("local_ile", "ftle_prescan", "ftle_oracle", "phase_space"):
            obs[9] = np.float32(np.clip(ile_val, -5.0, 5.0))
        if self.obs_mode in ("ftle_prescan", "ftle_oracle", "phase_space"):
            # Pre-scan uses phase-averaged/noisy separatrix cue
            noise_j = 0.08 * float(self._rng.normal()) if self.obs_mode == "ftle_prescan" else 0.0
            obs[10] = np.float32(np.clip(bwd_p + noise_j, -5.0, 5.0))
        if self.obs_mode in ("ftle_oracle", "phase_space"):
            obs[11] = np.float32(np.clip(r_dist, 0.0, 2.0))
        return np.clip(obs, -10.0, 10.0)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if self.random_start:
            self._pos = np.array(
                [self._rng.uniform(0.12, 0.65), self._rng.uniform(0.12, 0.88)], dtype=np.float64
            )
            self._t = float(self._rng.uniform(0.0, self.flow.period))
        else:
            self._pos = self.start_xy.copy()
            self._t = 0.0
        self._step_count = 0
        self._prev_dist = float(np.linalg.norm(self.goal_xy - self._pos))
        self.actuator.reset()
        return self._get_obs(), {"distance": self._prev_dist, "t": self._t}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act_out = self.actuator.step(action, self.dt)
        # RK2 midpoint advection + ABF velocity + RBC stochastic kick
        v1 = self.flow.velocity(self._pos, self._t)
        mid = self._pos + 0.5 * self.dt * (v1 + act_out.swim_velocity)
        v_mid = self.flow.velocity(mid, self._t + 0.5 * self.dt)
        kick = self.noise.sample(self._rng, self.dt)

        next_pos = self._pos + self.dt * (v_mid + act_out.swim_velocity) + kick
        hit_wall = bool(next_pos[0] <= 0.0 or next_pos[0] >= 2.0 or next_pos[1] <= 0.0 or next_pos[1] >= 1.0)
        next_pos[0] = float(np.clip(next_pos[0], 0.005, 1.995))
        next_pos[1] = float(np.clip(next_pos[1], 0.005, 0.995))

        self._pos = next_pos
        self._t += self.dt
        self._step_count += 1

        dist = float(np.linalg.norm(self.goal_xy - self._pos))
        progress = self._prev_dist - dist
        self._prev_dist = dist

        arrived = dist <= self.goal_radius
        truncated = self._step_count >= self.max_steps

        pns_excess = max(0.0, act_out.peak_dbdt_T_s - self.actuator.pns_limit_T_s) / 20.0
        reward = (
            6.0 * progress
            - 0.04
            - self.energy_weight * act_out.joule_proxy
            - self.pns_weight * pns_excess
            - (0.15 if hit_wall else 0.0)
            + (25.0 if arrived else 0.0)
        )
        _, _, r_dist = self._local_ftle_proxy(self._pos, self._t)
        info = {
            "arrived": arrived,
            "distance": dist,
            "throttle": act_out.throttle,
            "field_mT": act_out.field_mT,
            "freq_hz": act_out.freq_hz,
            "peak_dbdt_T_s": act_out.peak_dbdt_T_s,
            "joule_proxy": act_out.joule_proxy,
            "ridge_dist": r_dist,
            "cardiac_phase": (self.flow.omega * self._t) % (2.0 * math.pi),
            "hit_wall": hit_wall,
            "stepped_out": act_out.stepped_out,
            "t": self._t,
            "pos": self._pos.copy(),
        }
        return self._get_obs(), float(reward), bool(arrived), bool(truncated), info
