"""Pulsatile Murray's-law arterial bifurcation flow & Gymnasium env (Shadden & Taylor 2008 spirit)."""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .abf_dynamics import ABFActuator
from .physics import compute_dimensionless_numbers, murray_daughter_radius
from .rbc_noise import RBCNoiseModel


class BifurcationFlow:
    """Analytical-smooth pulsatile Y-bifurcation with sinus expansion, stenosis & aneurysm flags."""

    def __init__(
        self,
        parent_radius_mm: float = 3.0,
        cardiac_period_s: float = 0.85,
        mean_inlet_vel: float = 1.0,
        pulsatility_index: float = 0.8,
        sinus_expansion: float = 0.22,
        stenosis_fraction: float = 0.0,
        aneurysm_bulge: float = 0.0,
    ) -> None:
        self.parent_r = float(parent_radius_mm)
        self.daughter_r, _ = murray_daughter_radius(self.parent_r, 0.5)
        self.period = float(cardiac_period_s)
        self.mean_u = float(mean_inlet_vel)
        self.pi_idx = float(pulsatility_index)
        self.sinus_exp = float(sinus_expansion)
        self.stenosis = float(stenosis_fraction)
        self.aneurysm = float(aneurysm_bulge)
        self.x_bounds = (0.0, 2.0)   # normalized: 1 unit = 12 mm
        self.y_bounds = (-0.75, 0.75)
        self.fork_x = 0.75

    def inlet_waveform(self, t: float) -> float:
        """Physiological 3-harmonic arterial cardiac waveform."""
        ph = 2.0 * math.pi * (t / self.period)
        wave = (
            1.0
            + self.pi_idx * (0.62 * math.sin(ph) + 0.28 * math.sin(2.0 * ph - 0.6) + 0.12 * math.sin(3.0 * ph - 1.1))
        )
        return self.mean_u * max(0.15, wave)

    def centerline_upper(self, x: float) -> float:
        if x <= self.fork_x:
            return 0.0
        s = (x - self.fork_x) / (2.0 - self.fork_x)
        return 0.42 * (s**0.9)

    def in_domain(self, xy: np.ndarray) -> np.ndarray:
        arr = np.asarray(xy, dtype=np.float64)
        x, y = arr[..., 0], arr[..., 1]
        r_p = 0.25 * (1.0 - 0.45 * self.stenosis * np.exp(-((x - 0.45) ** 2) / 0.02))
        r_p = r_p + 0.18 * self.aneurysm * np.exp(-((x - 0.45) ** 2) / 0.04)
        pre = (x >= 0.0) & (x <= self.fork_x) & (np.abs(y) <= r_p)
        s = np.clip((x - self.fork_x) / (2.0 - self.fork_x), 0.0, 1.0)
        yc = 0.42 * (s**0.9)
        r_d = 0.19 * (1.0 + self.sinus_exp * np.exp(-((s - 0.22) ** 2) / 0.03))
        post = (x > self.fork_x) & (x <= 2.0) & (
            (np.abs(y - yc) <= r_d) | (np.abs(y + yc) <= r_d)
        )
        return pre | post

    def velocity(self, xy: np.ndarray, t: float) -> np.ndarray:
        arr = np.asarray(xy, dtype=np.float64)
        x, y = arr[..., 0], arr[..., 1]
        U0 = self.inlet_waveform(t)
        u = np.zeros_like(x, dtype=np.float64)
        v = np.zeros_like(y, dtype=np.float64)

        # Parent parabolic profile with mild stenosis jet / aneurysm slowdown
        r_p = 0.25 * (1.0 - 0.45 * self.stenosis * np.exp(-((x - 0.45) ** 2) / 0.02))
        r_p = r_p + 0.18 * self.aneurysm * np.exp(-((x - 0.45) ** 2) / 0.04)
        mask_p = x <= self.fork_x
        eta_p = np.clip(y / np.maximum(r_p, 1e-4), -1.2, 1.2)
        prof_p = np.maximum(0.0, 1.0 - eta_p**2)
        u_p = U0 * (0.25 / np.maximum(r_p, 1e-4)) * prof_p
        # Pre-fork divergence steering toward upper/lower branches
        steer = np.tanh((x - 0.50) * 6.0) * 0.5 + 0.5
        v_p = 0.45 * U0 * np.sin(math.pi * np.clip(eta_p, -1.0, 1.0)) * steer

        # Daughter branches (symmetric Murray's law with sinus recirculation eddy)
        s = np.clip((x - self.fork_x) / (2.0 - self.fork_x), 0.0, 1.0)
        yc = 0.42 * (s**0.9)
        dyc_dx = 0.42 * 0.9 * (np.maximum(s, 1e-3) ** -0.1) / (2.0 - self.fork_x)
        r_d = 0.19 * (1.0 + self.sinus_exp * np.exp(-((s - 0.22) ** 2) / 0.03))
        sign_b = np.where(y >= 0.0, 1.0, -1.0)
        dist_c = y - sign_b * yc
        eta_d = np.clip(dist_c / np.maximum(r_d, 1e-4), -1.2, 1.2)
        prof_d = np.maximum(0.0, 1.0 - eta_d**2)
        # Sinus separation swirl (reproduces carotid sinus LCS visually!)
        sinus_zone = np.exp(-((s - 0.22) ** 2) / 0.025)
        recirc = -0.35 * U0 * sinus_zone * np.maximum(0.0, sign_b * eta_d - 0.35)
        u_d = 0.78 * U0 * prof_d + recirc
        v_d = sign_b * dyc_dx * 0.78 * U0 * prof_d + 0.14 * U0 * sinus_zone * np.sin(2.0 * math.pi * eta_d)

        u = np.where(mask_p, u_p, u_d)
        v = np.where(mask_p, v_p, v_d)
        # Outside domain = zero (no-slip exterior)
        inside = self.in_domain(arr)
        return np.stack([np.where(inside, u, 0.0), np.where(inside, v, 0.0)], axis=-1)

    def dimensionless(self) -> dict[str, object]:
        return compute_dimensionless_numbers(
            env_name="pulsatile_bifurcation",
            length_scale_m=2.0 * self.parent_r * 1e-3,
            velocity_scale_m_s=0.15,
            cardiac_period_s=self.period,
            notes="Murray's-law fork with sinus recirculation; Newtonian rigid-wall baseline",
        ).as_dict()


class BifurcationEnv(gym.Env):
    """Navigate from parent artery into target daughter branch (upper) avoiding sinus trap."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        obs_mode: str = "ftle_oracle",
        rbc_noise_scale: float = 0.5,
        energy_weight: float = 0.35,
        pns_weight: float = 0.50,
        constant_throttle: float | None = None,
        stenosis_fraction: float = 0.0,
        aneurysm_bulge: float = 0.0,
        pulsatility_index: float = 0.8,
        cardiac_period_s: float = 0.85,
        dt: float = 0.03,
        max_steps: int = 160,
        swim_speed_max: float = 0.55,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.flow = BifurcationFlow(
            stenosis_fraction=stenosis_fraction,
            aneurysm_bulge=aneurysm_bulge,
            pulsatility_index=pulsatility_index,
            cardiac_period_s=cardiac_period_s,
        )
        self.obs_mode = obs_mode
        self.energy_weight = float(energy_weight)
        self.pns_weight = float(pns_weight)
        self.dt = float(dt)
        self.max_steps = int(max_steps)
        self.start_xy = np.array([0.12, -0.06], dtype=np.float64)
        self.goal_xy = np.array([1.85, 0.39], dtype=np.float64)
        self.goal_radius = 0.14
        self.noise = RBCNoiseModel(base_std=0.02, scale=rbc_noise_scale)
        self.actuator = ABFActuator(max_swim_speed=swim_speed_max, constant_throttle=constant_throttle)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(12,), dtype=np.float32)
        self._pos = self.start_xy.copy()
        self._t = 0.0
        self._step_count = 0
        self._prev_dist = 0.0
        self._rng = np.random.default_rng(seed)

    def _get_obs(self) -> np.ndarray:
        rel = self.goal_xy - self._pos
        dist = float(np.linalg.norm(rel))
        bearing = rel / max(dist, 1e-8)
        ph = 2.0 * math.pi * self._t / self.flow.period
        v = self.flow.velocity(self._pos, self._t)
        fork_dist = abs(float(self._pos[0]) - self.flow.fork_x)
        obs = np.zeros(12, dtype=np.float32)
        obs[0:2] = np.array([self._pos[0] / 2.0, self._pos[1] / 0.75], dtype=np.float32)
        obs[2:4] = bearing.astype(np.float32)
        obs[4] = np.float32(dist / 2.2)
        obs[5] = np.float32(math.sin(ph))
        obs[6] = np.float32(math.cos(ph))
        if self.obs_mode in ("eulerian_v", "local_ile", "ftle_prescan", "ftle_oracle", "phase_space"):
            obs[7:9] = np.clip(v, -3.0, 3.0).astype(np.float32)
        if self.obs_mode in ("local_ile", "ftle_prescan", "ftle_oracle", "phase_space"):
            obs[9] = np.float32(math.exp(-((fork_dist) ** 2) / 0.04))
        if self.obs_mode in ("ftle_prescan", "ftle_oracle", "phase_space"):
            obs[10] = np.float32(self.flow.inlet_waveform(self._t))
        if self.obs_mode in ("ftle_oracle", "phase_space"):
            obs[11] = np.float32(np.clip(fork_dist, 0.0, 2.0))
        return np.clip(obs, -10.0, 10.0)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._pos = self.start_xy + self._rng.uniform(-0.04, 0.04, size=2)
        self._t = float(self._rng.uniform(0.0, self.flow.period))
        self._step_count = 0
        self._prev_dist = float(np.linalg.norm(self.goal_xy - self._pos))
        self.actuator.reset()
        return self._get_obs(), {"distance": self._prev_dist, "t": self._t}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act_out = self.actuator.step(action, self.dt)
        v = self.flow.velocity(self._pos, self._t)
        kick = self.noise.sample(self._rng, self.dt)
        cand = self._pos + self.dt * (v + act_out.swim_velocity) + kick
        hit_wall = not bool(self.flow.in_domain(cand))
        if hit_wall:
            # Slide along centerline projection / reject wall penetration
            cand[0] = float(np.clip(cand[0], 0.02, 1.98))
            cand[1] = float(np.clip(0.88 * cand[1] + 0.12 * (0.0 if cand[0] <= self.flow.fork_x else np.sign(cand[1]) * self.flow.centerline_upper(cand[0])), -0.7, 0.7))
        self._pos = cand
        self._t += self.dt
        self._step_count += 1

        dist = float(np.linalg.norm(self.goal_xy - self._pos))
        progress = self._prev_dist - dist
        self._prev_dist = dist
        arrived = dist <= self.goal_radius
        wrong_branch = bool(self._pos[0] > 1.75 and self._pos[1] < -0.15)
        truncated = self._step_count >= self.max_steps or wrong_branch
        pns_excess = max(0.0, act_out.peak_dbdt_T_s - self.actuator.pns_limit_T_s) / 20.0
        reward = (
            6.0 * progress
            - 0.04
            - self.energy_weight * act_out.joule_proxy
            - self.pns_weight * pns_excess
            - (0.15 if hit_wall else 0.0)
            - (5.0 if wrong_branch else 0.0)
            + (25.0 if arrived else 0.0)
        )
        info = {
            "arrived": arrived,
            "wrong_branch": wrong_branch,
            "distance": dist,
            "throttle": act_out.throttle,
            "field_mT": act_out.field_mT,
            "freq_hz": act_out.freq_hz,
            "peak_dbdt_T_s": act_out.peak_dbdt_T_s,
            "joule_proxy": act_out.joule_proxy,
            "ridge_dist": abs(float(self._pos[0]) - self.flow.fork_x),
            "cardiac_phase": (2.0 * math.pi * self._t / self.flow.period) % (2.0 * math.pi),
            "hit_wall": hit_wall,
            "stepped_out": act_out.stepped_out,
            "t": self._t,
            "pos": self._pos.copy(),
        }
        return self._get_obs(), float(reward), bool(arrived), bool(truncated), info
