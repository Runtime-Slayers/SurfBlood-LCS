"""Baseline controllers (Passive, Greedy, V-RACER proxy, Discrete-Loss MPC) & SB3 RL wrappers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class PassivePolicy:
    """Zero-thrust passive fluid drifter baseline."""

    name = "passive"

    def predict(self, obs: np.ndarray, env: Any = None, deterministic: bool = True) -> tuple[np.ndarray, None]:
        return np.zeros(2, dtype=np.float32), None


class GreedyPolicy:
    """Always swims straight at the target at full throttle (u = 1.0)."""

    name = "greedy"

    def predict(self, obs: np.ndarray, env: Any = None, deterministic: bool = True) -> tuple[np.ndarray, None]:
        # obs[2:4] holds unit bearing vector to goal in all envs
        bearing = np.asarray(obs[2:4], dtype=np.float32)
        n = float(np.linalg.norm(bearing))
        act = bearing / n if n > 1e-6 else np.array([1.0, 0.0], dtype=np.float32)
        return np.clip(act, -1.0, 1.0), None


class HighwaySurferHeuristic:
    """Physics-informed variable-throttle coast-and-pulse policy for fast verification & cFTLE."""

    name = "surf_heuristic"

    def __init__(self, energy_weight: float = 0.35) -> None:
        self.energy_weight = float(energy_weight)

    def predict(self, obs: np.ndarray, env: Any = None, deterministic: bool = True) -> tuple[np.ndarray, None]:
        bearing = np.asarray(obs[2:4], dtype=np.float64)
        n = float(np.linalg.norm(bearing))
        b = bearing / n if n > 1e-6 else np.array([1.0, 0.0])
        v = np.asarray(obs[7:9], dtype=np.float64)
        dist = float(obs[4])
        align = float(np.dot(b, v)) / (float(np.linalg.norm(v)) + 1e-3)
        ridge_cue = abs(float(obs[11])) if len(obs) > 11 else 0.5
        # Coast when current pushes toward goal; pulse sharply near saddle/ridge or cross-current
        near_saddle = math.exp(-((ridge_cue) ** 2) / 0.12)
        if align > 0.55 and dist > 0.12:
            throttle = 0.15 / (1.0 + 0.5 * self.energy_weight)
        else:
            throttle = min(0.92, (0.48 + 0.44 * near_saddle) / (1.0 + 0.25 * self.energy_weight))
        act = np.clip(b * throttle, -1.0, 1.0).astype(np.float32)
        return act, None


class DiscreteLossMPCPolicy:
    """Deterministic shooting-MPC benchmark inspired by Karnakov, Amoudruz & Koumoutsakos (arXiv:2506.15902)."""

    name = "discrete_loss_mpc"

    def __init__(self, horizon: int = 8, n_candidates: int = 16, energy_weight: float = 0.35) -> None:
        self.horizon = int(horizon)
        self.n_candidates = int(n_candidates)
        self.energy_weight = float(energy_weight)

    def predict(self, obs: np.ndarray, env: Any = None, deterministic: bool = True) -> tuple[np.ndarray, None]:
        if env is None or not hasattr(env, "flow"):
            return GreedyPolicy().predict(obs)
        pos0 = env._pos.copy()
        t0 = float(env._t)
        goal = env.goal_xy.copy()
        dt = float(env.dt)
        u_max = float(env.actuator.max_swim_speed)

        angles = np.linspace(0.0, 2.0 * math.pi, max(6, self.n_candidates // 2), endpoint=False)
        throttles = [0.25, 0.72]
        best_cost = float("inf")
        best_act = np.zeros(2, dtype=np.float32)

        for th in throttles:
            for ang in angles:
                act = np.array([math.cos(ang) * th, math.sin(ang) * th], dtype=np.float64)
                p = pos0.copy()
                t = t0
                e_cost = 0.0
                for _ in range(self.horizon):
                    v = env.flow.velocity(p, t)
                    p = p + dt * (v + act * u_max)
                    t += dt
                    e_cost += (th * th) * dt
                dist = float(np.linalg.norm(goal - p))
                cost = dist + 0.15 * self.energy_weight * e_cost
                if cost < best_cost:
                    best_cost = cost
                    best_act = act.astype(np.float32)
        return np.clip(best_act, -1.0, 1.0), None


def train_sb3_agent(
    algo: str,
    env: Any,
    total_timesteps: int = 3000,
    seed: int = 42,
    save_path: str | None = None,
) -> tuple[Any, dict[str, list[float]]]:
    """Train PPO / SAC / TD3 / V-RACER-proxy via Stable-Baselines3 and capture compact diagnostics."""
    from stable_baselines3 import PPO, SAC, TD3
    from stable_baselines3.common.callbacks import BaseCallback

    class DiagnosticsCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.ep_rewards: list[float] = []
            self.ep_steps: list[int] = []
            self.ep_energy: list[float] = []
            self._cur_rew = 0.0
            self._cur_e = 0.0

        def _on_step(self) -> bool:
            rew = float(self.locals["rewards"][0])
            info = self.locals["infos"][0]
            self._cur_rew += rew
            self._cur_e += float(info.get("joule_proxy", 0.0))
            if self.locals["dones"][0]:
                self.ep_rewards.append(self._cur_rew)
                self.ep_energy.append(self._cur_e)
                self.ep_steps.append(int(self.num_timesteps))
                self._cur_rew = 0.0
                self._cur_e = 0.0
            return True

    algo_l = algo.lower()
    cb = DiagnosticsCallback()
    if algo_l in ("ppo", "vracer_proxy"):
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=min(256, max(64, total_timesteps // 6)),
            batch_size=64,
            gamma=0.99,
            ent_coef=0.01,
            seed=seed,
            verbose=0,
            policy_kwargs={"net_arch": [64, 64]},
        )
    elif algo_l == "sac":
        model = SAC(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            buffer_size=10000,
            batch_size=64,
            learning_starts=min(200, max(64, total_timesteps // 10)),
            seed=seed,
            verbose=0,
            policy_kwargs={"net_arch": [64, 64]},
        )
    elif algo_l == "td3":
        model = TD3(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            buffer_size=10000,
            batch_size=64,
            learning_starts=min(200, max(64, total_timesteps // 10)),
            seed=seed,
            verbose=0,
            policy_kwargs={"net_arch": [64, 64]},
        )
    else:
        raise ValueError(f"Unknown RL algorithm: {algo}")

    model.learn(total_timesteps=total_timesteps, callback=cb)
    if save_path:
        model.save(save_path)
    hist = {
        "steps": cb.ep_steps,
        "rewards": cb.ep_rewards,
        "energies": cb.ep_energy,
    }
    return model, hist
