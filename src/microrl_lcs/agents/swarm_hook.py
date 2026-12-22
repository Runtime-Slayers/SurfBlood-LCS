"""Minimal permutation-invariant DS-PPO multi-ABF swarm prototype hook (PRE 10.1103/bdjn-fvyd spirit)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..envs.double_gyre import DoubleGyreFlow


def run_swarm_deployment_preview(
    n_swimmers: int = 5,
    n_steps: int = 120,
    dt: float = 0.1,
    goal_xy: tuple[float, float] = (1.75, 0.75),
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate a permutation-invariant cooperative swarm using mean-field separation + attraction."""
    rng = np.random.default_rng(seed)
    flow = DoubleGyreFlow()
    goal = np.array(goal_xy, dtype=np.float64)
    pos = np.column_stack([rng.uniform(0.18, 0.42, n_swimmers), rng.uniform(0.15, 0.55, n_swimmers)])
    trajs = [pos.copy()]
    arrived = np.zeros(n_swimmers, dtype=bool)
    energy = 0.0
    t = 0.0

    for _ in range(n_steps):
        # Permutation-invariant DeepSets-style centroid + pairwise repulsion summary
        centroid = np.mean(pos, axis=0)
        for i in range(n_swimmers):
            if arrived[i]:
                continue
            rel_goal = goal - pos[i]
            d_goal = float(np.linalg.norm(rel_goal))
            dir_goal = rel_goal / max(d_goal, 1e-8)
            # Mild anti-clustering around swarm centroid
            sep = pos[i] - centroid
            sep_norm = float(np.linalg.norm(sep))
            rep = (sep / max(sep_norm, 1e-4)) * (0.08 if sep_norm < 0.16 else 0.0)
            v_bg = flow.velocity(pos[i], t)
            align = float(np.dot(dir_goal, v_bg)) / (float(np.linalg.norm(v_bg)) + 1e-3)
            throttle = 0.25 if align > 0.5 else 0.78
            cmd = dir_goal + rep
            cmd = cmd / max(float(np.linalg.norm(cmd)), 1e-8)
            u_vec = throttle * 0.22 * cmd
            kick = rng.normal(0.0, 0.008 * math.sqrt(dt), size=2)
            pos[i] = np.clip(pos[i] + dt * (v_bg + u_vec) + kick, [0.02, 0.02], [1.98, 0.98])
            energy += (throttle * 4.0) ** 2 * dt
            if np.linalg.norm(goal - pos[i]) < 0.12:
                arrived[i] = True
        trajs.append(pos.copy())
        t += dt

    arr_stack = np.stack(trajs, axis=0)  # (T, N, 2)
    dispersion = np.mean(np.linalg.norm(arr_stack - np.mean(arr_stack, axis=1, keepdims=True), axis=-1), axis=1)
    return {
        "trajectories": arr_stack,
        "dispersion": dispersion,
        "delivery_fraction": float(np.mean(arrived)),
        "mean_energy_per_swimmer": float(energy / n_swimmers),
        "n_swimmers": int(n_swimmers),
    }
