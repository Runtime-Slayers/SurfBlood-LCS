"""Evaluation metrics, multi-seed rollout runner, Pareto frontier, and statistical tests."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon


def rollout_policy(env: Any, policy: Any, n_episodes: int = 5, seed_base: int = 100) -> dict[str, Any]:
    """Run deterministic evaluation episodes collecting trajectories, throttle, dB/dt & failure modes."""
    records: list[dict[str, Any]] = []
    trajs: list[dict[str, np.ndarray]] = []
    all_throttles: list[float] = []
    all_ridge_dists: list[float] = []
    all_phases: list[float] = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_base + ep)
        done = False
        trunc = False
        ep_reward = 0.0
        ep_energy = 0.0
        ep_dbdt: list[float] = []
        ep_throttle: list[float] = []
        ep_pos = [env._pos.copy()]
        ep_steps = 0
        wall_hits = 0
        wrong_branch = False
        arrived = False

        while not (done or trunc):
            if hasattr(policy, "predict"):
                res = policy.predict(obs, env=env, deterministic=True) if "env" in getattr(policy.predict, "__code__", type("", (), {"co_varnames": ()})()).co_varnames else policy.predict(obs, deterministic=True)
                action = res[0] if isinstance(res, tuple) else res
            else:
                action = np.zeros(2, dtype=np.float32)
            obs, rew, done, trunc, info = env.step(action)
            ep_reward += float(rew)
            ep_energy += float(info.get("joule_proxy", 0.0))
            th = float(info.get("throttle", 0.0))
            ep_throttle.append(th)
            ep_dbdt.append(float(info.get("peak_dbdt_T_s", 0.0)))
            ep_pos.append(np.asarray(info["pos"], dtype=np.float64))
            all_throttles.append(th)
            all_ridge_dists.append(float(info.get("ridge_dist", 0.0)))
            all_phases.append(float(info.get("cardiac_phase", 0.0)))
            wall_hits += int(info.get("hit_wall", False))
            wrong_branch = wrong_branch or bool(info.get("wrong_branch", False))
            arrived = arrived or bool(info.get("arrived", False))
            ep_steps += 1

        if arrived:
            mode = "success"
        elif wrong_branch:
            mode = "wrong_branch"
        elif wall_hits > 15:
            mode = "wall_stall"
        else:
            mode = "elliptic_trap_or_timeout"

        th_arr = np.array(ep_throttle, dtype=np.float64)
        db_arr = np.array(ep_dbdt, dtype=np.float64)
        peak_dbdt = float(np.max(db_arr)) if db_arr.size else 0.0
        vec_rms_dbdt = float(np.sqrt(np.mean(db_arr**2))) if db_arr.size else 0.0
        scalar_rms_dbdt = vec_rms_dbdt / np.sqrt(2.0)

        records.append(
            {
                "episode": ep,
                "arrived": float(arrived),
                "reward": ep_reward,
                "steps": ep_steps,
                "time_s": ep_steps * float(env.dt),
                "joule_proxy": ep_energy,
                "mean_throttle": float(np.mean(th_arr)) if th_arr.size else 0.0,
                "coast_frac": float(np.mean(th_arr < 0.25)) if th_arr.size else 1.0,
                "duty_cycle": float(np.mean(th_arr >= 0.25)) if th_arr.size else 0.0,
                "peak_dbdt_T_s": peak_dbdt,
                "vec_rms_dbdt_T_s": vec_rms_dbdt,
                "scalar_rms_dbdt_T_s": scalar_rms_dbdt,
                "wall_hits": wall_hits,
                "failure_mode": mode,
            }
        )
        trajs.append(
            {
                "pos": np.array(ep_pos, dtype=np.float64),
                "throttle": th_arr,
                "dbdt": db_arr,
            }
        )

    df = pd.DataFrame(records)
    return {
        "episodes_df": df,
        "trajectories": trajs,
        "throttles": np.array(all_throttles, dtype=np.float64),
        "ridge_dists": np.array(all_ridge_dists, dtype=np.float64),
        "phases": np.array(all_phases, dtype=np.float64),
    }


def bootstrap_ci(values: np.ndarray, n_boot: int = 500, alpha: float = 0.05, seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        sample = rng.choice(arr, size=arr.size, replace=True)
        means[i] = float(np.mean(sample))
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return float(np.mean(arr)), lo, hi


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Non-parametric effect size in [-1, 1]."""
    x_a = np.asarray(x, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    if x_a.size == 0 or y_a.size == 0:
        return 0.0
    gt = 0
    lt = 0
    for xv in x_a:
        gt += int(np.sum(xv > y_a))
        lt += int(np.sum(xv < y_a))
    return float((gt - lt) / (x_a.size * y_a.size))


def paired_hypothesis_test(name_a: str, vals_a: np.ndarray, name_b: str, vals_b: np.ndarray, metric: str) -> dict[str, object]:
    """Paired Wilcoxon signed-rank test (Mann-Whitney fallback on ties/zero diffs) + Cliff's delta + 95% CI."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diff = a - b
    mean_d, lo, hi = bootstrap_ci(diff)
    if np.allclose(diff, 0.0):
        test_used = "degenerate_zero_diff"
        p_val = 1.0
    else:
        try:
            _, p_val = wilcoxon(a, b)
            test_used = "wilcoxon_signed_rank"
        except Exception:
            _, p_val = mannwhitneyu(a, b)
            test_used = "mann_whitney_u"
    return {
        "policy_a": name_a,
        "policy_b": name_b,
        "metric": metric,
        "mean_a": round(float(np.mean(a)), 4),
        "median_a": round(float(np.median(a)), 4),
        "mean_b": round(float(np.mean(b)), 4),
        "median_b": round(float(np.median(b)), 4),
        "mean_diff": round(mean_d, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "cliffs_delta": round(cliffs_delta(a, b), 4),
        "p_value": round(float(p_val), 6),
        "test": test_used,
    }


def pareto_front_mask(costs_x: np.ndarray, costs_y: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated points minimizing both costs_x and costs_y."""
    n = len(costs_x)
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j and costs_x[j] <= costs_x[i] and costs_y[j] <= costs_y[i]:
                if costs_x[j] < costs_x[i] or costs_y[j] < costs_y[i]:
                    mask[i] = False
                    break
    return mask
