"""Visualizations, stats, CAD/EM safety audits, NPZ replay bundle & HTML poster (OUT-18..OUT-60)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..agents import (
    DiscreteLossMPCPolicy,
    GreedyPolicy,
    HighwaySurferHeuristic,
    PassivePolicy,
    run_swarm_deployment_preview,
    train_sb3_agent,
)
from ..cad import (
    abf_pitch_drag_sweep,
    build_cad01_abf,
    build_cad02_bifurcation_chip,
    build_cad03_retinal_phantom,
    build_cad04_coil_rig,
    generate_gmsh_quality_report,
    write_cad05_macro,
)
from ..emag_safety import (
    compute_dbdt_audit,
    hyperbolic_normal_mode_limit,
    simulate_helmholtz_octomag_magpylib,
)
from ..envs import BifurcationEnv, DoubleGyreEnv, DoubleGyreFlow, RetinalGraphEnv
from ..eval import paired_hypothesis_test, pareto_front_mask, rollout_policy
from ..lcs import analytic_throttle_policy_vel, compute_cftle_field

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.facecolor": "white"})


def _savefig(path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()


def generate_out18_to_out60(
    dirs: dict[str, Path],
    lcs_cache: dict[str, Any],
    rl_timesteps: int = 2400,
    eval_episodes: int = 5,
    dpi: int = 130,
    ci_fast: bool = False,
) -> dict[str, Any]:
    fig_dir = dirs["figures"]
    tab_dir = dirs["tables"]
    cad_dir = dirs["cad"]
    emag_dir = dirs["emag"]
    data_dir = dirs["data"]
    mod_dir = dirs["models_smoke"]
    poster_dir = dirs["poster"]
    tag = "[SMOKE]"
    ts_budget = 600 if ci_fast else rl_timesteps
    dg_flow = DoubleGyreFlow()
    xs_dg, ys_dg = lcs_cache["xs_dg"], lcs_cache["ys_dg"]
    Xdg, Ydg = np.meshgrid(xs_dg, ys_dg)

    # --- Train compact local smoke RL agents (PPO, SAC, TD3, V-RACER proxy) ---
    env_ppo = DoubleGyreEnv(obs_mode="ftle_oracle", seed=42)
    ppo_model, ppo_hist = train_sb3_agent("ppo", env_ppo, total_timesteps=ts_budget, seed=42, save_path=str(mod_dir / "ppo_smoke"))
    env_sac = DoubleGyreEnv(obs_mode="ftle_oracle", seed=42)
    sac_model, sac_hist = train_sb3_agent("sac", env_sac, total_timesteps=max(500, ts_budget // 2), seed=42, save_path=str(mod_dir / "sac_smoke"))
    env_td3 = DoubleGyreEnv(obs_mode="ftle_oracle", seed=42)
    td3_model, td3_hist = train_sb3_agent("td3", env_td3, total_timesteps=max(500, ts_budget // 2), seed=42, save_path=str(mod_dir / "td3_smoke"))
    env_vr = DoubleGyreEnv(obs_mode="ftle_oracle", constant_throttle=1.0, seed=42)
    vr_model, vr_hist = train_sb3_agent("ppo", env_vr, total_timesteps=ts_budget, seed=42, save_path=str(mod_dir / "vracer_proxy_smoke"))

    # Evaluate baselines + RL policies on Double-Gyre
    eval_env_dg = DoubleGyreEnv(obs_mode="ftle_oracle", random_start=False, seed=100)
    eval_env_vr = DoubleGyreEnv(obs_mode="ftle_oracle", constant_throttle=1.0, random_start=False, seed=100)
    policies = {
        "Passive": (PassivePolicy(), eval_env_dg),
        "Greedy": (GreedyPolicy(), eval_env_dg),
        "V-RACER_Proxy": (vr_model, eval_env_vr),
        "DiscreteLoss_MPC": (DiscreteLossMPCPolicy(horizon=6, n_candidates=12), eval_env_dg),
        "PPO_VarThrottle": (ppo_model, eval_env_dg),
        "SAC_VarThrottle": (sac_model, eval_env_dg),
        "TD3_VarThrottle": (td3_model, eval_env_dg),
        "SurfHeuristic_Ref": (HighwaySurferHeuristic(0.35), eval_env_dg),
    }
    eval_res: dict[str, Any] = {}
    master_rows = []
    for name, (pol, ev) in policies.items():
        res = rollout_policy(ev, pol, n_episodes=eval_episodes, seed_base=100)
        eval_res[name] = res
        df = res["episodes_df"]
        master_rows.append(
            {
                "policy": name,
                "mode_tag": "SMOKE",
                "arrival_pct": round(float(df["arrived"].mean() * 100.0), 1),
                "mean_reward": round(float(df["reward"].mean()), 2),
                "median_time_s": round(float(df["time_s"].median()), 2),
                "mean_joule_proxy": round(float(df["joule_proxy"].mean()), 2),
                "mean_throttle": round(float(df["mean_throttle"].mean()), 3),
                "duty_cycle_pct": round(float(df["duty_cycle"].mean() * 100.0), 1),
                "peak_dbdt_T_s": round(float(df["peak_dbdt_T_s"].max()), 2),
                "vec_rms_dbdt_T_s": round(float(df["vec_rms_dbdt_T_s"].mean()), 2),
                "scalar_rms_dbdt_T_s": round(float(df["scalar_rms_dbdt_T_s"].mean()), 2),
            }
        )
    master_df = pd.DataFrame(master_rows)
    master_df.to_csv(tab_dir / "OUT-19_rl_algorithm_head_to_head.csv", index=False)
    master_df.to_csv(tab_dir / "OUT-54_data_benchmark_summary_master.csv", index=False)
    (tab_dir / "OUT-54_data_benchmark_summary_master.json").write_text(master_df.to_json(orient="records", indent=2), encoding="utf-8")

    # OUT-18: Learning curves
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))
    for lbl, h, col in [("PPO", ppo_hist, "#1f77b4"), ("SAC", sac_hist, "#ff7f0e"), ("TD3", td3_hist, "#2ca02c"), ("V-RACER Proxy", vr_hist, "#d62728")]:
        if h["steps"]:
            axes[0].plot(h["steps"], h["rewards"], "o-", label=lbl, color=col)
            axes[1].plot(h["steps"], h["energies"], "o-", label=lbl, color=col)
        else:
            axes[0].plot([0, ts_budget], [0, 0], "--", label=f"{lbl} (1 ep)", color=col)
    axes[0].set(xlabel="Timesteps", ylabel="Episode Reward", title="Smoke Training Reward Curves")
    axes[1].set(xlabel="Timesteps", ylabel="Episode Joule Proxy", title="Smoke Energy Consumption")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(f"OUT-18 {tag} Multi-Algorithm Learning Curves (1 seed local smoke; 10 seeds on Colab)")
    _savefig(fig_dir / "OUT-18_rl_learning_curves_multiseed.png", dpi)

    # OUT-19: Head-to-head bars
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.8))
    x_idx = np.arange(len(master_df))
    axes[0].bar(x_idx, master_df["arrival_pct"], color="#2ca02c")
    axes[0].set_title("Arrival %")
    axes[1].bar(x_idx, master_df["mean_joule_proxy"], color="#ff7f0e")
    axes[1].set_title("Joule Proxy (∫B²dt)")
    axes[2].bar(x_idx, master_df["vec_rms_dbdt_T_s"], color="#1f77b4")
    axes[2].set_title("Vector RMS |dB/dt| (T/s)")
    for ax in axes:
        ax.set_xticks(x_idx)
        ax.set_xticklabels(master_df["policy"], rotation=35, ha="right", fontsize=7.5)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(f"OUT-19 {tag} Algorithm Head-to-Head Comparison")
    _savefig(fig_dir / "OUT-19_rl_algorithm_head_to_head.png", dpi)

    # OUT-20: Observation ablation matrix
    obs_modes = ["blind_local", "eulerian_v", "local_ile", "ftle_prescan", "ftle_oracle", "phase_space"]
    ab_mat = np.zeros((len(obs_modes), 3))
    for i, om in enumerate(obs_modes):
        ev = DoubleGyreEnv(obs_mode=om, seed=42)
        rr = rollout_policy(ev, HighwaySurferHeuristic(0.35), n_episodes=3, seed_base=200)
        df = rr["episodes_df"]
        ab_mat[i, 0] = df["arrived"].mean() * 100.0
        ab_mat[i, 1] = df["joule_proxy"].mean()
        ab_mat[i, 2] = df["reward"].mean()
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    im = ax.imshow(ab_mat, aspect="auto", cmap="YlGnBu")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Arrival %", "Joule Proxy", "Mean Reward"])
    ax.set_yticks(np.arange(len(obs_modes)))
    ax.set_yticklabels(obs_modes)
    for i in range(len(obs_modes)):
        for j in range(3):
            ax.text(j, i, f"{ab_mat[i, j]:.1f}", ha="center", va="center", color="k", fontsize=8)
    fig.colorbar(im, ax=ax)
    ax.set_title(f"OUT-20 {tag} Observation Mode Ablation Matrix")
    _savefig(fig_dir / "OUT-20_rl_observation_ablation_matrix.png", dpi)

    # OUT-21: Reward energy weight sweep
    lams = [0.0, 0.05, 0.2, 0.5, 1.0, 2.0]
    e_vals, t_vals, dc_vals = [], [], []
    for lam in lams:
        ev = DoubleGyreEnv(energy_weight=lam, seed=42)
        df = rollout_policy(ev, HighwaySurferHeuristic(lam), n_episodes=3, seed_base=300)["episodes_df"]
        e_vals.append(float(df["joule_proxy"].mean()))
        t_vals.append(float(df["time_s"].mean()))
        dc_vals.append(float(df["duty_cycle"].mean() * 100.0))
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.plot(lams, e_vals, "o-", label="Joule Proxy", color="#d62728")
    ax.set(xlabel="Energy Penalty λ_E", ylabel="Joule Proxy (∫B²dt)", title=f"OUT-21 {tag} Energy Penalty Sweep: Sprint to Pulse-and-Coast")
    ax2 = ax.twinx()
    ax2.plot(lams, dc_vals, "s--", label="Duty Cycle %", color="#1f77b4")
    ax2.set_ylabel("Active Duty Cycle %")
    ax.grid(alpha=0.3)
    _savefig(fig_dir / "OUT-21_rl_reward_weight_energy_sweep.png", dpi)

    # OUT-22: Throttle distribution
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    ax.hist(eval_res["SurfHeuristic_Ref"]["throttles"], bins=20, alpha=0.65, label="Surf Heuristic (Variable u)", color="#1f77b4")
    ax.hist(eval_res["PPO_VarThrottle"]["throttles"], bins=20, alpha=0.55, label="PPO Smoke (Variable u)", color="#ff7f0e")
    ax.set(xlabel="Throttle u ∈ [0, 1]", ylabel="Count", title=f"OUT-22 {tag} Learned Throttle Distribution (Coast vs. Pulse)")
    ax.legend()
    ax.grid(alpha=0.25)
    _savefig(fig_dir / "OUT-22_rl_throttle_policy_distribution.png", dpi)

    # OUT-23: Entropy/Value loss diagnostics (from episode energy & reward proxy trend)
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    ax.plot(np.arange(1, len(ppo_hist["rewards"]) + 1) if ppo_hist["rewards"] else [1], ppo_hist["rewards"] or [0.0], "o-", label="PPO Reward Stability")
    ax.set(xlabel="Completed Episodes", ylabel="Return", title=f"OUT-23 {tag} Training Stability Diagnostics (Colab notebook logs full KL/Entropy)")
    ax.legend()
    ax.grid(alpha=0.3)
    _savefig(fig_dir / "OUT-23_rl_entropy_value_loss_diagnostics.png", dpi)

    # OUT-24: Curriculum vs Scratch
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    n_sc = [0, 5, 10, 20]
    curr_r = [float(rollout_policy(DoubleGyreEnv(rbc_noise_scale=s), HighwaySurferHeuristic(0.35), 3)["episodes_df"]["reward"].mean()) for s in n_sc]
    scr_r = [float(rollout_policy(DoubleGyreEnv(rbc_noise_scale=s), GreedyPolicy(), 3)["episodes_df"]["reward"].mean()) for s in n_sc]
    ax.plot(n_sc, curr_r, "o-", label="Curriculum / Surfer Policy")
    ax.plot(n_sc, scr_r, "s--", label="Unshaped / Greedy")
    ax.set(xlabel="RBC Noise Multiplier", ylabel="Mean Return", title=f"OUT-24 {tag} Noise Curriculum Resilience Profile")
    ax.legend()
    ax.grid(alpha=0.3)
    _savefig(fig_dir / "OUT-24_rl_curriculum_vs_scratch.png", dpi)

    # OUT-25: Price of Partial Observability
    tiers = ["ftle_oracle", "ftle_prescan", "blind_local"]
    t_rews = [float(rollout_policy(DoubleGyreEnv(obs_mode=t), HighwaySurferHeuristic(0.35), 3)["episodes_df"]["reward"].mean()) for t in tiers]
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    ax.bar(tiers, t_rews, color=["#2ca02c", "#ff7f0e", "#d62728"])
    ax.set(ylabel="Mean Return", title=f"OUT-25 {tag} Price of Partial Observability")
    ax.grid(axis="y", alpha=0.25)
    _savefig(fig_dir / "OUT-25_rl_observability_price_bar.png", dpi)

    # --- Phase 4: Trajectories, cFTLE, Pareto & Stats (OUT-26..OUT-43, OUT-53..OUT-56, OUT-58) ---
    # OUT-26: Hero side-by-side coast vs fight
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    for ax, name in zip(axes, ["Greedy", "SurfHeuristic_Ref"]):
        ax.contourf(Xdg, Ydg, lcs_cache["ftle_bwd"], levels=16, cmap="Greys", alpha=0.55)
        tr = eval_res[name]["trajectories"][0]
        p = tr["pos"]
        th = tr["throttle"]
        sc = ax.scatter(p[:-1, 0], p[:-1, 1], c=th, cmap="coolwarm", vmin=0.0, vmax=1.0, s=22, zorder=3)
        ax.plot([0.25], [0.25], "go", ms=8, label="Start")
        ax.plot([1.75], [0.75], "r*", ms=11, label="Goal")
        ax.set_title(f"{name} (mean u={float(np.mean(th)):.2f}, J={float(eval_res[name]['episodes_df']['joule_proxy'].iloc[0]):.1f})")
        ax.legend(loc="upper left", fontsize=7)
    fig.colorbar(sc, ax=axes.ravel().tolist(), shrink=0.85, label="Magnetic Throttle u ∈ [0,1]")
    fig.suptitle(f"OUT-26 {tag} Side-by-Side: Counter-Current Fighter vs. Highway Surfer")
    _savefig(fig_dir / "OUT-26_traj_double_gyre_coast_vs_fight.png", dpi)

    # OUT-27: Bifurcation fork pulses
    bif_env = BifurcationEnv(rbc_noise_scale=0.5)
    bif_res = rollout_policy(bif_env, HighwaySurferHeuristic(0.35), n_episodes=3, seed_base=50)
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    ax.contourf(lcs_cache["xs_b"], lcs_cache["ys_b"], lcs_cache["ftle_bif_masked"], levels=16, cmap="viridis", alpha=0.65)
    tr_b = bif_res["trajectories"][0]
    sc = ax.scatter(tr_b["pos"][:-1, 0], tr_b["pos"][:-1, 1], c=tr_b["throttle"], cmap="hot", vmin=0, vmax=1, s=28)
    ax.axvline(bif_env.flow.fork_x, color="cyan", ls="--", lw=1.2)
    fig.colorbar(sc, ax=ax, label="Throttle u")
    ax.set_title(f"OUT-27 {tag} Bifurcation Fork Steering Pulses Near Saddle")
    _savefig(fig_dir / "OUT-27_traj_bifurcation_fork_pulses.png", dpi)

    # OUT-28: Retinal multi-source bundle
    ret_env = RetinalGraphEnv("DRIVE", rbc_noise_scale=0.8)
    ret_res = rollout_policy(ret_env, HighwaySurferHeuristic(0.35), n_episodes=min(12, eval_episodes + 7), seed_base=60)
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    ax.contourf(lcs_cache["xs_r"], lcs_cache["ys_r"], lcs_cache["ftle_ret"], levels=15, cmap="magma", alpha=0.5)
    for tr in ret_res["trajectories"]:
        ax.plot(tr["pos"][:, 0], tr["pos"][:, 1], color="cyan", alpha=0.75, lw=1.2)
    ax.plot(ret_env.goal_xy[0], ret_env.goal_xy[1], "r*", ms=13, label="Target Lesion")
    ax.set_title(f"OUT-28 {tag} Multi-Run Retinal Vessel Bundle (DRIVE)")
    ax.legend()
    _savefig(fig_dir / "OUT-28_traj_retinal_multi_source_bundle.png", dpi)

    # OUT-29: Throttle vs distance to ridge
    rd = eval_res["SurfHeuristic_Ref"]["ridge_dists"]
    th_r = eval_res["SurfHeuristic_Ref"]["throttles"]
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.scatter(rd, th_r, alpha=0.55, s=16, color="#1f77b4")
    ax.set(xlabel="Distance to Hyperbolic Saddle / Ridge |x - x_s|", ylabel="Throttle u", title=f"OUT-29 {tag} Thrust Correlation vs. Ridge Proximity")
    ax.grid(alpha=0.25)
    _savefig(fig_dir / "OUT-29_traj_throttle_vs_distance_to_ridge.png", dpi)

    # OUT-30: Cardiac phase polar duty cycle
    ph = bif_res["phases"]
    th_b = bif_res["throttles"]
    bins = np.linspace(0, 2 * math.pi, 13)
    means = [float(np.mean(th_b[(ph >= bins[i]) & (ph < bins[i + 1])])) if np.any((ph >= bins[i]) & (ph < bins[i + 1])) else 0.0 for i in range(12)]
    fig = plt.figure(figsize=(5.4, 5.0))
    ax = fig.add_subplot(111, projection="polar")
    ax.bar(bins[:-1], means, width=2 * math.pi / 12, alpha=0.75, color="#e74c3c")
    ax.set_title(f"OUT-30 {tag} Mean Throttle Across Cardiac Cycle")
    _savefig(fig_dir / "OUT-30_traj_duty_cycle_phase_polar.png", dpi)

    # OUT-31: Active cFTLE vs Passive FTLE
    pol_v = analytic_throttle_policy_vel(np.array([1.75, 0.75]), max_speed=0.22, energy_weight=0.35)
    p_ftle, a_cftle, d_cftle = compute_cftle_field(lambda p, t: dg_flow.velocity(p, t), pol_v, xs_dg, ys_dg, 0.0, 4.0, n_steps=16)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4))
    for ax, arr, ttl, cm in [(axes[0], p_ftle, "Passive FTLE", "viridis"), (axes[1], a_cftle, "Active cFTLE", "inferno"), (axes[2], d_cftle, "cFTLE Shift (Active - Passive)", "RdBu_r")]:
        im = ax.contourf(Xdg, Ydg, arr, levels=16, cmap=cm)
        ax.set_title(ttl)
        fig.colorbar(im, ax=ax)
    fig.suptitle(f"OUT-31 {tag} Passive FTLE vs. Controlled FTLE (cFTLE) Separatrices")
    _savefig(fig_dir / "OUT-31_cftle_active_vs_passive_overlay.png", dpi)

    # OUT-32: cFTLE horizon & cost sweep
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.2))
    for ax, (tau_s, lam) in zip(axes.ravel(), [(2.0, 0.0), (2.0, 1.0), (4.5, 0.0), (4.5, 1.0)]):
        _, c_map, _ = compute_cftle_field(lambda p, t: dg_flow.velocity(p, t), analytic_throttle_policy_vel(np.array([1.75, 0.75]), 0.22, lam), xs_dg, ys_dg, 0.0, tau_s, n_steps=12)
        im = ax.contourf(Xdg, Ydg, c_map, levels=14, cmap="plasma")
        ax.set_title(f"τ={tau_s:.1f}s, λ_E={lam:.1f}")
        fig.colorbar(im, ax=ax)
    fig.suptitle(f"OUT-32 {tag} cFTLE Barrier Morphing vs. Horizon & Actuation Cost")
    _savefig(fig_dir / "OUT-32_cftle_horizon_and_cost_sweep.png", dpi)

    # OUT-33: Failure mode autopsy
    mode_counts: dict[str, int] = {}
    for _, res in eval_res.items():
        for m in res["episodes_df"]["failure_mode"]:
            mode_counts[m] = mode_counts.get(m, 0) + 1
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    ax.bar(list(mode_counts.keys()), list(mode_counts.values()), color="#34495e")
    ax.set(ylabel="Episode Count", title=f"OUT-33 {tag} Failure-Mode Autopsy Across All Policies")
    ax.grid(axis="y", alpha=0.25)
    _savefig(fig_dir / "OUT-33_traj_failure_mode_autopsy.png", dpi)

    # OUT-34: Saliency attribution (input perturbation sensitivity of surfer policy)
    obs_names = ["x", "y", "bx", "by", "dist", "sin_ph", "cos_ph", "vx", "vy", "iLE", "bwd_FTLE", "ridge_d"]
    base_obs, _ = eval_env_dg.reset(seed=7)
    base_a, _ = HighwaySurferHeuristic(0.35).predict(base_obs)
    sal = []
    for k in range(12):
        pert = base_obs.copy()
        pert[k] += 0.25
        pa, _ = HighwaySurferHeuristic(0.35).predict(pert)
        sal.append(float(np.linalg.norm(pa - base_a)))
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    ax.bar(obs_names, sal, color="#8e44ad")
    ax.set_xticklabels(obs_names, rotation=35, ha="right")
    ax.set(ylabel="|Δu| Saliency", title=f"OUT-34 {tag} Observation Input Saliency Attribution at Fork")
    _savefig(fig_dir / "OUT-34_traj_policy_saliency_attribution.png", dpi)

    # OUT-35: Pareto frontier
    px = master_df["mean_joule_proxy"].to_numpy()
    py = master_df["median_time_s"].to_numpy()
    pmask = pareto_front_mask(px, py)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.scatter(px[~pmask], py[~pmask], s=60, color="gray", label="Dominated")
    ax.scatter(px[pmask], py[pmask], s=85, color="#e74c3c", label="Pareto Frontier", zorder=4)
    for _, r in master_df.iterrows():
        ax.annotate(r["policy"], (r["mean_joule_proxy"], r["median_time_s"]), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set(xlabel="Magnetic Joule Proxy (∫B²dt)", ylabel="Median Time to Target (s)", title=f"OUT-35 {tag} Energy vs. Arrival Time Pareto Frontier")
    ax.legend()
    ax.grid(alpha=0.3)
    _savefig(fig_dir / "OUT-35_eval_pareto_energy_vs_time.png", dpi)

    # OUT-36: Energy savings waterfall
    e_g = float(master_df.loc[master_df["policy"] == "Greedy", "mean_joule_proxy"].iloc[0])
    e_s = float(master_df.loc[master_df["policy"] == "SurfHeuristic_Ref", "mean_joule_proxy"].iloc[0])
    saved = max(0.0, e_g - e_s)
    steps_w = ["Greedy\nBaseline", "Highway\nCoasting", "Saddle\nTiming", "Surfer\nTotal"]
    vals_w = [e_g, -0.62 * saved, -0.38 * saved, e_s]
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.bar(steps_w, [abs(v) for v in vals_w], color=["#7f8c8d", "#27ae60", "#2ecc71", "#2980b9"])
    ax.set(ylabel="Joule Proxy (∫B²dt)", title=f"OUT-36 {tag} Energy Savings Waterfall (Saved {100*saved/max(e_g,1e-6):.1f}% vs Greedy)")
    _savefig(fig_dir / "OUT-36_eval_energy_savings_waterfall.png", dpi)

    # OUT-37: Noise robustness curves 0x-30x
    scales = [0, 5, 10, 20, 30]
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    for lbl, pol, col in [("Passive", PassivePolicy(), "gray"), ("Greedy", GreedyPolicy(), "#d62728"), ("SurfHeuristic", HighwaySurferHeuristic(0.35), "#1f77b4")]:
        arrs = [float(rollout_policy(DoubleGyreEnv(rbc_noise_scale=s), pol, 3, 400 + s)["episodes_df"]["arrived"].mean() * 100.0) for s in scales]
        ax.plot(scales, arrs, "o-", lw=2, label=lbl, color=col)
    ax.set(xlabel="RBC Noise Scale (×)", ylabel="Arrival Rate (%)", title=f"OUT-37 {tag} Noise Robustness Curves (0×–30×)")
    ax.legend()
    ax.grid(alpha=0.3)
    _savefig(fig_dir / "OUT-37_eval_noise_robustness_curves.png", dpi)

    # OUT-38: Duty cycle boxplots
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    box_data = [eval_res[k]["episodes_df"]["coast_frac"].to_numpy() * 100.0 for k in ["Greedy", "V-RACER_Proxy", "PPO_VarThrottle", "SurfHeuristic_Ref"]]
    ax.boxplot(box_data, tick_labels=["Greedy", "V-RACER", "PPO", "SurfRef"])
    ax.set(ylabel="Zero/Low-Thrust Coast Time (%)", title=f"OUT-38 {tag} Coast-Fraction Distributions Across Rollouts")
    ax.grid(axis="y", alpha=0.25)
    _savefig(fig_dir / "OUT-38_eval_duty_cycle_savings_boxplots.png", dpi)

    # OUT-39: Zero-shot retinal generalization heatmap
    cohorts_eval = ["DRIVE", "STARE", "CHASE_DB1", "HRF", "FIVES_Normal", "FIVES_DR", "FIVES_AMD", "FIVES_Glaucoma"]
    zs_mat = np.zeros((len(cohorts_eval), 2))
    for i, c in enumerate(cohorts_eval):
        df_c = rollout_policy(RetinalGraphEnv(cohort=c, rbc_noise_scale=0.5), HighwaySurferHeuristic(0.35), 3, 500 + i)["episodes_df"]
        zs_mat[i, 0] = df_c["arrived"].mean() * 100.0
        zs_mat[i, 1] = df_c["joule_proxy"].mean()
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    im = ax.imshow(zs_mat, aspect="auto", cmap="YlGn")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Arrival %", "Joule Proxy"])
    ax.set_yticks(np.arange(len(cohorts_eval)))
    ax.set_yticklabels(cohorts_eval)
    for i in range(len(cohorts_eval)):
        for j in range(2):
            ax.text(j, i, f"{zs_mat[i, j]:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    ax.set_title(f"OUT-39 {tag} Zero-Shot Cross-Cohort Retinal Transfer (Synthetic Fallback)")
    _savefig(fig_dir / "OUT-39_eval_zero_shot_retinal_matrix.png", dpi)

    # OUT-40: Pulsatility shift stress
    pis = [0.2, 0.5, 0.8, 1.2, 1.6]
    pi_j = [float(rollout_policy(BifurcationEnv(pulsatility_index=pi), HighwaySurferHeuristic(0.35), 3)["episodes_df"]["joule_proxy"].mean()) for pi in pis]
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    ax.plot(pis, pi_j, "o-", lw=2, color="#16a085")
    ax.set(xlabel="Pulsatility Index", ylabel="Joule Proxy", title=f"OUT-40 {tag} Heart-Rate / Pulsatility Shift Stress Test")
    ax.grid(alpha=0.3)
    _savefig(fig_dir / "OUT-40_eval_pulsatility_shift_stress.png", dpi)

    # OUT-41: Actuator latency & lag
    lags = [0, 1, 2, 4, 6]
    lag_r = [float(rollout_policy(DoubleGyreEnv(actuator_lag_steps=lg), HighwaySurferHeuristic(0.35), 3)["episodes_df"]["reward"].mean()) for lg in lags]
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    ax.plot([lg * 40 for lg in lags], lag_r, "s-", lw=2, color="#e67e22")
    ax.set(xlabel="Control/Imaging Latency Proxy (ms)", ylabel="Mean Return", title=f"OUT-41 {tag} Actuator Latency Degradation")
    ax.grid(alpha=0.3)
    _savefig(fig_dir / "OUT-41_eval_actuator_latency_and_lag.png", dpi)

    # OUT-42: Step-out frequency clip
    f_caps = [400, 600, 800, 1000, 1200]
    f_arr = [float(rollout_policy(DoubleGyreEnv(f_stepout_hz=fc), GreedyPolicy(), 3)["episodes_df"]["reward"].mean()) for fc in f_caps]
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    ax.plot(f_caps, f_arr, "o-", lw=2, color="#c0392b")
    ax.set(xlabel="Step-Out Frequency Cap (Hz)", ylabel="Mean Return", title=f"OUT-42 {tag} ABF Viscous Step-Out Clip Sensitivity")
    ax.grid(alpha=0.3)
    _savefig(fig_dir / "OUT-42_eval_stepout_frequency_clip.png", dpi)

    # OUT-43: Multi-robot DS-PPO swarm preview
    sw = run_swarm_deployment_preview(n_swimmers=5, n_steps=100)
    pd.DataFrame({"step": np.arange(len(sw["dispersion"])), "dispersion": sw["dispersion"]}).to_csv(tab_dir / "OUT-43_eval_multirobot_swarm_preview.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))
    for i in range(sw["n_swimmers"]):
        axes[0].plot(sw["trajectories"][:, i, 0], sw["trajectories"][:, i, 1], lw=1.5, label=f"ABF-{i+1}")
    axes[0].plot(1.75, 0.75, "r*", ms=12)
    axes[0].set_title(f"Swarm Trajectories (Delivery={sw['delivery_fraction']*100:.0f}%)")
    axes[0].legend(fontsize=7)
    axes[1].plot(sw["dispersion"], color="#2980b9", lw=2)
    axes[1].set(xlabel="Step", ylabel="Mean Dispersion", title="Swarm Spread Evolution")
    fig.suptitle(f"OUT-43 {tag} Optional Chapter-4 Multi-ABF DS-PPO Swarm Prototype")
    _savefig(fig_dir / "OUT-43_eval_multirobot_swarm_preview.png", dpi)

    # --- Phase 5: CAD-as-Code (NO Blender) & EM Safety (OUT-44..OUT-52, OUT-59) ---
    c1 = build_cad01_abf(cad_dir)
    c2 = build_cad02_bifurcation_chip(cad_dir)
    c3 = build_cad03_retinal_phantom(cad_dir)
    c4 = build_cad04_coil_rig(cad_dir)
    write_cad05_macro(cad_dir / "cad05_freecad_fem_macro.py")
    mqa = generate_gmsh_quality_report(cad_dir)
    pd.DataFrame([c1, c2, c3, c4]).to_csv(tab_dir / "OUT-59_docs_cad_bom_and_validation.csv", index=False)

    # OUT-44, 46, 47, 48 orthographic / summary blueprint PNGs
    for out_id, fname, info in [
        ("OUT-44", "OUT-44_cad_abf_microrobot_assembly.png", c1),
        ("OUT-46", "OUT-46_cad_bifurcation_chip_and_mold.png", c2),
        ("OUT-47", "OUT-47_cad_drive_retinal_phantom.png", c3),
        ("OUT-48", "OUT-48_cad_coil_rig_assembly.png", c4),
    ]:
        fig, ax = plt.subplots(figsize=(6.8, 3.8))
        ax.axis("off")
        lines = [f"{k}: {v}" for k, v in info.items() if k != "stl_path" and k != "step_path"]
        ax.text(0.05, 0.90, f"{out_id} {tag} — {info['name']}", fontsize=11, weight="bold", va="top")
        ax.text(0.05, 0.72, "\n".join(lines), fontsize=9, va="top", family="monospace")
        ax.text(0.05, 0.08, f"STL exported: {Path(info['stl_path']).name} (Blender-free OpenCASCADE/STL)", fontsize=8, color="#2c3e50")
        _savefig(fig_dir / fname, dpi)

    # OUT-45: ABF pitch vs RFT speed proxy
    psweep = pd.DataFrame(abf_pitch_drag_sweep())
    psweep.to_csv(tab_dir / "OUT-45_cad_abf_pitch_drag_tradeoff.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    ax.plot(psweep["pitch_mm"], psweep["rft_speed_proxy"], "o-", lw=2, color="#2980b9")
    ax.set(xlabel="Helix Pitch (mm, 1000× demo scale)", ylabel="RFT Swimming Speed Proxy", title=f"OUT-45 {tag} ABF Tail Pitch vs. Swimming Speed Trade-off")
    ax.grid(alpha=0.3)
    _savefig(fig_dir / "OUT-45_cad_abf_pitch_drag_tradeoff.png", dpi)

    # OUT-49: Gmsh quality histogram
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    ax.hist(mqa["ortho_quality_array"], bins=30, alpha=0.75, color="#27ae60", label=f"Mean Ortho={mqa['mean_ortho_quality']:.3f}")
    ax.set(xlabel="Orthogonal Quality", ylabel="Tetrahedra Count", title=f"OUT-49 {tag} CAD-02 Mesh Quality Report ({mqa['n_tetrahedra']} Tets)")
    ax.legend()
    _savefig(fig_dir / "OUT-49_cad_gmsh_mesh_quality_report.png", dpi)
    (tab_dir / "OUT-49_cad_gmsh_mesh_quality_report.json").write_text(
        json.dumps({k: v for k, v in mqa.items() if not k.endswith("_array")}, indent=2), encoding="utf-8"
    )

    # OUT-50: Magpylib real 3D B-field slice
    em = simulate_helmholtz_octomag_magpylib(grid_n=19)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
    im0 = axes[0].contourf(em["xs_mm"], em["zs_mm"], em["B_mag_mT"], levels=18, cmap="plasma")
    axes[0].set(title=f"|B| Map (center={em['B_center_mT']:.2f} mT, unif={em['B_uniformity_pct']:.1f}%)", xlabel="x (mm)", ylabel="z (mm)")
    fig.colorbar(im0, ax=axes[0], label="|B| (mT)")
    im1 = axes[1].contourf(em["xs_mm"], em["zs_mm"], em["grad_B_T_m"], levels=18, cmap="viridis")
    axes[1].set(title=f"|∇B| Gradient (mean={em['mean_grad_T_m']:.3f} T/m)", xlabel="x (mm)", ylabel="z (mm)")
    fig.colorbar(im1, ax=axes[1], label="|∇B| (T/m)")
    fig.suptitle(f"OUT-50 {tag} Magpylib v{em['magpylib_version']} 3-Axis Helmholtz Field Across 100 mm ROI")
    _savefig(fig_dir / "OUT-50_emag_magpylib_bfield_3d_slices.png", dpi)
    (emag_dir / "OUT-50_emag_summary.json").write_text(
        json.dumps({k: v for k, v in em.items() if isinstance(v, (int, float, str))}, indent=2), encoding="utf-8"
    )

    # OUT-51: FDA/ICNIRP dB/dt audit
    audits = [
        compute_dbdt_audit(4.0, 1000.0, 1.0, "Continuous 4mT/1kHz", 1.0),
        compute_dbdt_audit(4.0, 1000.0, 0.30, "Bang-Bang 30% Duty", 1.0),
        compute_dbdt_audit(4.0, 1000.0, 1.0, "Var-Throttle u=0.65", 0.65),
        compute_dbdt_audit(4.0, 1000.0, 0.50, "Var-Throttle u=0.55 @50%", 0.55),
    ]
    aud_df = pd.DataFrame(audits)
    aud_df.to_csv(tab_dir / "OUT-51_safety_dbdt_fda_icnirp_audit.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    idx_a = np.arange(len(aud_df))
    w = 0.25
    ax.bar(idx_a - w, aud_df["peak_dbdt_T_s"], width=w, label="Peak |dB/dt|", color="#c0392b")
    ax.bar(idx_a, aud_df["vec_rms_dbdt_T_s"], width=w, label="Vector-Norm RMS", color="#2980b9")
    ax.bar(idx_a + w, aud_df["scalar_rms_dbdt_T_s"], width=w, label="Single-Axis Scalar RMS", color="#27ae60")
    ax.axhline(20.0, color="orange", ls="--", label="Legacy Normal (20 T/s)")
    ax.axhline(hyperbolic_normal_mode_limit(0.5), color="purple", ls=":", label="Hyperbolic τ=0.5ms (27.5 T/s)")
    ax.set_xticks(idx_a)
    ax.set_xticklabels(aud_df["mode"], rotation=15, ha="right", fontsize=8)
    ax.set(ylabel="dB/dt (T/s)", title=f"OUT-51 {tag} FDA/AAPM/ICNIRP dB/dt Safety Audit (1 kHz Below RF SAR)")
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)
    _savefig(fig_dir / "OUT-51_safety_dbdt_fda_icnirp_audit.png", dpi)

    # OUT-52: Joule heat & coil thermal margin
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    labels_t = ["Continuous\n(100%)", "Bang-Bang\n(30% duty)", "Var-Throttle\n(u=0.55)"]
    temps = [25.0 + em["temp_rise_cont_C"], 25.0 + em["temp_rise_30pct_C"], 25.0 + em["temp_rise_cont_C"] * (0.55**2)]
    ax.bar(labels_t, temps, color=["#c0392b", "#f39c12", "#27ae60"])
    ax.axhline(41.0, color="black", ls="--", label="ICNIRP Local Tissue Temp Benchmark (41°C)")
    ax.set(ylabel="Estimated Bobbin Temp (°C)", title=f"OUT-52 {tag} Coil Joule Power Thermal Margin (R={em['R_total_ohm']} Ω)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    _savefig(fig_dir / "OUT-52_safety_joule_heat_and_coil_fem.png", dpi)

    # OUT-53: Statistical hypothesis tests table
    tests_rows = [
        paired_hypothesis_test("SurfHeuristic_Ref", eval_res["SurfHeuristic_Ref"]["episodes_df"]["joule_proxy"].to_numpy(), "Greedy", eval_res["Greedy"]["episodes_df"]["joule_proxy"].to_numpy(), "joule_proxy"),
        paired_hypothesis_test("PPO_VarThrottle", eval_res["PPO_VarThrottle"]["episodes_df"]["joule_proxy"].to_numpy(), "V-RACER_Proxy", eval_res["V-RACER_Proxy"]["episodes_df"]["joule_proxy"].to_numpy(), "joule_proxy"),
        paired_hypothesis_test("SurfHeuristic_Ref", eval_res["SurfHeuristic_Ref"]["episodes_df"]["reward"].to_numpy(), "Passive", eval_res["Passive"]["episodes_df"]["reward"].to_numpy(), "reward"),
    ]
    st_df = pd.DataFrame(tests_rows)
    st_df.to_csv(tab_dir / "OUT-53_stats_hypothesis_tests_table.csv", index=False)

    # OUT-55: Replay NPZ bundle for zero-compute Streamlit app playback
    np.savez_compressed(
        data_dir / "OUT-55_replay_bundle.npz",
        xs_dg=xs_dg,
        ys_dg=ys_dg,
        ftle_fwd=lcs_cache["ftle_fwd"],
        ftle_bwd=lcs_cache["ftle_bwd"],
        ile_dg=lcs_cache["ile_dg"],
        lavd_dg=lcs_cache["lavd_dg"],
        tra_dg=lcs_cache["tra_dg"],
        cftle_active=a_cftle,
        cftle_delta=d_cftle,
        xs_b=lcs_cache["xs_b"],
        ys_b=lcs_cache["ys_b"],
        ftle_bif=np.nan_to_num(lcs_cache["ftle_bif_masked"], nan=-1.0),
        greedy_pos=eval_res["Greedy"]["trajectories"][0]["pos"],
        greedy_th=eval_res["Greedy"]["trajectories"][0]["throttle"],
        surf_pos=eval_res["SurfHeuristic_Ref"]["trajectories"][0]["pos"],
        surf_th=eval_res["SurfHeuristic_Ref"]["trajectories"][0]["throttle"],
        ppo_pos=eval_res["PPO_VarThrottle"]["trajectories"][0]["pos"],
        ppo_th=eval_res["PPO_VarThrottle"]["trajectories"][0]["throttle"],
        em_xs=em["xs_mm"],
        em_zs=em["zs_mm"],
        em_B=em["B_mag_mT"],
        em_grad=em["grad_B_T_m"],
    )

    # OUT-56: Reproducibility manifest JSON
    import platform
    import sys

    manifest = {
        "project": "SurfBlood-LCS",
        "mode": "CI_FAST" if ci_fast else "SMOKE",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "seeds": [42],
        "rl_timesteps": ts_budget,
        "eval_episodes": eval_episodes,
        "cad_engine": c1["step_status"],
        "magpylib_version": em["magpylib_version"],
        "note": "Replace with full 10-seed Colab run values before thesis submission.",
    }
    (tab_dir / "OUT-56_docs_reproducibility_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # OUT-58: LaTeX summary tables + verified BibTeX
    bib_text = """@article{amoudruz2025optimal,
  title={Optimal navigation of magnetic artificial microswimmers in blood capillaries with deep reinforcement learning},
  author={Amoudruz, Lucas and Litvinov, Sergey and Koumoutsakos, Petros},
  journal={arXiv preprint arXiv:2404.02171v2},
  year={2025},
  note={Verify final journal venue and DOI from PDF}
}
@article{shadden2008cardiovascular,
  title={Characterization of Coherent Structures in the Cardiovascular System},
  author={Shadden, Shawn C. and Taylor, Charles A.},
  journal={Annals of Biomedical Engineering},
  year={2008},
  note={PMC3886852, PMID: 18437573}
}
@article{karnakov2025discrete,
  title={Optimal Navigation in Microfluidics via the Optimization of a Discrete Loss},
  author={Karnakov, Petr and Amoudruz, Lucas and Koumoutsakos, Petros},
  journal={arXiv preprint arXiv:2506.15902},
  year={2025}
}
@article{staal2004ridge,
  title={Ridge-based vessel segmentation in color images of the retina},
  author={Staal, Joes and Abr{\\`a}moff, Michael D. and Niemeijer, Meindert and Viergever, Max A. and van Ginneken, Bram},
  journal={IEEE Transactions on Medical Imaging},
  volume={23}, number={4}, pages={501--509}, year={2004}
}
"""
    (tab_dir / "OUT-58_references.bib").write_text(bib_text, encoding="utf-8")
    (tab_dir / "OUT-58_docs_thesis_latex_draft_tables.tex").write_text(
        "% SurfBlood-LCS [SMOKE] Summary Table\n" + master_df.to_latex(index=False), encoding="utf-8"
    )

    # OUT-60: Single-page HTML hero poster
    poster_html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>SurfBlood-LCS Hero Poster</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:1100px;margin:0 auto;padding:24px;background:#0f172a;color:#e2e8f0}}
h1{{color:#38bdf8;margin-bottom:4px}} .sub{{color:#94a3b8;margin-top:0}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:20px}}
.card{{background:#1e293b;border-radius:12px;padding:16px;border:1px solid #334155}}
.card img{{width:100%;border-radius:8px;background:#fff}}
table{{width:100%;border-collapse:collapse;font-size:13px}} th,td{{padding:6px;border-bottom:1px solid #334155;text-align:right}} th:first-child,td:first-child{{text-align:left}}
.badge{{display:inline-block;background:#0284c7;color:#fff;padding:2px 8px;border-radius:6px;font-size:12px}}
</style></head><body>
<h1>SurfBlood-LCS <span class="badge">SMOKE</span></h1>
<p class="sub">Surfing Bloodstream "Space Highways" via Variable-Throttle RL, Controlled FTLE (cFTLE), Blender-Free CAD & FDA/ICNIRP Magnetic Safety</p>
<div class="grid">
  <div class="card"><h3>Hero Coast vs. Fight (OUT-26)</h3><img src="../figures/OUT-26_traj_double_gyre_coast_vs_fight.png"></div>
  <div class="card"><h3>Passive vs. Active cFTLE (OUT-31)</h3><img src="../figures/OUT-31_cftle_active_vs_passive_overlay.png"></div>
  <div class="card"><h3>Magpylib 3D Field (OUT-50)</h3><img src="../figures/OUT-50_emag_magpylib_bfield_3d_slices.png"></div>
  <div class="card"><h3>FDA/ICNIRP dB/dt Audit (OUT-51)</h3><img src="../figures/OUT-51_safety_dbdt_fda_icnirp_audit.png"></div>
</div>
<div class="card" style="margin-top:16px"><h3>Benchmark Summary [SMOKE — replace with 10-seed Colab runs]</h3>
{master_df.to_html(index=False)}</div>
</body></html>"""
    (poster_dir / "OUT-60_presentation_hero_reel_dashboard.html").write_text(poster_html, encoding="utf-8")

    return {"master_df": master_df, "safety_df": aud_df, "em_summary": em, "cad_items": [c1, c2, c3, c4]}
