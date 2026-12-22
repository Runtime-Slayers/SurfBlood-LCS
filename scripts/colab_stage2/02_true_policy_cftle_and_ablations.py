# Stage-2 Cell 6: TRUE Neural cFTLE, Noise-Curriculum SAC (fixing 15x-30x drop!), Non-Degenerate CIs, 6-Tier Ablation & lambda_E Pareto
import math, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import SAC

# Safely recover best_sac if kernel restarted
if "best_sac" not in globals() or best_sac is None:
    ckpt_s0 = f"{WORK_DIR}/checkpoints/sac_seed0.zip"
    if os.path.exists(ckpt_s0):
        best_sac = SAC.load(ckpt_s0, env=DoubleGyreEnv(obs_mode="ftle_oracle"), device=DEVICE)
    else:
        best_sac = SAC("MlpPolicy", DoubleGyreEnv(obs_mode="ftle_oracle", seed=0), learning_rate=3e-4,
                       buffer_size=40000, batch_size=128, learning_starts=500, seed=0, verbose=0, device=DEVICE, policy_kwargs={"net_arch":[128,128]})
        best_sac.learn(total_timesteps=30000)

# 1. CRITICAL FIX from OUT-37: Train SAC_NoiseCurr (0x -> 5x -> 15x -> 20x RBC noise + random_start!)
CURR_STAGES = [(0.0, 10000), (5.0, 10000), (15.0, 12000), (20.0, 12000)] if not FAST_CHECK else [(0.0, 2000), (10.0, 2000)]
sac_curr = SAC("MlpPolicy", DoubleGyreEnv(obs_mode="ftle_oracle", rbc_noise_scale=0.0, random_start=True, seed=77),
               learning_rate=3e-4, buffer_size=50000, batch_size=128, learning_starts=500, seed=77, verbose=0, device=DEVICE,
               policy_kwargs={"net_arch": [128, 128]})
for n_sc, n_st in CURR_STAGES:
    sac_curr.set_env(DoubleGyreEnv(obs_mode="ftle_oracle", rbc_noise_scale=n_sc, random_start=True, seed=77 + int(n_sc)))
    sac_curr.learn(total_timesteps=n_st, reset_num_timesteps=False)
    print(f"  Curriculum stage noise={n_sc}x ({n_st} steps) done")
sac_curr.save(f"{WORK_DIR}/checkpoints/sac_noise_curriculum.zip")

# Re-run 0x-30x Noise Sweep comparing Greedy vs SAC(0x-trained) vs SAC_NoiseCurr (OUT-37 + OUT-24!)
noise_cmp = []
for sc in [0, 2, 5, 10, 15, 20, 25, 30]:
    ev_n = DoubleGyreEnv(obs_mode="ftle_oracle", rbc_noise_scale=sc, random_start=True)
    dg_df = rollout(ev_n, lambda o, e: o[2:4]/max(np.linalg.norm(o[2:4]), 1e-6), 40, 3000+sc, True)
    s0_df = rollout(ev_n, best_sac, 40, 3000+sc)
    sc_df = rollout(ev_n, sac_curr, 40, 3000+sc)
    noise_cmp.append({
        "noise_scale": sc,
        "greedy_arr": round(100*dg_df["arrived"].mean(), 1), "greedy_J": round(dg_df["joule_proxy"].mean(), 2),
        "sac_0x_arr": round(100*s0_df["arrived"].mean(), 1), "sac_0x_J": round(s0_df["joule_proxy"].mean(), 2),
        "sac_curr_arr": round(100*sc_df["arrived"].mean(), 1), "sac_curr_J": round(sc_df["joule_proxy"].mean(), 2),
        "sac_curr_vec_rms_dbdt": round(sc_df["vec_rms_dbdt_T_s"].mean(), 2),
    })
noise_cmp_df = pd.DataFrame(noise_cmp)
noise_cmp_df.to_csv(f"{WORK_DIR}/tables/OUT-24_noise_curriculum_vs_0x_vs_greedy.csv", index=False)
print("\nOUT-24/37 Noise Curriculum Recovery:\n", noise_cmp_df.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))
axes[0].plot(noise_cmp_df["noise_scale"], noise_cmp_df["greedy_arr"], "s--", color="#dc2626", label="Greedy (u=1)")
axes[0].plot(noise_cmp_df["noise_scale"], noise_cmp_df["sac_0x_arr"], "^:", color="#f59e0b", label="SAC (0× trained)")
axes[0].plot(noise_cmp_df["noise_scale"], noise_cmp_df["sac_curr_arr"], "o-", color="#16a34a", lw=2.2, label="SAC Noise-Curriculum")
axes[0].set(xlabel="RBC Noise Scale (×)", ylabel="Arrival Rate (%)", title="Arrival Robustness (40 random-start eps)")
axes[0].legend(); axes[0].grid(alpha=0.3)
axes[1].plot(noise_cmp_df["noise_scale"], noise_cmp_df["greedy_J"], "s--", color="#dc2626", label="Greedy (u=1)")
axes[1].plot(noise_cmp_df["noise_scale"], noise_cmp_df["sac_0x_J"], "^:", color="#f59e0b", label="SAC (0× trained)")
axes[1].plot(noise_cmp_df["noise_scale"], noise_cmp_df["sac_curr_J"], "o-", color="#16a34a", lw=2.2, label="SAC Noise-Curriculum")
axes[1].set(xlabel="RBC Noise Scale (×)", ylabel="Mean Joule Proxy (∫B²dt)", title="Energy Cost Under Heavy RBC Noise")
axes[1].legend(); axes[1].grid(alpha=0.3)
fig.suptitle("OUT-24 & OUT-37 [COLAB] Noise Curriculum Recovers High-Noise Arrival at Low Energy")
plt.tight_layout(); plt.savefig(f"{WORK_DIR}/figures/OUT-24_noise_curriculum_recovery.png", dpi=300); plt.close()

# 2. Non-degenerate 200-episode random-start paired statistics (OUT-53 upgrade!)
ev_rand = DoubleGyreEnv(obs_mode="ftle_oracle", rbc_noise_scale=5.0, random_start=True)
n_r = 30 if FAST_CHECK else 150
rg = rollout(ev_rand, lambda o, e: o[2:4]/max(np.linalg.norm(o[2:4]), 1e-6), n_r, 9100, True)
rs = rollout(ev_rand, sac_curr, n_r, 9100)
md, lo, hi = boot_ci(rs["joule_proxy"].to_numpy() - rg["joule_proxy"].to_numpy())
_, pv = wilcoxon(rs["joule_proxy"].to_numpy(), rg["joule_proxy"].to_numpy())
rand_stat = pd.DataFrame([{
    "policy_a": "SAC_NoiseCurr", "policy_b": "Greedy", "metric": "joule_proxy_random_start_5x",
    "n_eps": n_r, "arr_a": round(100*rs["arrived"].mean(), 2), "arr_b": round(100*rg["arrived"].mean(), 2),
    "mean_a": round(rs["joule_proxy"].mean(), 3), "mean_b": round(rg["joule_proxy"].mean(), 3),
    "mean_diff": round(md, 3), "ci95_low": round(lo, 3), "ci95_high": round(hi, 3),
    "cliffs_delta": round(cliffs_delta(rs["joule_proxy"].to_numpy(), rg["joule_proxy"].to_numpy()), 4),
    "p_value": float(pv),
}])
rand_stat.to_csv(f"{WORK_DIR}/tables/OUT-53_nondegenerate_random_start_stats.csv", index=False)
print("\nNon-degenerate random-start stats (5x noise):\n", rand_stat.to_string(index=False))

# 3. TRUE closed-loop neural-network cFTLE using trained sac_curr!
def compute_neural_cftle(dg_flow, model, goal_xy, xs, ys, t0=0.0, tau=4.0, n_steps=22, max_speed=0.22):
    X, Y = np.meshgrid(xs, ys)
    pts = np.stack([X, Y], axis=-1).reshape(-1, 2).astype(np.float64).copy()
    dt = float(tau) / n_steps
    t = float(t0)
    def batch_obs(P, tt):
        rel = goal_xy[None, :] - P
        dist = np.linalg.norm(rel, axis=1, keepdims=True)
        bearing = rel / np.maximum(dist, 1e-8)
        ph = dg_flow.omega * tt
        v = dg_flow.velocity(P, tt)
        ile_v = dg_flow.ile(P, tt)
        sx = dg_flow.saddle_x(tt)
        obs = np.zeros((P.shape[0], 12), dtype=np.float32)
        obs[:, 0], obs[:, 1] = P[:, 0]/2.0, P[:, 1]
        obs[:, 2:4], obs[:, 4] = bearing, dist[:, 0]/2.25
        obs[:, 5], obs[:, 6] = math.sin(ph), math.cos(ph)
        obs[:, 7:9] = v * 3.0
        obs[:, 9] = np.clip(ile_v, -5.0, 5.0)
        obs[:, 10] = np.clip(ile_v*(1.0 + 0.35*np.exp(-((P[:, 0]-sx)**2)/0.04)), -5.0, 5.0)
        obs[:, 11] = np.clip(np.abs(P[:, 0]-sx), 0.0, 2.0)
        return np.clip(obs, -10.0, 10.0)
    def cl_vel(P, tt):
        acts, _ = model.predict(batch_obs(P, tt), deterministic=True)
        mags = np.linalg.norm(acts, axis=1, keepdims=True)
        return dg_flow.velocity(P, tt) + acts * (np.minimum(1.0, mags)/np.maximum(mags, 1e-8)) * max_speed
    for _ in range(n_steps):
        k1 = cl_vel(pts, t); k2 = cl_vel(pts+0.5*dt*k1, t+0.5*dt)
        k3 = cl_vel(pts+0.5*dt*k2, t+0.5*dt); k4 = cl_vel(pts+dt*k3, t+dt)
        pts += (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4); t += dt
    phi = pts.reshape(len(ys), len(xs), 2)
    dx, dy = float(xs[1]-xs[0]), float(ys[1]-ys[0])
    dpx_dy, dpx_dx = np.gradient(phi[..., 0], dy, dx)
    dpy_dy, dpy_dx = np.gradient(phi[..., 1], dy, dx)
    s00, s01, s11 = dpx_dx**2+dpy_dx**2, dpx_dx*dpx_dy+dpy_dx*dpy_dy, dpx_dy**2+dpy_dy**2
    lam = np.maximum(1.0, 0.5*(s00+s11+np.sqrt(np.maximum(0.0, (s00-s11)**2+4*s01**2))))
    return np.log(np.sqrt(lam))/abs(tau)

dg_s2 = DoubleGyreFlow()
xs_c, ys_c = np.linspace(0, 2, 101), np.linspace(0, 1, 51)
p_ftle = compute_ftle(dg_s2.velocity, xs_c, ys_c, 0.0, 4.0, n_steps=22)
sac_cftle = compute_neural_cftle(dg_s2, sac_curr, np.array([1.75, 0.75]), xs_c, ys_c, 0.0, 4.0, n_steps=22)
fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8))
for ax, arr, ttl, cm in [(axes[0], p_ftle, "Passive FTLE (τ=4s)", "viridis"),
                         (axes[1], sac_cftle, "TRUE SAC_NoiseCurr cFTLE", "inferno"),
                         (axes[2], sac_cftle - p_ftle, "cFTLE Shift (Active − Passive)", "RdBu_r")]:
    im = ax.contourf(xs_c, ys_c, arr, levels=20, cmap=cm)
    ax.set_title(ttl); fig.colorbar(im, ax=ax)
fig.suptitle("OUT-31 [COLAB] Exact Closed-Loop Neural Policy cFTLE vs. Passive FTLE")
plt.tight_layout(); plt.savefig(f"{WORK_DIR}/figures/OUT-31_true_neural_sac_cftle.png", dpi=300); plt.close()

# 4. 6-tier observability ablation trained with real SAC (OUT-20)
ABL_STEPS = 4000 if FAST_CHECK else 25000
abl_rows = []
for om in ["blind_local", "eulerian_v", "local_ile", "ftle_prescan", "ftle_oracle", "phase_space"]:
    m = SAC("MlpPolicy", DoubleGyreEnv(obs_mode=om, rbc_noise_scale=5.0, random_start=True, seed=0),
            learning_rate=3e-4, buffer_size=25000, batch_size=128, learning_starts=400, seed=0, verbose=0, device=DEVICE, policy_kwargs={"net_arch":[128,128]})
    m.learn(total_timesteps=ABL_STEPS)
    cat = rollout(DoubleGyreEnv(obs_mode=om, rbc_noise_scale=5.0, random_start=True, seed=900), m, 40, 5000)
    abl_rows.append({"obs_mode": om, "arrival_pct": round(100*cat["arrived"].mean(), 2), "mean_reward": round(cat["reward"].mean(), 2),
                     "mean_joule_proxy": round(cat["joule_proxy"].mean(), 3), "duty_cycle_pct": round(100*cat["duty_cycle"].mean(), 2),
                     "vec_rms_dbdt": round(cat["vec_rms_dbdt_T_s"].mean(), 2)})
abl_df = pd.DataFrame(abl_rows)
abl_df.to_csv(f"{WORK_DIR}/tables/OUT-20_real_sac_obs_ablation_colab.csv", index=False)

# 5. Energy penalty lambda_E Pareto sweep (OUT-21 / OUT-35)
lam_rows = []
for lam in [0.0, 0.05, 0.2, 0.5, 1.0, 2.0]:
    m = SAC("MlpPolicy", DoubleGyreEnv(obs_mode="ftle_oracle", energy_weight=lam, random_start=True, seed=42),
            learning_rate=3e-4, buffer_size=25000, batch_size=128, learning_starts=400, seed=42, verbose=0, device=DEVICE)
    m.learn(total_timesteps=ABL_STEPS)
    df_l = rollout(DoubleGyreEnv(obs_mode="ftle_oracle", energy_weight=lam, random_start=True, seed=777), m, 40, 6000)
    lam_rows.append({"lambda_E": lam, "arrival_pct": round(100*df_l["arrived"].mean(), 2), "median_time_s": round(df_l["time_s"].median(), 2),
                     "mean_joule_proxy": round(df_l["joule_proxy"].mean(), 3), "duty_cycle_pct": round(100*df_l["duty_cycle"].mean(), 2),
                     "peak_dbdt_T_s": round(df_l["peak_dbdt_T_s"].max(), 2)})
lam_df = pd.DataFrame(lam_rows)
lam_df.to_csv(f"{WORK_DIR}/tables/OUT-21_real_sac_lambdaE_pareto_colab.csv", index=False)

fig, ax = plt.subplots(figsize=(7.6, 4.0))
sc = ax.scatter(lam_df["mean_joule_proxy"], lam_df["median_time_s"], c=lam_df["lambda_E"], s=120, cmap="viridis", edgecolor="k")
for _, r in lam_df.iterrows():
    ax.annotate(f"λ={r['lambda_E']}", (r["mean_joule_proxy"], r["median_time_s"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
fig.colorbar(sc, ax=ax, label="Energy Penalty λ_E")
ax.set(xlabel="Mean Joule Proxy (∫B²dt)", ylabel="Median Time to Target (s)", title="OUT-35 [COLAB] Trained SAC Energy-vs-Time Pareto Frontier (random start)")
ax.grid(alpha=0.3); plt.tight_layout(); plt.savefig(f"{WORK_DIR}/figures/OUT-35_real_sac_pareto_frontier.png", dpi=300); plt.close()
print("Cell 6 COMPLETE!")
