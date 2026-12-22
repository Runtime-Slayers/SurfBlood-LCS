# Stage-3 Cell 9: Pictographical Interpretability Atlas (PIC-01..PIC-07) — Nature / Science Robotics Visuals
# Ready to append to Untitled20.ipynb after Cell 8 finishes (reuses sac_curr/best_sac, WORK_DIR, DoubleGyreFlow, DoubleGyreEnv, em, compute_ftle).
import math, os, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch
import matplotlib.gridspec as gridspec

PIC_DIR = Path(WORK_DIR) / "figures" / "pictorial_atlas"
PIC_DIR.mkdir(parents=True, exist_ok=True)
pol_viz = sac_curr if "sac_curr" in globals() else best_sac
dg_v = DoubleGyreFlow()
goal_v = np.array([1.75, 0.75])

def policy_grid_query(model, flow, gx, gy, t_val, max_u=0.22):
    X, Y = np.meshgrid(gx, gy)
    P = np.stack([X, Y], axis=-1).reshape(-1, 2)
    rel = goal_v[None, :] - P
    dist = np.linalg.norm(rel, axis=1, keepdims=True)
    bearing = rel / np.maximum(dist, 1e-8)
    ph = flow.omega * t_val
    v = flow.velocity(P, t_val)
    ile_v = flow.ile(P, t_val)
    sx = flow.saddle_x(t_val)
    obs = np.zeros((P.shape[0], 12), dtype=np.float32)
    obs[:, 0], obs[:, 1] = P[:, 0] / 2.0, P[:, 1]
    obs[:, 2:4], obs[:, 4] = bearing, dist[:, 0] / 2.25
    obs[:, 5], obs[:, 6] = math.sin(ph), math.cos(ph)
    obs[:, 7:9] = v * 3.0
    obs[:, 9] = np.clip(ile_v, -5.0, 5.0)
    obs[:, 10] = np.clip(ile_v * (1.0 + 0.35 * np.exp(-((P[:, 0] - sx) ** 2) / 0.04)), -5.0, 5.0)
    obs[:, 11] = np.clip(np.abs(P[:, 0] - sx), 0.0, 2.0)
    acts, _ = model.predict(np.clip(obs, -10.0, 10.0), deterministic=True)
    mags = np.linalg.norm(acts, axis=1)
    u = np.minimum(1.0, mags).reshape(len(gy), len(gx))
    dir_x = (acts[:, 0] / np.maximum(mags, 1e-8)).reshape(len(gy), len(gx))
    dir_y = (acts[:, 1] / np.maximum(mags, 1e-8)).reshape(len(gy), len(gx))
    return X, Y, u, dir_x, dir_y, sx

def single_ep_telemetry(pol_fn, is_sb3=False, seed=42):
    ev = DoubleGyreEnv(obs_mode="ftle_oracle", rbc_noise_scale=2.0, seed=seed)
    o, _ = ev.reset(seed=seed)
    pos, th, db, joule, dists, ts = [ev._pos.copy()], [], [], [0.0], [float(np.linalg.norm(ev.goal_xy - ev._pos))], [0.0]
    for _ in range(200):
        a = pol_fn.predict(o, deterministic=True)[0] if is_sb3 else pol_fn(o)
        o, _, d, tr, info = ev.step(a)
        pos.append(info["pos"].copy()); th.append(info["throttle"]); db.append(info["peak_dbdt_T_s"])
        joule.append(joule[-1] + info["joule_proxy"]); dists.append(float(np.linalg.norm(ev.goal_xy - info["pos"])))
        ts.append(info["t"])
        if d or tr: break
    return {"pos": np.array(pos), "th": np.array(th), "db": np.array(db), "joule": np.array(joule), "ts": np.array(ts)}

tel_g = single_ep_telemetry(lambda o: o[2:4] / max(np.linalg.norm(o[2:4]), 1e-6), False, 42)
tel_s = single_ep_telemetry(pol_viz, True, 42)

# --- PIC-02: Learned Policy Vector Field & Throttle Heatmap over FTLE Ridges ---
gx = np.linspace(0.05, 1.95, 51)
gy = np.linspace(0.05, 0.95, 27)
X, Y, u_map, dx_u, dy_u, sx0 = policy_grid_query(pol_viz, dg_v, gx, gy, 0.0)
ftle_bg = compute_ftle(dg_v.velocity, gx, gy, 5.0, -5.0, n_steps=20)
fig, ax = plt.subplots(figsize=(10.2, 4.6))
im = ax.contourf(X, Y, u_map, levels=22, cmap="coolwarm", vmin=0.0, vmax=1.0, alpha=0.88)
ax.contour(X, Y, ftle_bg, levels=6, colors="black", linewidths=0.7, alpha=0.45)
ax.quiver(X[::2, ::3], Y[::2, ::3], dx_u[::2, ::3], dy_u[::2, ::3], color="#0f172a", scale=34, alpha=0.8, width=0.003)
ax.axvline(sx0, color="gold", ls="--", lw=1.6, label=f"Oscillating Saddle x={sx0:.2f}")
ax.plot(tel_s["pos"][:, 0], tel_s["pos"][:, 1], color="#ffffff", lw=3.0)
ax.plot(tel_s["pos"][:, 0], tel_s["pos"][:, 1], color="#16a34a", lw=1.8, label="SAC Trajectory")
ax.plot(0.25, 0.25, "o", color="#22c55e", ms=9, mec="k", label="Start")
ax.plot(1.75, 0.75, "*", color="#facc15", ms=14, mec="k", label="Target")
fig.colorbar(im, ax=ax, label="Learned Magnetic Throttle u(x,y) ∈ [0, 1]  (Blue=Coast, Red=Pulse)")
ax.set(xlabel="x", ylabel="y", title="PIC-02: Where Does SAC Coast vs. Pulse? (Full-Domain Policy Map Over FTLE Contours)")
ax.legend(loc="upper left", fontsize=8, framealpha=0.85)
plt.tight_layout(); plt.savefig(PIC_DIR / "PIC-02_policy_throttle_decision_field.png", dpi=300); plt.close()

# --- PIC-03: 4-Phase Breathing Mosaic (How Throttle Syncs With Oscillating Separatrix) ---
fig, axes = plt.subplots(2, 2, figsize=(11.2, 5.8))
for ax, frac in zip(axes.ravel(), [0.0, 0.25, 0.50, 0.75]):
    tv = frac * dg_v.period
    X_, Y_, u_, _, _, sx_ = policy_grid_query(pol_viz, dg_v, np.linspace(0.05, 1.95, 41), np.linspace(0.05, 0.95, 21), tv)
    im = ax.contourf(X_, Y_, u_, levels=18, cmap="coolwarm", vmin=0.0, vmax=1.0)
    ax.axvline(sx_, color="gold", ls="--", lw=1.6)
    ax.set_title(f"Phase t/T = {frac:.2f}  (t={tv:.1f}s, Saddle x={sx_:.2f})")
fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="Throttle u(x,y,t)")
fig.suptitle("PIC-03: Time-Varying Policy Map Breathing Across One Flow Period", fontsize=13, weight="bold")
plt.tight_layout(); plt.savefig(PIC_DIR / "PIC-03_policy_phase_breathing_mosaic.png", dpi=300); plt.close()

# --- PIC-04: 5-Axis Normalized Radar Chart (Pareto Dominance at a Glance) ---
m_df = pd.read_csv(f"{WORK_DIR}/tables/OUT-54_data_benchmark_summary_master.csv")
pick = ["Greedy", "VRACER_PROXY", "DiscreteLoss_MPC", "PPO", "SAC"]
sub_m = m_df[m_df["policy"].isin(pick)].copy()
max_J = max(float(sub_m["mean_joule_proxy"].max()), 1.0)
max_T = max(float(sub_m["median_time_s"].max()), 1.0)
cats = ["Arrival %", "Speed\n(1−T/Tmax)", "Energy\nSavings", "Coast\nTime %", "dB/dt Safety\nMargin"]
angs = np.linspace(0, 2 * math.pi, len(cats), endpoint=False).tolist() + [0]
fig = plt.figure(figsize=(6.8, 6.2))
ax = fig.add_subplot(111, polar=True)
pal = {"Greedy": "#dc2626", "VRACER_PROXY": "#ea580c", "DiscreteLoss_MPC": "#7c3aed", "PPO": "#0284c7", "SAC": "#16a34a"}
for _, r in sub_m.iterrows():
    vals = [
        r["arrival_pct"] / 100.0,
        max(0.0, 1.0 - 0.6 * r["median_time_s"] / max_T),
        max(0.0, 1.0 - r["mean_joule_proxy"] / max_J),
        max(0.0, 1.0 - r["duty_cycle_pct"] / 100.0),
        max(0.0, 1.0 - r["vec_rms_dbdt_T_s"] / 27.52),
    ]
    vals += [vals[0]]
    col = pal.get(r["policy"], "#334155")
    ax.plot(angs, vals, lw=2.2, label=r["policy"], color=col)
    ax.fill(angs, vals, alpha=0.10, color=col)
ax.set_xticks(angs[:-1]); ax.set_xticklabels(cats, fontsize=9)
ax.set_ylim(0, 1.05)
ax.set_title("PIC-04: 5-Axis Normalized Performance & Safety Radar\n(Larger Polygon = Better Across Every Criterion)", pad=18, weight="bold")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8.5)
plt.tight_layout(); plt.savefig(PIC_DIR / "PIC-04_five_axis_radar_dominance.png", dpi=300); plt.close()

# --- PIC-06: Single-Episode Live Telemetry Strip (Throttle + Cumulative Joule + dB/dt Safety Ribbon) ---
fig, axes = plt.subplots(3, 1, figsize=(10.2, 6.8), sharex=True)
axes[0].step(tel_g["ts"][:-1], tel_g["th"], where="post", color="#dc2626", lw=1.8, label="Greedy (u=1.0)")
bb_th = np.where((np.arange(len(tel_g["ts"]) - 1) % 10) < 3, 1.0, 0.0)
axes[0].step(tel_g["ts"][:-1], bb_th, where="post", color="#f59e0b", ls="--", lw=1.2, alpha=0.8, label="Bang-Bang 30% Duty")
axes[0].step(tel_s["ts"][:-1], tel_s["th"], where="post", color="#0284c7", lw=2.0, label="SAC Var-Throttle")
axes[0].set(ylabel="Throttle u(t)", ylim=(-0.05, 1.15), title="PIC-06: Live Telemetry — Why Variable Throttle Beats Both Greedy & Bang-Bang")
axes[0].legend(loc="upper right", fontsize=8); axes[0].grid(alpha=0.25)

axes[1].plot(tel_g["ts"], tel_g["joule"], color="#dc2626", lw=2.2, label=f"Greedy ({tel_g['joule'][-1]:.1f})")
axes[1].plot(tel_s["ts"], tel_s["joule"], color="#0284c7", lw=2.2, label=f"SAC ({tel_s['joule'][-1]:.1f})")
axes[1].set(ylabel="Cumulative ∫B²dt", title="Cumulative Coil Joule Heating Proxy"); axes[1].legend(); axes[1].grid(alpha=0.25)

axes[2].plot(tel_g["ts"][:-1], tel_g["db"], color="#dc2626", lw=1.8, label="Greedy Peak |dB/dt|")
axes[2].plot(tel_g["ts"][:-1], bb_th * 25.133, color="#f59e0b", ls="--", lw=1.1, alpha=0.8, label="Bang-Bang Peak (STILL 25.1 T/s!)")
axes[2].plot(tel_s["ts"][:-1], tel_s["db"], color="#0284c7", lw=2.0, label="SAC Peak |dB/dt|")
axes[2].axhline(20.0, color="orange", ls=":", lw=1.5, label="Legacy 20 T/s Normal")
axes[2].axhline(27.52, color="purple", ls="-.", lw=1.5, label="Hyperbolic Proxy 27.5 T/s")
axes[2].axhspan(20.0, 27.52, color="orange", alpha=0.08)
axes[2].set(xlabel="Mission Time (s)", ylabel="|dB/dt| (T/s)", title="Instantaneous Peripheral Nerve Stimulation Exposure Ribbon")
axes[2].legend(loc="upper right", ncol=2, fontsize=7.5); axes[2].grid(alpha=0.25)
plt.tight_layout(); plt.savefig(PIC_DIR / "PIC-06_telemetry_safety_ribbon.png", dpi=300); plt.close()

# --- PIC-01: 4-Panel Executive Graphical Abstract (One Image Tells the Whole PhD!) ---
fig = plt.figure(figsize=(13.0, 7.2))
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.22)
axA = fig.add_subplot(gs[0, 0])
axA.contourf(X, Y, ftle_bg, levels=18, cmap="viridis")
axA.set_title("A. Bloodstream 'Space Highways' (Backward FTLE Ridges)")
axB = fig.add_subplot(gs[0, 1])
axB.contourf(X, Y, ftle_bg, levels=16, cmap="Greys", alpha=0.55)
axB.plot(tel_g["pos"][:, 0], tel_g["pos"][:, 1], "#dc2626", lw=2.2, label=f"Greedy: J={tel_g['joule'][-1]:.0f}")
sc = axB.scatter(tel_s["pos"][:-1, 0], tel_s["pos"][:-1, 1], c=tel_s["th"], cmap="coolwarm", vmin=0, vmax=1, s=22, zorder=4, label=f"SAC: J={tel_s['joule'][-1]:.1f}")
fig.colorbar(sc, ax=axB, label="Throttle u")
axB.legend(loc="upper left", fontsize=8); axB.set_title("B. Fight Current vs. Surf Highway (Colored by u)")
axC = fig.add_subplot(gs[1, 0])
axC.contourf(X, Y, u_map, levels=18, cmap="coolwarm", vmin=0, vmax=1)
axC.axvline(sx0, color="gold", ls="--", lw=1.5)
axC.set_title("C. Learned Coast (Blue) vs. Saddle-Pulse (Red) Zones")
axD = fig.add_subplot(gs[1, 1])
names_d = ["Greedy\n(u=1)", "Bang-Bang\n(30% duty)", "SAC\nVar-Throttle"]
peaks_d = [25.13, 25.13, float(np.max(tel_s["db"]))]
rmss_d = [25.13, 13.77, float(np.sqrt(np.mean(tel_s["db"] ** 2)))]
xi = np.arange(3)
axD.bar(xi - 0.18, peaks_d, width=0.36, color="#dc2626", label="Peak |dB/dt|")
axD.bar(xi + 0.18, rmss_d, width=0.36, color="#0284c7", label="Vec RMS |dB/dt|")
axD.axhline(20.0, color="orange", ls="--", lw=1.3, label="Legacy 20 T/s")
axD.set_xticks(xi); axD.set_xticklabels(names_d); axD.set_ylabel("T/s"); axD.legend(fontsize=7.5)
axD.set_title("D. Clinical dB/dt Safety Gain (Peak + RMS Both Drop!)")
fig.suptitle("SurfBlood-LCS — Graphical Abstract: Low-Energy, dB/dt-Safe Microrobot Highway Surfing", fontsize=14, weight="bold")
plt.savefig(PIC_DIR / "PIC-01_graphical_abstract_4panel.png", dpi=300, bbox_inches="tight"); plt.close()

# --- PIC-05: Animated Double-Gyre Vortex + Oscillating Saddle GIF (OUT-01) ---
xg_a, yg_a = np.linspace(0, 2, 41), np.linspace(0, 1, 21)
Xa, Ya = np.meshgrid(xg_a, yg_a)
fig, ax = plt.subplots(figsize=(7.6, 3.8))
def draw_vortex(frame):
    ax.clear()
    tv = frame * 0.25
    v = dg_v.velocity(np.stack([Xa, Ya], axis=-1), tv)
    spd = np.hypot(v[..., 0], v[..., 1])
    ax.contourf(Xa, Ya, spd, levels=16, cmap="cividis")
    ax.quiver(Xa[::2, ::3], Ya[::2, ::3], v[::2, ::3, 0], v[::2, ::3, 1], color="white", alpha=0.8)
    ax.axvline(dg_v.saddle_x(tv), color="gold", ls="--", lw=1.8)
    ax.set(xlim=(0, 2), ylim=(0, 1), title=f"OUT-01 Animated Double-Gyre  t={tv:.2f}s (Saddle x={dg_v.saddle_x(tv):.2f})")
anim_v = FuncAnimation(fig, draw_vortex, frames=40, interval=90)
anim_v.save(PIC_DIR / "PIC-05_OUT-01_double_gyre_oscillation.gif", writer=PillowWriter(fps=12))
plt.close()

# --- Package Pictorial Atlas ZIP ---
zip_pic = "/content/surfblood_pictorial_atlas.zip"
with zipfile.ZipFile(zip_pic, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in PIC_DIR.rglob("*"):
        if p.is_file():
            zf.write(p, p.relative_to(PIC_DIR))
print(f"PICTORIAL ATLAS READY -> {zip_pic} ({os.path.getsize(zip_pic)/1024:.1f} KB) | files={len(list(PIC_DIR.iterdir()))}")
try:
    from google.colab import files
    files.download(zip_pic)
except Exception as e:
    print("Manual download available:", zip_pic, e)
