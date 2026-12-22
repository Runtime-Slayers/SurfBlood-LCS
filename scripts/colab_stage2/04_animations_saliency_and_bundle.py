# Stage-2 Cell 8: Exact PyTorch Autograd Saliency (OUT-34), Hero GIF Animation (OUT-26) & Final ZIP
# Paste directly into Colab after Cell 7 (reuses WORK_DIR, best_sac, DoubleGyreEnv, DoubleGyreFlow).
import os, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# 1. Exact PyTorch Autograd Jacobian Saliency over all 12 obs dims (OUT-34)
sal_pol = sac_curr if "sac_curr" in globals() else best_sac
obs_names = ["x", "y", "bx", "by", "dist", "sin_ph", "cos_ph", "vx", "vy", "iLE", "bwd_FTLE", "ridge_d"]
ev_sal = DoubleGyreEnv(obs_mode="ftle_oracle", random_start=True)
grads_all = []
for ep in range(8):
    o, _ = ev_sal.reset(seed=900 + ep)
    for _ in range(15):
        ot = torch.tensor(o[None, :], dtype=torch.float32, device=sal_pol.device, requires_grad=True)
        act_mean = sal_pol.policy.actor(ot, deterministic=True)
        loss = torch.norm(act_mean)
        loss.backward()
        grads_all.append(ot.grad.detach().abs().cpu().numpy()[0])
        a = act_mean.detach().cpu().numpy()[0]
        o, _, done, trunc, _ = ev_sal.step(a)
        if done or trunc: break
mean_sal = np.mean(grads_all, axis=0)
pd.DataFrame({"feature": obs_names, "autograd_saliency": mean_sal}).to_csv(f"{WORK_DIR}/tables/OUT-34_sac_autograd_saliency.csv", index=False)

fig, ax = plt.subplots(figsize=(8.0, 3.8))
ax.bar(obs_names, mean_sal, color="#7c3aed")
ax.set_xticks(range(len(obs_names))); ax.set_xticklabels(obs_names, rotation=35, ha="right")
ax.set(ylabel="Mean |∂||a|| / ∂obs|", title="OUT-34 [COLAB] Exact PyTorch Autograd Saliency (SAC Policy)")
ax.grid(axis="y", alpha=0.25); plt.tight_layout()
plt.savefig(f"{WORK_DIR}/figures/OUT-34_exact_sac_autograd_saliency.png", dpi=300); plt.close()

# 2. Animated Hero GIF: Greedy Counter-Current Fighter vs. SAC Highway Surfer (OUT-26)
def record_traj(pol_fn, is_sb3=False, seed=42):
    ev = DoubleGyreEnv(obs_mode="ftle_oracle", seed=seed)
    o, _ = ev.reset(seed=seed)
    ps, ths = [ev._pos.copy()], []
    for _ in range(200):
        a = pol_fn.predict(o, deterministic=True)[0] if is_sb3 else pol_fn(o)
        o, _, d, tr, info = ev.step(a)
        ps.append(info["pos"].copy()); ths.append(info["throttle"])
        if d or tr: break
    return np.array(ps), np.array(ths)

gp, gth = record_traj(lambda o: o[2:4]/max(np.linalg.norm(o[2:4]), 1e-6), False, 42)
sp, sth = record_traj(sal_pol, True, 42)
dg_a = DoubleGyreFlow()
xg, yg = np.linspace(0, 2, 61), np.linspace(0, 1, 31)
bg_f = compute_ftle(dg_a.velocity, xg, yg, 5.0, -5.0, n_steps=20)

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
for ax, ttl in zip(axes, ["Greedy Fighter (u=1.0)", "SAC Highway Surfer (Variable u)"]):
    ax.contourf(xg, yg, bg_f, levels=16, cmap="Greys", alpha=0.55)
    ax.plot(0.25, 0.25, "go", ms=8); ax.plot(1.75, 0.75, "r*", ms=11)
    ax.set(xlim=(0, 2), ylim=(0, 1), title=ttl)
line_g, = axes[0].plot([], [], "r-", lw=2.2)
pt_g, = axes[0].plot([], [], "ro", ms=6)
line_s, = axes[1].plot([], [], color="#0284c7", lw=2.2)
pt_s, = axes[1].plot([], [], "o", color="#f59e0b", ms=7)
n_frames = max(len(gp), len(sp))

def update(k):
    ig = min(k + 1, len(gp) - 1); is_ = min(k + 1, len(sp) - 1)
    line_g.set_data(gp[:ig, 0], gp[:ig, 1]); pt_g.set_data([gp[ig, 0]], [gp[ig, 1]])
    line_s.set_data(sp[:is_, 0], sp[:is_, 1]); pt_s.set_data([sp[is_, 0]], [sp[is_, 1]])
    return line_g, pt_g, line_s, pt_s

anim = FuncAnimation(fig, update, frames=range(0, n_frames, 2), interval=70, blit=True)
gif_path = f"{WORK_DIR}/figures/OUT-26_hero_greedy_vs_sac_animation.gif"
anim.save(gif_path, writer=PillowWriter(fps=15))
plt.close()
print(f"Saved animation -> {gif_path} ({os.path.getsize(gif_path)/1024:.1f} KB)")

# 3. Package Stage-2 ZIP (all tables + figures + animations + emag)
zip2 = "/content/surfblood_stage2_results.zip"
with zipfile.ZipFile(zip2, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in Path(WORK_DIR).rglob("*"):
        if p.is_file() and p.suffix in {".csv", ".json", ".png", ".gif", ".tex"}:
            zf.write(p, p.relative_to(WORK_DIR))
print(f"PACKAGED STAGE 2 -> {zip2} ({os.path.getsize(zip2)/1024:.1f} KB)")
try:
    from google.colab import files
    files.download(zip2)
except Exception as e:
    print("Manual download available:", zip2, e)
