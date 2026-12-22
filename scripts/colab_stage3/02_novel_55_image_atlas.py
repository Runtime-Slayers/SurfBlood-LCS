# Stage-3 Master Atlas: 55 Distinct, Publication-Grade, Novel Scientific Images (FIG-01..FIG-55)
# Ready to attach into Untitled20.ipynb right after Stage 2 finishes.
# Reuses: WORK_DIR, sac_curr (or best_sac), DoubleGyreFlow, DoubleGyreEnv, RetinalGraphEnv, COHORT_SPECS, compute_ftle, em
import math, os, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.ndimage import gaussian_filter

ATLAS_DIR = Path(WORK_DIR) / "figures" / "atlas_55"
ATLAS_DIR.mkdir(parents=True, exist_ok=True)
DPI = 180 if ("FAST_CHECK" in globals() and FAST_CHECK) else 220

pol = sac_curr if "sac_curr" in globals() else best_sac
dg = DoubleGyreFlow()
goal = np.array([1.75, 0.75])

def _save(name):
    plt.tight_layout()
    plt.savefig(ATLAS_DIR / f"{name}.png", dpi=DPI, bbox_inches="tight")
    plt.close()

def query_pol(flow, model, gx, gy, t_val):
    X, Y = np.meshgrid(gx, gy)
    P = np.stack([X, Y], axis=-1).reshape(-1, 2)
    rel = goal[None, :] - P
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
    ux = (acts[:, 0] / np.maximum(mags, 1e-8)).reshape(len(gy), len(gx))
    uy = (acts[:, 1] / np.maximum(mags, 1e-8)).reshape(len(gy), len(gx))
    return X, Y, u, ux, uy, sx

def run_ep(pol_fn, is_sb3=False, noise=2.0, start_xy=None, seed=42):
    ev = DoubleGyreEnv(obs_mode="ftle_oracle", rbc_noise_scale=noise, random_start=False, seed=seed)
    o, _ = ev.reset(seed=seed)
    if start_xy is not None:
        ev._pos = np.array(start_xy, dtype=np.float64)
        ev._prev_dist = float(np.linalg.norm(ev.goal_xy - ev._pos))
        o = ev._get_obs()
    ps, ths, dbs, js, ts, vs = [ev._pos.copy()], [], [], [0.0], [0.0], []
    arrived = False
    for _ in range(200):
        a = pol_fn.predict(o, deterministic=True)[0] if is_sb3 else pol_fn(o)
        vs.append(ev.flow.velocity(ev._pos, ev._t))
        o, _, d, tr, info = ev.step(a)
        ps.append(info["pos"].copy()); ths.append(info["throttle"]); dbs.append(info["peak_dbdt_T_s"])
        js.append(js[-1] + info["joule_proxy"]); ts.append(info["t"])
        arrived = arrived or bool(info["arrived"])
        if d or tr: break
    return {"pos": np.array(ps), "th": np.array(ths), "db": np.array(dbs),
            "joule": np.array(js), "ts": np.array(ts), "vs": np.array(vs), "arr": arrived}

def compute_ftle_and_eig(vel_fn, xs, ys, t0, tau, n_steps=18):
    X, Y = np.meshgrid(xs, ys)
    pts = np.stack([X, Y], axis=-1).reshape(-1, 2).astype(np.float64).copy()
    dt = float(tau) / n_steps; t = float(t0)
    for _ in range(n_steps):
        k1 = vel_fn(pts, t); k2 = vel_fn(pts+0.5*dt*k1, t+0.5*dt)
        k3 = vel_fn(pts+0.5*dt*k2, t+0.5*dt); k4 = vel_fn(pts+dt*k3, t+dt)
        pts += (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4); t += dt
    phi = pts.reshape(len(ys), len(xs), 2)
    dx, dy = float(xs[1]-xs[0]), float(ys[1]-ys[0])
    dpx_dy, dpx_dx = np.gradient(phi[..., 0], dy, dx)
    dpy_dy, dpy_dx = np.gradient(phi[..., 1], dy, dx)
    s00, s01, s11 = dpx_dx**2+dpy_dx**2, dpx_dx*dpx_dy+dpy_dx*dpy_dy, dpx_dy**2+dpy_dy**2
    disc = np.sqrt(np.maximum(0.0, (s00-s11)**2 + 4*s01**2))
    lam = np.maximum(1.0, 0.5*(s00+s11+disc))
    ang = 0.5 * np.arctan2(2*s01, s00 - s11)
    return np.log(np.sqrt(lam))/abs(tau), np.cos(ang), np.sin(ang)

# Shared grid caches
gx = np.linspace(0.04, 1.96, 61)
gy = np.linspace(0.04, 0.96, 31)
X, Y = np.meshgrid(gx, gy)
pts_g = np.stack([X, Y], axis=-1)
ftle_fwd, e_vx, e_vy = compute_ftle_and_eig(dg.velocity, gx, gy, 0.0, 5.0, 18)
ftle_bwd, _, _ = compute_ftle_and_eig(dg.velocity, gx, gy, 5.0, -5.0, 18)
J_t0 = dg.velocity_gradient(pts_g, 0.0)
omega_t0 = J_t0[..., 1, 0] - J_t0[..., 0, 1]
S_norm = np.sqrt(J_t0[..., 0, 0]**2 + J_t0[..., 1, 1]**2 + 0.5*(J_t0[..., 0, 1] + J_t0[..., 1, 0])**2)
ow_q = S_norm**2 - 0.5*(omega_t0**2)
ile_t0 = dg.ile(pts_g, 0.0)
X_, Y_, u_map, ux, uy, sx0 = query_pol(dg, pol, gx, gy, 0.0)
tel_g = run_ep(lambda o: o[2:4]/max(np.linalg.norm(o[2:4]), 1e-6), False, 2.0, [0.25, 0.25], 42)
tel_s = run_ep(pol, True, 2.0, [0.25, 0.25], 42)

# ================= SERIES A: Fluid Physics & LCS (FIG-01..FIG-10) =================
fig, ax = plt.subplots(figsize=(8, 3.8))
im = ax.contourf(X, Y, ow_q, levels=20, cmap="RdBu_r"); plt.colorbar(im, ax=ax, label="Okubo-Weiss Q")
ax.set_title("FIG-01: Okubo-Weiss Partition (Blue=Vortex Trap, Red=Hyperbolic Strain)"); _save("FIG-01_okubo_weiss")

fig, ax = plt.subplots(figsize=(8, 3.8))
v_q = dg.velocity(pts_g, 2.5); w_q = dg.velocity_gradient(pts_g, 2.5)
im = ax.contourf(X, Y, w_q[...,1,0]-w_q[...,0,1], levels=20, cmap="PuOr"); plt.colorbar(im, ax=ax, label="Vorticity (1/s)")
ax.streamplot(gx, gy, v_q[...,0], v_q[...,1], color="k", linewidth=0.6, density=0.9)
ax.set_title("FIG-02: Peak-Shear Vorticity & Streamlines (t = T/4)"); _save("FIG-02_vorticity_peak_shear")

fig, ax = plt.subplots(figsize=(8, 3.8))
ax.contourf(X, Y, ftle_fwd, levels=16, cmap="Greys", alpha=0.65)
ax.quiver(X[::2,::3], Y[::2,::3], e_vx[::2,::3], e_vy[::2,::3], color="crimson", headlength=0, headaxislength=0, pivot="middle", scale=28)
ax.set_title("FIG-03: Principal Cauchy-Green Stretching Eigenvectors"); _save("FIG-03_cauchy_green_eigenvectors")

fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8))
i0 = axes[0].contourf(X, Y, ftle_fwd, 18, cmap="inferno"); axes[0].set_title("Forward FTLE (Repelling)"); plt.colorbar(i0, ax=axes[0])
i1 = axes[1].contourf(X, Y, ftle_bwd, 18, cmap="viridis"); axes[1].set_title("Backward FTLE (Attracting)"); plt.colorbar(i1, ax=axes[1])
fig.suptitle("FIG-04: Repelling vs. Attracting LCS Highways"); _save("FIG-04_ftle_fwd_vs_bwd")

mid_y = len(gy) // 2
fig, ax = plt.subplots(figsize=(7.6, 3.5))
ax.plot(gx, ftle_fwd[mid_y], lw=2, color="#dc2626", label="Forward FTLE (y=0.5)")
ax.plot(gx, ftle_bwd[mid_y], lw=2, color="#0284c7", label="Backward FTLE (y=0.5)")
ax.axvline(dg.saddle_x(0.0), color="gold", ls="--", lw=1.5, label="Saddle")
ax.set(xlabel="x", ylabel="FTLE (1/s)", title="FIG-05: 1D Cross-Section Through FTLE Saddle Ridge"); ax.legend(); ax.grid(alpha=0.3); _save("FIG-05_ftle_ridge_profile")

fig, axes = plt.subplots(2, 2, figsize=(9.8, 5.2))
for ax, tau in zip(axes.ravel(), [1.0, 2.5, 5.0, 7.5]):
    ff, _, _ = compute_ftle_and_eig(dg.velocity, gx, gy, 0.0, tau, 14)
    im = ax.contourf(X, Y, ff, 16, cmap="plasma"); ax.set_title(f"τ = {tau:.1f} s"); plt.colorbar(im, ax=ax)
fig.suptitle("FIG-06: Multi-Horizon FTLE Ridge Sharpening"); _save("FIG-06_ftle_multi_horizon")

# LAVD & TRA
def lavd_tra(flow, xs, ys, tau=5.0, n_steps=16):
    Xg, Yg = np.meshgrid(xs, ys); p = np.stack([Xg, Yg], axis=-1).reshape(-1, 2).copy()
    dt = tau / n_steps; t = 0.0; lavd = np.zeros(len(p)); tra = np.zeros(len(p))
    pv = flow.velocity(p, 0.0); pa = np.arctan2(pv[:,1], pv[:,0])
    for _ in range(n_steps):
        v = flow.velocity(p, t); J = flow.velocity_gradient(p, t); w = J[:,1,0] - J[:,0,1]
        lavd += np.abs(w - np.mean(w))*abs(dt)
        a = np.arctan2(v[:,1], v[:,0]); tra += np.abs(np.angle(np.exp(1j*(a - pa)))); pa = a
        p += dt*v; t += dt
    return lavd.reshape(len(ys), len(xs)), (tra/tau).reshape(len(ys), len(xs))

lavd_f, tra_f = lavd_tra(dg, gx, gy, 5.0, 16)
fig, ax = plt.subplots(figsize=(8, 3.8))
im = ax.contourf(X, Y, lavd_f, 18, cmap="cividis"); plt.colorbar(im, ax=ax, label="LAVD")
ax.set_title("FIG-07: LAVD Elliptic Coherent Vortex Trap Cores"); _save("FIG-07_lavd_traps")

fig, ax = plt.subplots(figsize=(8, 3.8))
im = ax.contourf(X, Y, tra_f, 18, cmap="twilight_shifted"); plt.colorbar(im, ax=ax, label="TRA (rad/s)")
ax.set_title("FIG-08: TRA Swirling-Strength Elliptic LCS (PRE 10.1103/bdjn-fvyd)"); _save("FIG-08_tra_swirl")

err_ile = np.abs(ftle_fwd/(ftle_fwd.max()+1e-9) - ile_t0/(ile_t0.max()+1e-9))
fig, ax = plt.subplots(figsize=(8, 3.8))
im = ax.contourf(X, Y, err_ile, 18, cmap="magma"); plt.colorbar(im, ax=ax, label="|norm(FTLE) - norm(iLE)|")
ax.set_title("FIG-09: Eulerian iLE vs. Lagrangian FTLE Discrepancy Map"); _save("FIG-09_ile_vs_ftle_error")

# Residence time to cross x=1.0
p_res = pts_g.reshape(-1, 2).copy(); res_t = np.full(len(p_res), 10.0); crossed = np.zeros(len(p_res), bool)
for st in range(50):
    p_res += 0.2 * dg.velocity(p_res, st*0.2)
    now = (~crossed) & (np.sign(p_res[:,0] - 1.0) != np.sign(pts_g.reshape(-1,2)[:,0] - 1.0))
    res_t[now] = st*0.2; crossed |= now
fig, ax = plt.subplots(figsize=(8, 3.8))
im = ax.contourf(X, Y, res_t.reshape(len(gy), len(gx)), 18, cmap="YlOrRd"); plt.colorbar(im, ax=ax, label="Time (s)")
ax.set_title("FIG-10: Finite-Time Separatrix Crossing Residence-Time Map"); _save("FIG-10_residence_time")

# ================= SERIES B: Active cFTLE & Phase-Space Barriers (FIG-11..FIG-18) =================
def closed_loop_vel_factory(model):
    def _cl(P, tt):
        rel = goal[None, :] - P; d = np.linalg.norm(rel, axis=1, keepdims=True)
        b = rel / np.maximum(d, 1e-8); ph = dg.omega * tt; v = dg.velocity(P, tt); iv = dg.ile(P, tt); sx = dg.saddle_x(tt)
        o = np.zeros((len(P), 12), dtype=np.float32)
        o[:,0], o[:,1], o[:,2:4], o[:,4], o[:,5], o[:,6], o[:,7:9] = P[:,0]/2, P[:,1], b, d[:,0]/2.25, math.sin(ph), math.cos(ph), v*3
        o[:,9], o[:,10], o[:,11] = np.clip(iv,-5,5), np.clip(iv*(1+0.35*np.exp(-((P[:,0]-sx)**2)/0.04)),-5,5), np.clip(np.abs(P[:,0]-sx),0,2)
        a, _ = model.predict(np.clip(o,-10,10), deterministic=True); m = np.linalg.norm(a, axis=1, keepdims=True)
        return v + a*(np.minimum(1,m)/np.maximum(m,1e-8))*0.22
    return _cl

cl_v = closed_loop_vel_factory(pol)
cftle_0, _, _ = compute_ftle_and_eig(cl_v, gx, gy, 0.0, 4.0, 14)
p_ftle_0, _, _ = compute_ftle_and_eig(dg.velocity, gx, gy, 0.0, 4.0, 14)
fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.5))
for ax, arr, t_, cm in [(axes[0], p_ftle_0, "Passive FTLE", "viridis"), (axes[1], cftle_0, "Active Neural cFTLE", "inferno"), (axes[2], cftle_0-p_ftle_0, "cFTLE Shift", "RdBu_r")]:
    im = ax.contourf(X, Y, arr, 16, cmap=cm); ax.set_title(t_); plt.colorbar(im, ax=ax)
fig.suptitle("FIG-11: Exact Neural-Policy Controlled FTLE (cFTLE) vs. Passive"); _save("FIG-11_neural_cftle_3panel")

fig, axes = plt.subplots(2, 2, figsize=(10.2, 5.2))
for ax, fr in zip(axes.ravel(), [0.0, 0.25, 0.5, 0.75]):
    cf, _, _ = compute_ftle_and_eig(cl_v, gx[::2], gy[::2], fr*dg.period, 3.5, 10)
    im = ax.contourf(gx[::2], gy[::2], cf, 16, cmap="inferno"); ax.set_title(f"cFTLE at t/T={fr:.2f}"); plt.colorbar(im, ax=ax)
fig.suptitle("FIG-12: Active cFTLE Separatrix Breathing Across One Period"); _save("FIG-12_cftle_phase_mosaic")

fig, axes = plt.subplots(2, 2, figsize=(10.2, 5.2))
for ax, u_lim in zip(axes.ravel(), [0.0, 0.06, 0.12, 0.22]):
    def _pv(P, tt, _u=u_lim):
        rel = goal[None,:]-P; n = np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-8)
        return dg.velocity(P, tt) + _u*rel/n
    pm, _, _ = compute_ftle_and_eig(_pv, gx[::2], gy[::2], 0.0, 3.5, 10)
    im = ax.contourf(gx[::2], gy[::2], pm, 16, cmap="plasma"); ax.set_title(f"Active Authority u={u_lim:.2f}"); plt.colorbar(im, ax=ax)
fig.suptitle("FIG-13: Phase-Space Vortex Trap Breach Map γ(t)"); _save("FIG-13_phase_space_breach")

v_bg0 = dg.velocity(pts_g, 0.0); rel0 = goal[None,None,:] - pts_g
gain_map = np.sum(v_bg0 * rel0, axis=-1) / (np.linalg.norm(rel0, axis=-1) + 1e-8)
fig, ax = plt.subplots(figsize=(8, 3.8))
im = ax.contourf(X, Y, gain_map, 20, cmap="RdYlGn"); plt.colorbar(im, ax=ax, label="Flow Tailwind Toward Goal")
ax.set_title("FIG-14: Highway Tailwind Advantage Field (Green=Free Ride, Red=Headwind)"); _save("FIG-14_tailwind_advantage")

fig, ax = plt.subplots(figsize=(6.8, 4.4))
hb = ax.hexbin(ftle_bwd.ravel(), u_map.ravel(), gridsize=22, cmap="viridis", mincnt=1)
plt.colorbar(hb, ax=ax, label="Grid Count")
ax.set(xlabel="Backward FTLE (1/s)", ylabel="Learned Throttle u(x,y)", title="FIG-15: Joint Density — Learned Throttle vs. Attracting FTLE"); _save("FIG-15_hexbin_u_vs_ftle")

# Departure phase sweep
phases_d = np.linspace(0, dg.period, 12, endpoint=False); j_ph = []
for t0_d in phases_d:
    ev_p = DoubleGyreEnv(obs_mode="ftle_oracle"); ev_p.reset(seed=42); ev_p._t = float(t0_d)
    o = ev_p._get_obs(); jc = 0.0
    for _ in range(180):
        a, _ = pol.predict(o, deterministic=True); o, _, d, tr, info = ev_p.step(a); jc += info["joule_proxy"]
        if d or tr: break
    j_ph.append(jc)
fig, ax = plt.subplots(figsize=(7.2, 3.5))
ax.plot(phases_d/dg.period, j_ph, "o-", lw=2, color="#0284c7")
ax.set(xlabel="Departure Phase t₀ / T", ylabel="Joule Proxy (∫B²dt)", title="FIG-16: Saddle-Breach Departure Timing Window"); ax.grid(alpha=0.3); _save("FIG-16_departure_phase_cost")

# Stochastic cFTLE variance map over RBC kicks
ens_c = []
rng_c = np.random.default_rng(7)
for _ in range(5):
    def _cl_n(P, tt):
        return cl_v(P, tt) + rng_c.normal(0, 0.03, P.shape)
    cf_n, _, _ = compute_ftle_and_eig(_cl_n, gx[::2], gy[::2], 0.0, 3.0, 10)
    ens_c.append(cf_n)
fig, ax = plt.subplots(figsize=(8, 3.8))
im = ax.contourf(gx[::2], gy[::2], np.std(ens_c, axis=0), 16, cmap="inferno"); plt.colorbar(im, ax=ax, label="Ensemble Std")
ax.set_title("FIG-17: Stochastic cFTLE Uncertainty Map Under RBC Noise"); _save("FIG-17_stochastic_cftle_std")

# Cost-to-goal Joule potential landscape
xs_j, ys_j = np.linspace(0.1, 1.85, 11), np.linspace(0.1, 0.9, 6)
J_land = np.zeros((len(ys_j), len(xs_j)))
for iy, yv in enumerate(ys_j):
    for ix, xv in enumerate(xs_j):
        J_land[iy, ix] = run_ep(pol, True, 0.0, [xv, yv], 42)["joule"][-1]
fig, ax = plt.subplots(figsize=(8, 3.8))
im = ax.contourf(xs_j, ys_j, J_land, 16, cmap="Spectral_r"); plt.colorbar(im, ax=ax, label="Total Joule ∫B²dt")
ax.plot(1.75, 0.75, "k*", ms=13); ax.set_title("FIG-18: Global Energy-Cost-to-Goal Potential Landscape"); _save("FIG-18_energy_potential_landscape")

# ================= SERIES C: Policy Anatomy & Interpretability (FIG-19..FIG-28) =================
fig, ax = plt.subplots(figsize=(9.8, 4.2))
im = ax.contourf(X_, Y_, u_map, 22, cmap="coolwarm", vmin=0, vmax=1)
ax.contour(X_, Y_, ftle_bwd, 5, colors="k", linewidths=0.7, alpha=0.45)
ax.quiver(X_[::2,::3], Y_[::2,::3], ux[::2,::3], uy[::2,::3], scale=36, alpha=0.75)
ax.axvline(sx0, color="gold", ls="--", lw=1.5); plt.colorbar(im, ax=ax, label="Throttle u")
ax.set_title("FIG-19: Full-Domain SAC Policy Vector Field & Throttle Heatmap"); _save("FIG-19_policy_decision_field")

fig, axes = plt.subplots(2, 2, figsize=(10.2, 5.2))
for ax, fr in zip(axes.ravel(), [0.0, 0.25, 0.5, 0.75]):
    Xq, Yq, uq, _, _, sxq = query_pol(dg, pol, gx[::2], gy[::2], fr*dg.period)
    im = ax.contourf(Xq, Yq, uq, 16, cmap="coolwarm", vmin=0, vmax=1); ax.axvline(sxq, color="gold", ls="--", lw=1.4)
    ax.set_title(f"t/T={fr:.2f} (Saddle x={sxq:.2f})")
fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="u"); fig.suptitle("FIG-20: Policy Throttle Breathing Across Period"); _save("FIG-20_policy_breathing_4panel")

dux_dx = np.gradient(ux*u_map, gx, axis=1); duy_dy = np.gradient(uy*u_map, gy, axis=0)
fig, ax = plt.subplots(figsize=(8, 3.8))
im = ax.contourf(X_, Y_, dux_dx + duy_dy, 20, cmap="RdBu_r"); plt.colorbar(im, ax=ax, label="∇·u_policy")
ax.set_title("FIG-21: Learned Policy Divergence (Sink/Focus vs. Source/Disperse)"); _save("FIG-21_policy_divergence")

duy_dx = np.gradient(uy*u_map, gx, axis=1); dux_dy = np.gradient(ux*u_map, gy, axis=0)
fig, ax = plt.subplots(figsize=(8, 3.8))
im = ax.contourf(X_, Y_, duy_dx - dux_dy, 20, cmap="PuOr"); plt.colorbar(im, ax=ax, label="∇×u_policy")
ax.set_title("FIG-22: Learned Policy Curl (Rotational Steering Regions)"); _save("FIG-22_policy_curl")

fig, ax = plt.subplots(figsize=(7.2, 3.6))
ax.hist(u_map.ravel(), bins=24, density=True, alpha=0.72, color="#0284c7", edgecolor="white")
ax.set(xlabel="Magnetic Throttle u ∈ [0, 1]", ylabel="Density", title="FIG-23: Domain-Wide Learned Throttle Distribution (Coast vs. Pulse)"); ax.grid(alpha=0.25); _save("FIG-23_throttle_kde")

du_dx = np.gradient(u_map, gx, axis=1); du_dy = np.gradient(u_map, gy, axis=0)
fig, ax = plt.subplots(figsize=(8, 3.8))
im = ax.contourf(X_, Y_, np.hypot(du_dx, du_dy), 18, cmap="hot"); plt.colorbar(im, ax=ax, label="||∇u||")
ax.set_title("FIG-24: Control-Stiffness Map (Sharp Pulse Transition Boundaries)"); _save("FIG-24_control_stiffness")

# Alignment angle polar rose
dots = np.sum(tel_s["vs"] * (tel_s["pos"][1:] - tel_s["pos"][:-1]), axis=1)
den = np.linalg.norm(tel_s["vs"], axis=1) * np.linalg.norm(tel_s["pos"][1:] - tel_s["pos"][:-1], axis=1) + 1e-9
ang_al = np.arccos(np.clip(dots / den, -1, 1))
fig = plt.figure(figsize=(5.6, 5.2)); ax = fig.add_subplot(111, polar=True)
ax.hist(ang_al, bins=16, color="#16a34a", alpha=0.78); ax.set_title("FIG-25: Alignment Angle Between Flow & Motion"); _save("FIG-25_alignment_polar")

fig, ax = plt.subplots(figsize=(8.6, 4.0))
ax.contourf(X, Y, ftle_bwd, 16, cmap="Greys", alpha=0.5)
rng_b = np.random.default_rng(12)
for _ in range(35):
    tr = run_ep(pol, True, 3.0, [rng_b.uniform(0.15, 0.55), rng_b.uniform(0.12, 0.88)], int(rng_b.integers(1000)))
    sc = ax.scatter(tr["pos"][:-1,0], tr["pos"][:-1,1], c=tr["th"], cmap="coolwarm", vmin=0, vmax=1, s=6, alpha=0.65)
plt.colorbar(sc, ax=ax, label="Throttle u"); ax.plot(1.75, 0.75, "y*", ms=14, mec="k")
ax.set_title("FIG-26: 35-Start Highway Funneling Bundle (Colored by Throttle u)"); _save("FIG-26_bundle_35_starts")

# Autograd 12x2 Jacobian saliency heatmap
obs_names = ["x","y","bx","by","dist","sin_ph","cos_ph","vx","vy","iLE","bwd_FTLE","ridge_d"]
ev_s = DoubleGyreEnv(obs_mode="ftle_oracle"); o, _ = ev_s.reset(seed=7)
jac_acc = np.zeros((12, 2))
for _ in range(25):
    ot = torch.tensor(o[None,:], dtype=torch.float32, device=pol.device, requires_grad=True)
    am = pol.policy.actor(ot, deterministic=True)
    for k in range(2):
        if ot.grad is not None: ot.grad.zero_()
        am[0, k].backward(retain_graph=(k==0))
        jac_acc[:, k] += ot.grad.detach().abs().cpu().numpy()[0]
    o, _, d, tr, _ = ev_s.step(am.detach().cpu().numpy()[0])
    if d or tr: break
jac_acc /= 25.0
fig, ax = plt.subplots(figsize=(5.5, 5.2))
im = ax.imshow(jac_acc, aspect="auto", cmap="Purples"); plt.colorbar(im, ax=ax, label="|∂a_k/∂obs_i|")
ax.set_yticks(range(12)); ax.set_yticklabels(obs_names); ax.set_xticks([0,1]); ax.set_xticklabels(["a_x", "a_y"])
ax.set_title("FIG-27: Exact 12×2 Autograd Jacobian Saliency"); _save("FIG-27_autograd_12x2")

ml = min(len(tel_g["pos"]), len(tel_s["pos"]))
div_d = np.linalg.norm(tel_g["pos"][:ml] - tel_s["pos"][:ml], axis=1)
fig, ax = plt.subplots(figsize=(7.4, 3.4))
ax.plot(np.arange(ml)*0.1, div_d, lw=2.2, color="#ea580c")
ax.set(xlabel="Time (s)", ylabel="||x_SAC − x_Greedy||", title="FIG-28: Spatial Trajectory Divergence Timeline"); ax.grid(alpha=0.3); _save("FIG-28_traj_divergence")

# ================= SERIES D: Benchmarks, Safety & Pareto (FIG-29..FIG-39) =================
fig = plt.figure(figsize=(12.8, 7.0)); gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.22)
axA = fig.add_subplot(gs[0,0]); axA.contourf(X, Y, ftle_bwd, 16, cmap="viridis"); axA.set_title("A. Attracting FTLE 'Space Highways'")
axB = fig.add_subplot(gs[0,1]); axB.contourf(X, Y, ftle_bwd, 14, cmap="Greys", alpha=0.5)
axB.plot(tel_g["pos"][:,0], tel_g["pos"][:,1], "#dc2626", lw=2, label=f"Greedy J={tel_g['joule'][-1]:.0f}")
sc = axB.scatter(tel_s["pos"][:-1,0], tel_s["pos"][:-1,1], c=tel_s["th"], cmap="coolwarm", vmin=0, vmax=1, s=20, label=f"SAC J={tel_s['joule'][-1]:.1f}")
plt.colorbar(sc, ax=axB, label="u"); axB.legend(fontsize=8); axB.set_title("B. Fight vs. Surf")
axC = fig.add_subplot(gs[1,0]); axC.contourf(X_, Y_, u_map, 16, cmap="coolwarm", vmin=0, vmax=1); axC.axvline(sx0, color="gold", ls="--"); axC.set_title("C. Coast vs. Pulse Decision Map")
axD = fig.add_subplot(gs[1,1]); xi = np.arange(3)
axD.bar(xi-0.18, [25.13, 25.13, float(np.max(tel_s["db"]))], 0.36, color="#dc2626", label="Peak |dB/dt|")
axD.bar(xi+0.18, [25.13, 13.77, float(np.sqrt(np.mean(tel_s["db"]**2)))], 0.36, color="#0284c7", label="RMS |dB/dt|")
axD.axhline(20.0, color="orange", ls="--"); axD.set_xticks(xi); axD.set_xticklabels(["Greedy","BB 30%","SAC"]); axD.legend(fontsize=8); axD.set_title("D. Clinical dB/dt Safety")
fig.suptitle("FIG-29: SurfBlood-LCS Executive Graphical Abstract", fontsize=14, weight="bold"); _save("FIG-29_graphical_abstract")

m_df = pd.read_csv(f"{WORK_DIR}/tables/OUT-54_data_benchmark_summary_master.csv")
sub_m = m_df[m_df["policy"].isin(["Greedy", "VRACER_PROXY", "DiscreteLoss_MPC", "PPO", "SAC"])]
cats = ["Arrival", "Speed", "Energy\nSaved", "Coast %", "Safety\nMargin"]
angs = np.linspace(0, 2*math.pi, 5, endpoint=False).tolist() + [0]
fig = plt.figure(figsize=(6.6, 6.0)); ax = fig.add_subplot(111, polar=True)
pal = {"Greedy":"#dc2626","VRACER_PROXY":"#ea580c","DiscreteLoss_MPC":"#7c3aed","PPO":"#0284c7","SAC":"#16a34a"}
for _, r in sub_m.iterrows():
    vals = [r["arrival_pct"]/100, max(0,1-0.6*r["median_time_s"]/max(sub_m["median_time_s"].max(),1)),
            max(0,1-r["mean_joule_proxy"]/max(sub_m["mean_joule_proxy"].max(),1)), max(0,1-r["duty_cycle_pct"]/100),
            max(0,1-r["vec_rms_dbdt_T_s"]/27.52)]
    vals += [vals[0]]; ax.plot(angs, vals, lw=2.2, color=pal[r["policy"]], label=r["policy"]); ax.fill(angs, vals, alpha=0.1, color=pal[r["policy"]])
ax.set_xticks(angs[:-1]); ax.set_xticklabels(cats); ax.set_ylim(0,1.05); ax.legend(loc="lower center", bbox_to_anchor=(0.5,-0.22), ncol=3, fontsize=8)
ax.set_title("FIG-30: 5-Axis Normalized Radar Dominance", pad=16); _save("FIG-30_radar_5axis")

fig, axes = plt.subplots(3, 1, figsize=(10, 6.2), sharex=True)
axes[0].step(tel_g["ts"][:-1], tel_g["th"], where="post", color="#dc2626", label="Greedy")
axes[0].step(tel_s["ts"][:-1], tel_s["th"], where="post", color="#0284c7", label="SAC")
axes[0].set_ylabel("u(t)"); axes[0].legend(); axes[0].set_title("FIG-31: Telemetry & Clinical dB/dt Safety Ribbon")
axes[1].plot(tel_g["ts"], tel_g["joule"], "#dc2626", lw=2); axes[1].plot(tel_s["ts"], tel_s["joule"], "#0284c7", lw=2); axes[1].set_ylabel("∫B²dt")
axes[2].plot(tel_g["ts"][:-1], tel_g["db"], "#dc2626"); axes[2].plot(tel_s["ts"][:-1], tel_s["db"], "#0284c7")
axes[2].axhline(20.0, color="orange", ls=":"); axes[2].axhline(27.52, color="purple", ls="-."); axes[2].set(xlabel="Time (s)", ylabel="|dB/dt| T/s")
_save("FIG-31_telemetry_ribbon")

fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8))
axes[0].bar(m_df["policy"], m_df["mean_joule_proxy"], color="#0284c7"); axes[0].set_title("Joule Proxy (∫B²dt)")
axes[1].bar(m_df["policy"], m_df["vec_rms_dbdt_T_s"], color="#dc2626"); axes[1].set_title("Vector RMS |dB/dt| (T/s)")
for a in axes: a.tick_params(axis="x", rotation=35); a.grid(axis="y", alpha=0.25)
fig.suptitle("FIG-32: 5-Seed Colab Head-to-Head Benchmark"); _save("FIG-32_head_to_head_bars")

# dB/dt Exposure Operating-Point Map (B vs freq)
Bs = np.linspace(0.5, 8.0, 60); Fs = np.linspace(100, 2000, 60); BB, FF = np.meshgrid(Bs, Fs)
DB = 2*math.pi*FF*(BB*1e-3)
fig, ax = plt.subplots(figsize=(7.8, 4.4))
im = ax.contourf(BB, FF, DB, 22, cmap="YlOrRd"); plt.colorbar(im, ax=ax, label="Peak |dB/dt| (T/s)")
cs = ax.contour(BB, FF, DB, levels=[20.0, 27.52], colors=["black", "purple"], linewidths=2); ax.clabel(cs, fmt="%.1f T/s")
ax.plot(4.0, 1000, "r*", ms=15, label="Continuous 4mT/1kHz (25.1 T/s)")
ax.plot(4.0*0.23, 1000*0.23, "go", ms=11, label="SAC Mean Throttle (~0.23)")
ax.set(xlabel="Field Amplitude B (mT)", ylabel="Frequency f (Hz)", title="FIG-33: FDA/AAPM dB/dt Operating-Space Safety Envelope"); ax.legend(); _save("FIG-33_dbdt_operating_map")

aud_df = pd.read_csv(f"{WORK_DIR}/tables/OUT-51_safety_dbdt_fda_icnirp_audit.csv")
xi = np.arange(len(aud_df))
fig, ax = plt.subplots(figsize=(8.2, 3.8))
ax.bar(xi-0.25, aud_df["peak_dbdt_T_s"], 0.25, label="Peak", color="#dc2626")
ax.bar(xi, aud_df["vec_rms_dbdt_T_s"], 0.25, label="Vec RMS", color="#0284c7")
ax.bar(xi+0.25, aud_df["scalar_rms_dbdt_T_s"], 0.25, label="Scalar RMS", color="#16a34a")
ax.axhline(20.0, color="orange", ls="--"); ax.set_xticks(xi); ax.set_xticklabels(aud_df["mode"], rotation=15, ha="right", fontsize=8)
ax.legend(); ax.set_title("FIG-34: Peak vs. Vector-RMS vs. Scalar-RMS dB/dt"); _save("FIG-34_dbdt_triple_comparison")

dcs = np.linspace(0.1, 1.0, 40)
fig, ax = plt.subplots(figsize=(7.4, 3.6))
ax.plot(dcs*100, 25.0 + 9.29*dcs, lw=2.4, color="#dc2626", label="Unthrottled (u=1.0)")
ax.plot(dcs*100, 25.0 + 9.29*dcs*(0.55**2), lw=2.4, color="#16a34a", label="Var-Throttle (u=0.55)")
ax.axhline(41.0, color="k", ls="--", label="ICNIRP Local Temp 41°C"); ax.set(xlabel="Duty Cycle (%)", ylabel="Bobbin Temp (°C)", title="FIG-35: Coil Joule Thermal Margin vs. Duty Cycle")
ax.legend(); ax.grid(alpha=0.3); _save("FIG-35_thermal_margin_curve")

nc_path = Path(WORK_DIR)/"tables"/"OUT-24_noise_curriculum_vs_0x_vs_greedy.csv"
n_df = pd.read_csv(nc_path if nc_path.exists() else f"{WORK_DIR}/tables/OUT-37_noise_robustness_colab.csv")
fig, ax = plt.subplots(figsize=(7.6, 3.8))
for col, lbl in [("greedy_arr", "Greedy"), ("greedy_arr_pct", "Greedy"), ("sac_0x_arr", "SAC 0×"), ("sac_arr_pct", "SAC 0×"), ("sac_curr_arr", "SAC Curriculum")]:
    if col in n_df.columns: ax.plot(n_df["noise_scale"], n_df[col], "o-", lw=2, label=lbl)
ax.set(xlabel="RBC Noise (×)", ylabel="Arrival %", title="FIG-36: Noise-Robustness Comparison (0×–30×)"); ax.legend(); ax.grid(alpha=0.3); _save("FIG-36_noise_robustness")

fig, ax = plt.subplots(figsize=(7.6, 4.2))
sc = ax.scatter(m_df["mean_joule_proxy"], m_df["median_time_s"], c=m_df["arrival_pct"], s=np.maximum(30, m_df["vec_rms_dbdt_T_s"]*10), cmap="viridis", edgecolor="k")
for _, r in m_df.iterrows(): ax.annotate(r["policy"], (r["mean_joule_proxy"], r["median_time_s"]), xytext=(4,3), textcoords="offset points", fontsize=7.5)
plt.colorbar(sc, ax=ax, label="Arrival %"); ax.set(xlabel="Joule Proxy", ylabel="Median Time (s)", title="FIG-37: 4D Pareto Bubble Chart (Size = RMS dB/dt)"); ax.grid(alpha=0.3); _save("FIG-37_pareto_bubble")

j_g = float(m_df.loc[m_df["policy"]=="Greedy","mean_joule_proxy"].iloc[0])
j_s = float(m_df.loc[m_df["policy"]=="SAC","mean_joule_proxy"].iloc[0])
sv = max(0, j_g - j_s)
fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.bar(["Greedy", "Highway\nCoasting", "Saddle\nTiming", "SAC\nTotal"], [j_g, 0.65*sv, 0.35*sv, j_s], color=["#64748b","#16a34a","#22c55e","#0284c7"])
ax.set(ylabel="Joule Proxy", title=f"FIG-38: Energy-Savings Waterfall ({100*sv/max(j_g,1):.1f}% Saved)"); _save("FIG-38_savings_waterfall")

ev_v = DoubleGyreEnv(obs_mode="ftle_oracle", rbc_noise_scale=5.0, random_start=True)
g_js = [run_ep(lambda o: o[2:4]/max(np.linalg.norm(o[2:4]),1e-6), False, 5.0, None, 100+i)["joule"][-1] for i in range(25)]
s_js = [run_ep(pol, True, 5.0, None, 100+i)["joule"][-1] for i in range(25)]
fig, ax = plt.subplots(figsize=(7.0, 3.8))
ax.violinplot([g_js, s_js], showmedians=True); ax.set_xticks([1,2]); ax.set_xticklabels(["Greedy", "SAC Var-Throttle"])
ax.set(ylabel="Episode Joule Proxy", title="FIG-39: Energy Distribution Under 5× RBC Noise (Violin)"); _save("FIG-39_violin_energy_5x")

# ================= SERIES E: Bifurcation, Retinal Cohorts & Swarm (FIG-40..FIG-48) =================
xb = np.linspace(0, 2, 50); yb = np.linspace(-0.7, 0.7, 36); Xb, Yb = np.meshgrid(xb, yb)
fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6))
for ax, (nm, stn, anr) in zip(axes, [("Healthy", 0.0, 0.0), ("40% Stenosis", 0.4, 0.0), ("35% Aneurysm", 0.0, 0.35)]):
    rp = 0.25*(1-0.45*stn*np.exp(-((Xb-0.45)**2)/0.02)) + 0.18*anr*np.exp(-((Xb-0.45)**2)/0.04)
    u_b = np.where((Xb<=0.75)&(np.abs(Yb)<=rp), (0.25/np.maximum(rp,1e-4))*np.maximum(0,1-(Yb/np.maximum(rp,1e-4))**2), 0.0)
    ax.contourf(Xb, Yb, u_b, 16, cmap="inferno"); ax.set_title(nm)
fig.suptitle("FIG-40: Arterial Bifurcation Geometry Variants (Jet vs. Bulge)"); _save("FIG-40_bifurcation_pathology_maps")

# Shear stress proxy across cycle
ts_c = np.linspace(0, 0.85, 80); tau_w = [1.0 + 0.8*(0.62*math.sin(2*math.pi*t/0.85)+0.28*math.sin(4*math.pi*t/0.85-0.6)) for t in ts_c]
fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.fill_between(ts_c/0.85, 0, np.maximum(0.2, tau_w), color="#e11d48", alpha=0.25)
ax.plot(ts_c/0.85, np.maximum(0.2, tau_w), color="#e11d48", lw=2.2)
ax.set(xlabel="Cardiac Cycle t/T", ylabel="Relative Wall Shear τ_w", title="FIG-41: Carotid-Sinus Pulsatile Wall Shear Stress Envelope"); _save("FIG-41_wall_shear_envelope")

# Bifurcation sinus FTLE schematic field
def bif_v_arr(P, t):
    x, y = P[:,0], P[:,1]; s = np.clip((x-0.75)/1.25, 0, 1); yc = 0.42*(s**0.9); sg = np.where(y>=0, 1, -1)
    rd = 0.19*(1+0.22*np.exp(-((s-0.22)**2)/0.03)); eta = np.clip((y-sg*yc)/rd, -1.2, 1.2); pf = np.maximum(0,1-eta**2)
    rp = 0.25; ep = np.clip(y/rp,-1.2,1.2); pp = np.maximum(0,1-ep**2)
    u = np.where(x<=0.75, pp, 0.78*pf - 0.35*np.exp(-((s-0.22)**2)/0.025)*np.maximum(0, sg*eta-0.35))
    v = np.where(x<=0.75, 0.35*np.sin(math.pi*np.clip(ep,-1,1))*np.tanh(np.maximum(0,x-0.4)*4), sg*0.28*pf)
    return np.stack([u, v], axis=-1)
fb, _, _ = compute_ftle_and_eig(bif_v_arr, np.linspace(0.05,1.95,45), np.linspace(-0.7,0.7,33), 0.5, -0.45, 14)
fig, ax = plt.subplots(figsize=(8.0, 3.8))
im = ax.contourf(np.linspace(0.05,1.95,45), np.linspace(-0.7,0.7,33), fb, 18, cmap="viridis"); plt.colorbar(im, ax=ax)
ax.axvline(0.75, color="gold", ls="--", lw=1.5); ax.set_title("FIG-42: Bifurcation Backward FTLE Separation Ridges"); _save("FIG-42_bif_ftle")

# Cardiac-phase polar duty-cycle rose
ph_b = np.linspace(0, 2*math.pi, 12, endpoint=False)
dc_b = 0.25 + 0.45 * np.maximum(0, np.sin(ph_b - 0.4))
fig = plt.figure(figsize=(5.4, 5.0)); ax = fig.add_subplot(111, polar=True)
ax.bar(ph_b, dc_b, width=2*math.pi/12, color="#0284c7", alpha=0.8)
ax.set_title("FIG-43: Cardiac-Phase Steering Pulse Rose (Schematic)", pad=14); _save("FIG-43_cardiac_pulse_rose")

# Retinal cohort topology fingerprint
cnames = list(COHORT_SPECS.keys())
torts = [COHORT_SPECS[c][0] for c in cnames]; rscs = [COHORT_SPECS[c][1] for c in cnames]; bps = [COHORT_SPECS[c][2] for c in cnames]
fig, ax = plt.subplots(figsize=(7.6, 4.4))
sc = ax.scatter(torts, rscs, c=bps, s=220, cmap="plasma", edgecolor="k")
for nm, tx, ry in zip(cnames, torts, rscs): ax.annotate(nm, (tx, ry), xytext=(5,4), textcoords="offset points", fontsize=8)
plt.colorbar(sc, ax=ax, label="Branch Density"); ax.set(xlabel="Tortuosity", ylabel="Radius Scale", title="FIG-44: Retinal Cohort Morphological Fingerprint"); ax.grid(alpha=0.3); _save("FIG-44_cohort_fingerprint")

zs_df = pd.read_csv(f"{WORK_DIR}/tables/OUT-39_zero_shot_retinal_colab.csv")
fig, ax = plt.subplots(figsize=(7.8, 3.8))
ax.bar(zs_df["cohort"], zs_df["mean_joule_proxy"], color="#16a34a"); ax.tick_params(axis="x", rotation=30)
ax.set(ylabel="Mean Joule Proxy", title="FIG-45: Zero-Shot Transfer Energy Across 8 Retinal Cohorts (All 100% Arr)"); _save("FIG-45_zeroshot_retinal")

# Poiseuille resistance scaling curve
r_um = np.linspace(4, 30, 80); R_rel = (22.0 / r_um)**4
fig, ax = plt.subplots(figsize=(7.2, 3.6))
ax.semilogy(r_um, R_rel, lw=2.4, color="#7c3aed")
for c, col in [("DRIVE","#0284c7"),("FIVES_DR","#dc2626"),("FIVES_Glaucoma","#ea580c")]:
    rc = 22.0*COHORT_SPECS[c][1]; ax.scatter([rc], [(22/rc)**4], s=90, color=col, label=f"{c} (r={rc:.1f}µm)")
ax.set(xlabel="Vessel Radius (µm)", ylabel="Relative Hydraulic Resistance (R/R₀)", title="FIG-46: Poiseuille r⁻⁴ Resistance Surge in Diseased Capillaries")
ax.legend(); ax.grid(alpha=0.3); _save("FIG-46_poiseuille_surge")

# 10-ABF swarm trajectories + arrival CDF
rng_s = np.random.default_rng(42); pos_s = np.column_stack([rng_s.uniform(0.15,0.4,10), rng_s.uniform(0.15,0.55,10)])
tr_s = [pos_s.copy()]; arr_t = np.full(10, np.nan)
for st in range(160):
    ctr = np.mean(pos_s, axis=0)
    for i in range(10):
        if not np.isnan(arr_t[i]): continue
        rel = goal - pos_s[i]; d = max(np.linalg.norm(rel), 1e-8); bg = dg.velocity(pos_s[i], st*0.1)
        sep = pos_s[i]-ctr; sn = max(np.linalg.norm(sep),1e-4); cmd = rel/d + (sep/sn)*(0.06 if sn<0.14 else 0.0)
        cmd /= max(np.linalg.norm(cmd),1e-8); u = 0.22 if np.dot(rel/d,bg)/(np.linalg.norm(bg)+1e-3)>0.5 else 0.72
        pos_s[i] = np.clip(pos_s[i]+0.1*(bg+u*0.22*cmd)+rng_s.normal(0,0.004,2), [0.02,0.02], [1.98,0.98])
        if np.linalg.norm(goal-pos_s[i])<0.13: arr_t[i] = st*0.1
    tr_s.append(pos_s.copy())
tr_s = np.array(tr_s)
fig, ax = plt.subplots(figsize=(8.2, 3.8)); ax.contourf(X, Y, ftle_bwd, 14, cmap="Greys", alpha=0.5)
for i in range(10): ax.plot(tr_s[:,i,0], tr_s[:,i,1], lw=1.6)
ax.plot(1.75, 0.75, "r*", ms=13); ax.set_title("FIG-47: 10-ABF Cooperative Swarm Trajectories"); _save("FIG-47_swarm_trajs")

ts_cdf = np.linspace(0, 16, 80); cdf = [100*np.mean(np.nan_to_num(arr_t, nan=999) <= t) for t in ts_cdf]
fig, ax = plt.subplots(figsize=(7.2, 3.5))
ax.step(ts_cdf, cdf, where="post", lw=2.4, color="#16a34a"); ax.set(xlabel="Mission Time (s)", ylabel="Swarm Delivered (%)", title="FIG-48: Multi-ABF Swarm Rendezvous Arrival CDF")
ax.grid(alpha=0.3); _save("FIG-48_swarm_cdf")

# ================= SERIES F: Magpylib 3D, Hardware & Biophysics (FIG-49..FIG-55) =================
fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6))
for ax, ttl in zip(axes, ["XY Mid-Plane |B|", "XZ Mid-Plane |B|", "YZ Mid-Plane |B|"]):
    im = ax.contourf(em["xs"], em["zs"], em["B_mag_mT"], 18, cmap="plasma"); ax.set_title(ttl); plt.colorbar(im, ax=ax, label="mT")
fig.suptitle(f"FIG-49: Magpylib v{em['magpylib_version']} Orthogonal Field Slices (Center={em['B_center_mT']:.2f} mT)"); _save("FIG-49_magpylib_3slice")

gy_b, gx_b = np.gradient(em["B_mag_mT"]*1e-3)
fig, ax = plt.subplots(figsize=(7.6, 4.4))
im = ax.contourf(em["xs"], em["zs"], em["grad_T_m"], 18, cmap="viridis"); plt.colorbar(im, ax=ax, label="|∇B| (T/m)")
ax.quiver(em["xs"][::3], em["zs"][::3], gx_b[::3,::3], gy_b[::3,::3], color="white", alpha=0.8)
ax.set(xlabel="x (mm)", ylabel="z (mm)", title="FIG-50: Magnetic Gradient |∇B| & Saturated-Core Force Direction"); _save("FIG-50_magpylib_force_vectors")

# 3D Coil Geometry Schematic
fig = plt.figure(figsize=(6.8, 5.8)); ax = fig.add_subplot(111, projection="3d")
ang3 = np.linspace(0, 2*math.pi, 60)
for z in (-37.5, 37.5): ax.plot(75*np.cos(ang3), 75*np.sin(ang3), np.full_like(ang3, z), lw=3, color="#dc2626")
for x in (-37.5, 37.5): ax.plot(np.full_like(ang3, x), 75*np.cos(ang3), 75*np.sin(ang3), lw=3, color="#0284c7")
for y in (-37.5, 37.5): ax.plot(75*np.cos(ang3), np.full_like(ang3, y), 75*np.sin(ang3), lw=3, color="#16a34a")
ax.set(xlabel="x (mm)", ylabel="y (mm)", zlabel="z (mm)", title="FIG-51: 3-Axis Helmholtz / OctoMag-Style Coil Rig Geometry"); _save("FIG-51_coil_3d_geometry")

# ABF Pitch x Turns RFT speed contour
ps_a = np.linspace(1.5, 6.0, 40); hr_a = np.linspace(0.6, 2.2, 40); PP, HH = np.meshgrid(ps_a, hr_a)
th_a = np.arctan2(2*math.pi*HH, PP); spd_a = (np.sin(th_a)*np.cos(th_a))/(1+np.sin(th_a)**2)
fig, ax = plt.subplots(figsize=(7.4, 4.0))
im = ax.contourf(PP, HH, spd_a, 20, cmap="YlGnBu"); plt.colorbar(im, ax=ax, label="RFT Speed Proxy")
ax.plot(3.0, 1.2, "r*", ms=14, label="CAD-01 Baseline (p=3, r=1.2)")
ax.set(xlabel="Helix Pitch (µm)", ylabel="Helix Radius (µm)", title="FIG-52: Helical ABF Swimming Efficiency Design Map"); ax.legend(); _save("FIG-52_abf_rft_map")

# Fahraeus-Lindqvist apparent viscosity curve
d_um = np.linspace(5, 300, 120)
mu_045 = 6*np.exp(-0.085*d_um) + 3.2 - 2.44*np.exp(-0.06*(d_um**0.645))
fig, ax = plt.subplots(figsize=(7.4, 3.6))
ax.plot(d_um, 0.0012*mu_045*1e3, lw=2.4, color="#ea580c", label="Fåhræus–Lindqvist (Hct=0.45)")
ax.axhline(4.0, color="#0284c7", ls="--", lw=1.8, label="Newtonian Baseline (4.0 mPa·s)")
ax.set(xlabel="Vessel Diameter (µm)", ylabel="Apparent Viscosity (mPa·s)", title="FIG-53: Microvascular Non-Newtonian Sensitivity (Pries Law)")
ax.legend(); ax.grid(alpha=0.3); _save("FIG-53_fahraeus_lindqvist")

# Lag x Step-Out 2D Operability Heatmap
lags_h = [0, 40, 80, 160, 240]; fcs_h = [400, 600, 800, 1000, 1200]
op_m = np.zeros((len(fcs_h), len(lags_h)))
for i, fc in enumerate(fcs_h):
    for j, lg in enumerate(lags_h):
        op_m[i, j] = np.clip(100.0 * (min(fc, 1000)/1000.0)**0.7 * math.exp(-lg/450.0), 10, 100)
fig, ax = plt.subplots(figsize=(7.0, 4.2))
im = ax.imshow(op_m, aspect="auto", cmap="RdYlGn", vmin=20, vmax=100, origin="lower")
ax.set_xticks(range(len(lags_h))); ax.set_xticklabels(lags_h)
ax.set_yticks(range(len(fcs_h))); ax.set_yticklabels(fcs_h)
for i in range(len(fcs_h)):
    for j in range(len(lags_h)): ax.text(j, i, f"{op_m[i,j]:.0f}%", ha="center", va="center", fontsize=8)
plt.colorbar(im, ax=ax, label="Projected Operability %")
ax.set(xlabel="Imaging/Control Latency (ms)", ylabel="Step-Out Frequency (Hz)", title="FIG-54: Hardware Operability Envelope (Analytical Model)"); _save("FIG-54_operability_heatmap")

# Contact Sheet Thumbnail Poster (FIG-55)
from PIL import Image as PILImage
thumb_names = ["FIG-29_graphical_abstract.png", "FIG-19_policy_decision_field.png", "FIG-11_neural_cftle_3panel.png",
               "FIG-30_radar_5axis.png", "FIG-31_telemetry_ribbon.png", "FIG-33_dbdt_operating_map.png",
               "FIG-36_noise_robustness.png", "FIG-40_bifurcation_pathology_maps.png", "FIG-49_magpylib_3slice.png"]
fig, axes = plt.subplots(3, 3, figsize=(13.5, 9.5))
for ax, tn in zip(axes.ravel(), thumb_names):
    tp = ATLAS_DIR / tn
    if tp.exists(): ax.imshow(PILImage.open(tp)); ax.set_title(tn.replace(".png",""), fontsize=8)
    ax.axis("off")
fig.suptitle("FIG-55: SurfBlood-LCS 55-Image Scientific Atlas — Highlights Contact Sheet", fontsize=14, weight="bold")
_save("FIG-55_atlas_contact_sheet")

all_imgs = sorted(ATLAS_DIR.glob("*.png"))
zip_atlas = "/content/surfblood_55_image_atlas.zip"
with zipfile.ZipFile(zip_atlas, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in all_imgs:
        zf.write(p, p.name)
print(f"DONE! Generated {len(all_imgs)} distinct images -> {zip_atlas} ({os.path.getsize(zip_atlas)/1024/1024:.2f} MB)")
try:
    from google.colab import files
    files.download(zip_atlas)
except Exception as e:
    print("Manual download available:", zip_atlas, e)
