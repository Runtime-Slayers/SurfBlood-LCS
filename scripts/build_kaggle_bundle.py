#!/usr/bin/env python3
"""Assemble self-contained Kaggle GPU script combining Stage 1 core + Stage 2 + Stage 3 55-image atlas."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "kaggle_run" / "surfblood_stage2_3.py"

PREAMBLE = r'''# SurfBlood-LCS Overnight Kaggle GPU Run: Stage 1 (5-Seed) + Stage 2 (Real Masks, Noise Curriculum, Neural cFTLE, Pathology) + Stage 3 (55 Novel Images + 2 GIFs)
import io, json, math, os, subprocess, sys, time, zipfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["MPLBACKEND"] = "Agg"

print("[SETUP] Installing dependencies on Kaggle GPU...")
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "gymnasium>=0.29", "stable-baselines3>=2.3", "magpylib>=6.0", "huggingface_hub",
])

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import networkx as nx
import numpy as np
import pandas as pd
import torch
from gymnasium import spaces
from matplotlib.animation import FuncAnimation, PillowWriter
from PIL import Image as PILImage
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation as Rot
from scipy.stats import mannwhitneyu, wilcoxon
from skimage.morphology import skeletonize
from stable_baselines3 import PPO, SAC, TD3

FAST_CHECK = False
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WORK_DIR = "/kaggle/working/surfblood_out"
for sub in ["figures", "tables", "emag", "checkpoints"]:
    os.makedirs(os.path.join(WORK_DIR, sub), exist_ok=True)
print(f"[BOOT] DEVICE={DEVICE} | GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} | WORK_DIR={WORK_DIR}")

t0_global = time.perf_counter()

# --- Core Physics, Envs, LCS, Safety & Magpylib v6.3 (SI m -> T -> mT) ---
RHO_BLOOD, MU_BLOOD = 1060.0, 0.004

def murray_daughter_radius(parent_r, f=0.5):
    return parent_r * (f ** (1.0 / 3.0)), parent_r * ((1.0 - f) ** (1.0 / 3.0))

class RBCNoiseModel:
    def __init__(self, base_std=0.015, impulse_prob=0.04, impulse_df=3.0, scale=1.0):
        self.base_std, self.impulse_prob, self.impulse_df, self.scale = base_std, impulse_prob, impulse_df, scale
    def sample(self, rng, dt, shape=(2,)):
        if self.scale <= 0.0:
            return np.zeros(shape, dtype=np.float64)
        sigma = self.base_std * self.scale * np.sqrt(max(dt, 1e-9))
        g = rng.normal(0.0, sigma, size=shape)
        if self.impulse_prob > 0 and rng.random() < self.impulse_prob:
            g = g + np.clip(rng.standard_t(self.impulse_df, size=shape), -5.0, 5.0) * sigma * 1.4
        return g

@dataclass
class ABFStepOutput:
    swim_velocity: np.ndarray
    throttle: float
    field_mT: float
    freq_hz: float
    peak_dbdt_T_s: float
    joule_proxy: float
    stepped_out: bool

class ABFActuator:
    def __init__(self, max_swim_speed=0.22, B_max_mT=4.0, f_max_hz=1000.0, f_stepout_hz=1200.0,
                 lag_steps=0, constant_throttle=None, pns_limit_T_s=20.0):
        self.max_swim_speed, self.B_max_mT, self.f_max_hz = float(max_swim_speed), float(B_max_mT), float(f_max_hz)
        self.f_stepout_hz, self.lag_steps = float(f_stepout_hz), max(0, int(lag_steps))
        self.constant_throttle, self.pns_limit_T_s = constant_throttle, float(pns_limit_T_s)
        self._buf = deque(); self.reset()
    def reset(self):
        self._buf.clear()
        for _ in range(self.lag_steps):
            self._buf.append(np.zeros(2, dtype=np.float64))
    def step(self, raw_action, dt):
        a = np.clip(np.asarray(raw_action, dtype=np.float64).reshape(2), -1.0, 1.0)
        if self.lag_steps > 0:
            self._buf.append(a); cmd = self._buf.popleft()
        else:
            cmd = a
        mag = float(np.hypot(cmd[0], cmd[1]))
        if self.constant_throttle is not None:
            u = float(self.constant_throttle); d = cmd / mag if mag > 1e-8 else np.array([1.0, 0.0])
        else:
            u = min(1.0, mag); d = cmd / mag if mag > 1e-8 else np.zeros(2)
        B_mT = u * self.B_max_mT; req_f = u * self.f_max_hz
        stepped_out = req_f > self.f_stepout_hz; f_hz = min(req_f, self.f_stepout_hz)
        eff = (f_hz / self.f_max_hz) * (0.25 if stepped_out else 1.0)
        return ABFStepOutput(d * (self.max_swim_speed * eff), u, B_mT, f_hz,
                             2.0 * math.pi * f_hz * (B_mT * 1e-3), (B_mT**2) * dt, stepped_out)

class DoubleGyreFlow:
    def __init__(self, A=0.1, epsilon=0.25, omega=2.0*math.pi/10.0):
        self.A, self.epsilon, self.omega = float(A), float(epsilon), float(omega)
        self.period = 2.0 * math.pi / self.omega
    def _ab(self, t):
        s = math.sin(self.omega * t)
        return self.epsilon * s, 1.0 - 2.0 * self.epsilon * s
    def velocity(self, xy, t):
        arr = np.asarray(xy, dtype=np.float64); x, y = arr[..., 0], arr[..., 1]
        a, b = self._ab(t); f = a*x*x + b*x; df = 2.0*a*x + b
        return np.stack([-math.pi*self.A*np.sin(math.pi*f)*np.cos(math.pi*y),
                         math.pi*self.A*np.cos(math.pi*f)*np.sin(math.pi*y)*df], axis=-1)
    def velocity_gradient(self, xy, t):
        arr = np.asarray(xy, dtype=np.float64); x, y = arr[..., 0], arr[..., 1]
        a, b = self._ab(t); f = a*x*x + b*x; df = 2.0*a*x + b; pi2A = (math.pi**2)*self.A
        sp, cp, sy, cy = np.sin(math.pi*f), np.cos(math.pi*f), np.sin(math.pi*y), np.cos(math.pi*y)
        return np.stack([
            np.stack([-pi2A*cp*df*cy, pi2A*sp*sy], axis=-1),
            np.stack([-pi2A*sp*(df**2)*sy + math.pi*self.A*cp*sy*(2*a), pi2A*cp*cy*df], axis=-1),
        ], axis=-2)
    def ile(self, xy, t):
        J = self.velocity_gradient(xy, t)
        s00, s11, s01 = J[...,0,0], J[...,1,1], 0.5*(J[...,0,1] + J[...,1,0])
        return 0.5*(s00 + s11) + np.sqrt(np.maximum(0.0, 0.25*(s00 - s11)**2 + s01**2))
    def saddle_x(self, t):
        a, b = self._ab(t)
        return 1.0 if abs(a) < 1e-12 else (-b + math.sqrt(max(0.0, b*b + 4*a))) / (2*a)

class DoubleGyreEnv(gym.Env):
    def __init__(self, obs_mode="ftle_oracle", rbc_noise_scale=0.0, energy_weight=0.35, pns_weight=0.50,
                 constant_throttle=None, dt=0.1, max_steps=200, swim_speed_max=0.22, goal_radius=0.09,
                 random_start=False, seed=None):
        super().__init__()
        self.flow = DoubleGyreFlow()
        self.obs_mode, self.energy_weight, self.pns_weight = obs_mode, float(energy_weight), float(pns_weight)
        self.dt, self.max_steps, self.goal_radius, self.random_start = float(dt), int(max_steps), float(goal_radius), bool(random_start)
        self.start_xy, self.goal_xy = np.array([0.25, 0.25]), np.array([1.75, 0.75])
        self.noise = RBCNoiseModel(base_std=0.015, scale=rbc_noise_scale)
        self.actuator = ABFActuator(max_swim_speed=swim_speed_max, constant_throttle=constant_throttle)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(12,), dtype=np.float32)
        self._pos, self._t, self._step_count, self._prev_dist = self.start_xy.copy(), 0.0, 0, 0.0
        self._rng = np.random.default_rng(seed)
    def _get_obs(self):
        rel = self.goal_xy - self._pos; dist = float(np.linalg.norm(rel)); bearing = rel/max(dist,1e-8)
        ph = self.flow.omega*self._t; v = self.flow.velocity(self._pos, self._t)
        ile_v = float(self.flow.ile(self._pos, self._t)); sx = self.flow.saddle_x(self._t)
        obs = np.zeros(12, dtype=np.float32)
        obs[0:2], obs[2:4], obs[4], obs[5], obs[6] = [self._pos[0]/2.0, self._pos[1]], bearing, dist/2.25, math.sin(ph), math.cos(ph)
        if self.obs_mode in ("eulerian_v","local_ile","ftle_prescan","ftle_oracle","phase_space"):
            obs[7:9] = v * 3.0
        if self.obs_mode in ("local_ile","ftle_prescan","ftle_oracle","phase_space"):
            obs[9] = np.clip(ile_v, -5.0, 5.0)
        if self.obs_mode in ("ftle_prescan","ftle_oracle","phase_space"):
            nj = 0.08*float(self._rng.normal()) if self.obs_mode == "ftle_prescan" else 0.0
            obs[10] = np.clip(ile_v*(1.0 + 0.35*math.exp(-((self._pos[0]-sx)**2)/0.04)) + nj, -5.0, 5.0)
        if self.obs_mode in ("ftle_oracle","phase_space"):
            obs[11] = np.clip(abs(float(self._pos[0]) - sx), 0.0, 2.0)
        return np.clip(obs, -10.0, 10.0)
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None: self._rng = np.random.default_rng(seed)
        if self.random_start:
            self._pos = np.array([self._rng.uniform(0.12, 0.65), self._rng.uniform(0.12, 0.88)])
            self._t = float(self._rng.uniform(0.0, self.flow.period))
        else:
            self._pos, self._t = self.start_xy.copy(), 0.0
        self._step_count = 0; self._prev_dist = float(np.linalg.norm(self.goal_xy - self._pos))
        self.actuator.reset(); return self._get_obs(), {"t": self._t}
    def step(self, action):
        ao = self.actuator.step(action, self.dt)
        v1 = self.flow.velocity(self._pos, self._t)
        v_mid = self.flow.velocity(self._pos + 0.5*self.dt*(v1 + ao.swim_velocity), self._t + 0.5*self.dt)
        nxt = self._pos + self.dt*(v_mid + ao.swim_velocity) + self.noise.sample(self._rng, self.dt)
        hw = bool(nxt[0] <= 0 or nxt[0] >= 2 or nxt[1] <= 0 or nxt[1] >= 1)
        self._pos = np.array([np.clip(nxt[0], 0.005, 1.995), np.clip(nxt[1], 0.005, 0.995)])
        self._t += self.dt; self._step_count += 1
        dist = float(np.linalg.norm(self.goal_xy - self._pos)); prog = self._prev_dist - dist; self._prev_dist = dist
        arr = dist <= self.goal_radius; trunc = self._step_count >= self.max_steps
        pns_ex = max(0.0, ao.peak_dbdt_T_s - self.actuator.pns_limit_T_s) / 20.0
        rew = 6.0*prog - 0.04 - self.energy_weight*ao.joule_proxy - self.pns_weight*pns_ex - (0.15 if hw else 0.0) + (25.0 if arr else 0.0)
        return self._get_obs(), float(rew), bool(arr), bool(trunc), {
            "arrived": arr, "throttle": ao.throttle, "joule_proxy": ao.joule_proxy,
            "peak_dbdt_T_s": ao.peak_dbdt_T_s, "pos": self._pos.copy(), "t": self._t,
            "ridge_dist": abs(float(self._pos[0]) - self.flow.saddle_x(self._t)),
        }

COHORT_SPECS = {
    "DRIVE": (0.04, 1.00, 0.90, 101), "STARE": (0.07, 0.92, 0.85, 202),
    "CHASE_DB1": (0.06, 1.08, 0.88, 303), "HRF": (0.05, 1.15, 0.92, 404),
    "FIVES_Normal": (0.03, 1.02, 0.90, 501), "FIVES_DR": (0.11, 0.80, 0.78, 502),
    "FIVES_AMD": (0.09, 0.86, 0.82, 503), "FIVES_Glaucoma": (0.08, 0.76, 0.75, 504),
}

def make_retinal_graph(cohort="DRIVE"):
    tort, rscale, bprob, sd = COHORT_SPECS[cohort]; rng = np.random.default_rng(sd); G = nx.DiGraph(); nid = 0
    def add_n(x, y):
        nonlocal nid
        G.add_node(nid, x=float(np.clip(x,0.03,0.97)), y=float(np.clip(y,0.05,0.95))); nid += 1; return nid - 1
    root = add_n(0.06, 0.50)
    def grow(p, ang, ln, r_um, d):
        px, py = G.nodes[p]["x"], G.nodes[p]["y"]
        c = add_n(px + ln*math.cos(ang + rng.uniform(-tort, tort)), py + ln*math.sin(ang + rng.uniform(-tort, tort)))
        G.add_edge(p, c, len_m=max(1e-5, math.hypot(G.nodes[c]["x"]-px, G.nodes[c]["y"]-py)*1e-3), r_um=r_um)
        if d > 0:
            r1, r2 = murray_daughter_radius(r_um, float(rng.uniform(0.42, 0.58)))
            sp = 0.36 + 0.05*d + float(rng.uniform(-0.08, 0.08))
            grow(c, ang+sp, ln*0.8, r1, d-1)
            if rng.random() < bprob or d >= 2: grow(c, ang-sp, ln*0.8, r2, d-1)
    grow(root, 0.0, 0.20, 22.0*rscale, 3); return G

class RetinalGraphEnv(gym.Env):
    def __init__(self, cohort="DRIVE", rbc_noise_scale=0.5, dt=0.04, max_steps=180, seed=None):
        super().__init__(); self.G = make_retinal_graph(cohort)
        outs = [np.array([d["x"], d["y"]]) for n, d in self.G.nodes(data=True) if self.G.out_degree(n)==0]
        self.goal_xy = max(outs, key=lambda p: p[0] + 0.5*p[1]); self.start_xy = np.array([0.06, 0.50])
        self.dt, self.max_steps, self.cohort = dt, max_steps, cohort
        self.noise = RBCNoiseModel(base_std=0.012, scale=rbc_noise_scale); self.actuator = ABFActuator(max_swim_speed=0.42)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(12,), dtype=np.float32)
        self._pos, self._t, self._sc, self._pd = self.start_xy.copy(), 0.0, 0, 0.0; self._rng = np.random.default_rng(seed)
    def _vel(self, p, t):
        pulse = 1.0 + 0.35*math.sin(2*math.pi*t/0.85); out = np.zeros(2)
        for u, v, d in self.G.edges(data=True):
            p0 = np.array([self.G.nodes[u]["x"], self.G.nodes[u]["y"]]); vec = np.array([self.G.nodes[v]["x"], self.G.nodes[v]["y"]]) - p0
            l2 = float(np.dot(vec, vec)) + 1e-12; s = float(np.clip(np.dot(p-p0, vec)/l2, 0, 1))
            dist = float(np.linalg.norm(p - (p0 + s*vec))); rad = max(0.025, d["r_um"]/480.0)
            if dist <= rad*1.4: out += 0.45*pulse*(1.0 - (dist/(rad*1.4))**2)*(vec/math.sqrt(l2))
        return out
    def _obs(self):
        rel = self.goal_xy - self._pos; d = float(np.linalg.norm(rel)); ph = 2*math.pi*self._t/0.85; v = self._vel(self._pos, self._t)
        o = np.zeros(12, dtype=np.float32)
        o[0:2], o[2:4], o[4], o[5], o[6], o[7:9], o[11] = self._pos, rel/max(d,1e-8), d/1.4, math.sin(ph), math.cos(ph), v*2.0, d
        return np.clip(o, -10, 10)
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None: self._rng = np.random.default_rng(seed)
        self._pos = self.start_xy + self._rng.uniform(-0.015, 0.015, 2); self._t, self._sc = float(self._rng.uniform(0, 0.85)), 0
        self._pd = float(np.linalg.norm(self.goal_xy - self._pos)); self.actuator.reset(); return self._obs(), {}
    def step(self, action):
        ao = self.actuator.step(action, self.dt); v = self._vel(self._pos, self._t)
        nxt = np.clip(self._pos + self.dt*(v + ao.swim_velocity) + self.noise.sample(self._rng, self.dt), 0.02, 0.98)
        self._pos, self._t, self._sc = nxt, self._t + self.dt, self._sc + 1
        d = float(np.linalg.norm(self.goal_xy - self._pos)); prog, self._pd = self._pd - d, d
        arr = d <= 0.085; trunc = self._sc >= self.max_steps
        return self._obs(), float(7.0*prog - 0.04 - 0.35*ao.joule_proxy + (25.0 if arr else 0.0)), bool(arr), bool(trunc), {
            "arrived": arr, "throttle": ao.throttle, "joule_proxy": ao.joule_proxy, "peak_dbdt_T_s": ao.peak_dbdt_T_s
        }

def compute_ftle(vel_fn, xs, ys, t0, tau, n_steps=22):
    X, Y = np.meshgrid(xs, ys); pts = np.stack([X, Y], axis=-1).reshape(-1, 2).astype(np.float64).copy()
    dt = float(tau)/n_steps; t = float(t0)
    for _ in range(n_steps):
        k1 = vel_fn(pts, t); k2 = vel_fn(pts+0.5*dt*k1, t+0.5*dt)
        k3 = vel_fn(pts+0.5*dt*k2, t+0.5*dt); k4 = vel_fn(pts+dt*k3, t+dt)
        pts += (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4); t += dt
    phi = pts.reshape(len(ys), len(xs), 2); dx, dy = float(xs[1]-xs[0]), float(ys[1]-ys[0])
    dpx_dy, dpx_dx = np.gradient(phi[...,0], dy, dx); dpy_dy, dpy_dx = np.gradient(phi[...,1], dy, dx)
    s00, s01, s11 = dpx_dx**2+dpy_dx**2, dpx_dx*dpx_dy+dpy_dx*dpy_dy, dpx_dy**2+dpy_dy**2
    lam = np.maximum(1.0, 0.5*(s00+s11+np.sqrt(np.maximum(0.0, (s00-s11)**2 + 4*s01**2))))
    return np.log(np.sqrt(lam))/abs(tau)

def compute_dbdt_audit(B_mT=4.0, freq_hz=1000.0, duty=1.0, label="continuous", u=1.0):
    B_T = B_mT*1e-3*u; f_eff = freq_hz*u; peak = 2.0*math.pi*f_eff*B_T
    vec_rms = peak*math.sqrt(duty); scalar_rms = vec_rms/math.sqrt(2.0)
    tau_ms = 500.0/max(f_eff, 1e-3); hyp = 0.8*20.0*(1.0 + 0.36/tau_ms)
    return {"mode": label, "B_eff_mT": round(B_T*1e3,3), "freq_eff_hz": round(f_eff,1), "duty_cycle": duty,
            "peak_dbdt_T_s": round(peak,3), "vec_rms_dbdt_T_s": round(vec_rms,3), "scalar_rms_dbdt_T_s": round(scalar_rms,3),
            "hyperbolic_limit_T_s": round(hyp,3), "util_hyperbolic_pct": round(100*peak/hyp,2), "relative_joule_power": round((u**2)*duty,4)}

def simulate_magpylib_v6(grid_n=35, roi_half_mm=50.0, r_mm=75.0, turns=180, I_A=4.0):
    import magpylib as magpy
    d_m, sep_m = 2.0*r_mm*1e-3, r_mm*1e-3
    coils = [magpy.current.Circle(current=I_A*turns, diameter=d_m, position=(0,0,z)) for z in (-sep_m/2, sep_m/2)]
    for off in (-sep_m/2, sep_m/2):
        coils.append(magpy.current.Circle(current=I_A*turns*0.5, diameter=d_m, position=(off,0,0), orientation=Rot.from_euler("y",90,degrees=True)))
        coils.append(magpy.current.Circle(current=I_A*turns*0.5, diameter=d_m, position=(0,off,0), orientation=Rot.from_euler("x",90,degrees=True)))
    coll = magpy.Collection(*coils)
    xs = np.linspace(-roi_half_mm, roi_half_mm, grid_n); zs = np.linspace(-roi_half_mm, roi_half_mm, grid_n)
    X, Z = np.meshgrid(xs, zs)
    B_mT = coll.getB(np.stack([X, np.zeros_like(X), Z], axis=-1)*1e-3)*1e3
    B_mag = np.linalg.norm(B_mT, axis=-1); dx_m = (xs[1]-xs[0])*1e-3
    dz, dx = np.gradient(B_mag*1e-3, dx_m, dx_m); grad = np.hypot(dx, dz)
    return {"xs": xs, "zs": zs, "B_mag_mT": B_mag, "grad_T_m": grad,
            "B_center_mT": float(B_mag[grid_n//2, grid_n//2]),
            "B_uniformity_pct": float(100*(1 - np.std(B_mag)/max(np.mean(B_mag),1e-9))),
            "mean_grad_T_m": float(np.mean(grad)), "magpylib_version": magpy.__version__}

def rollout(env, pol, n_eps=40, seed_base=1000, use_env=False):
    rows = []
    for ep in range(n_eps):
        obs, _ = env.reset(seed=seed_base + ep); done = trunc = False
        rew = en = 0.0; ths, dbs = [], []; steps = 0; arr = False
        while not (done or trunc):
            a = pol(obs, env) if use_env else pol.predict(obs, deterministic=True)[0]
            obs, r, done, trunc, info = env.step(a)
            rew += r; en += info["joule_proxy"]; ths.append(info["throttle"]); dbs.append(info["peak_dbdt_T_s"])
            arr = arr or bool(info["arrived"]); steps += 1
        th_a, db_a = np.array(ths), np.array(dbs); v_rms = float(np.sqrt(np.mean(db_a**2))) if db_a.size else 0.0
        rows.append({"arrived": float(arr), "reward": rew, "time_s": steps*env.dt, "joule_proxy": en,
                     "mean_throttle": float(np.mean(th_a)), "duty_cycle": float(np.mean(th_a >= 0.25)),
                     "peak_dbdt_T_s": float(np.max(db_a)), "vec_rms_dbdt_T_s": v_rms, "scalar_rms_dbdt_T_s": v_rms/math.sqrt(2)})
    return pd.DataFrame(rows)

def mpc_act(obs, env, horizon=8, n_ang=12, lam_e=0.35):
    p0, t0, g, dt, um = env._pos.copy(), float(env._t), env.goal_xy, env.dt, env.actuator.max_swim_speed
    best_c, best_a = 1e9, np.zeros(2, dtype=np.float32)
    for th in (0.25, 0.72):
        for ang in np.linspace(0, 2*math.pi, n_ang, endpoint=False):
            a = np.array([math.cos(ang)*th, math.sin(ang)*th]); p, t, ec = p0.copy(), t0, 0.0
            for _ in range(horizon):
                p = p + dt*(env.flow.velocity(p, t) + a*um); t += dt; ec += (th**2)*dt
            c = float(np.linalg.norm(g - p)) + 0.15*lam_e*ec
            if c < best_c: best_c, best_a = c, a.astype(np.float32)
    return best_a

def surf_act(obs, env=None, lam_e=0.35):
    b = np.asarray(obs[2:4], dtype=np.float64); b /= max(float(np.linalg.norm(b)), 1e-6)
    v = np.asarray(obs[7:9], dtype=np.float64); align = float(np.dot(b, v))/(float(np.linalg.norm(v)) + 1e-3)
    rd = abs(float(obs[11]))
    th = (0.15/(1 + 0.5*lam_e)) if (align > 0.55 and obs[4] > 0.12) else min(0.92, (0.48 + 0.44*math.exp(-rd*rd/0.12))/(1 + 0.25*lam_e))
    return (b*th).astype(np.float32)

def cliffs_delta(x, y):
    gt = sum(int(np.sum(xv > y)) for xv in x); lt = sum(int(np.sum(xv < y)) for xv in x)
    return float((gt - lt)/max(len(x)*len(y), 1))

def boot_ci(vals, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    ms = [float(np.mean(rng.choice(vals, len(vals), replace=True))) for _ in range(n_boot)]
    return float(np.mean(vals)), float(np.quantile(ms, 0.025)), float(np.quantile(ms, 0.975))

# --- STAGE 1 REFRESH: Baseline Summary Tables (needed for radar/bars/waterfalls) ---
print("[STAGE 1] Training core baseline comparison (3 seeds, fast GPU)...")
ev_dg = DoubleGyreEnv(obs_mode="ftle_oracle")
master_rows = []
def _rec(name, dfs):
    cat = pd.concat(dfs, ignore_index=True)
    master_rows.append({
        "policy": name, "mode_tag": "KAGGLE_GPU_STAGE2_3", "n_episodes_total": len(cat),
        "arrival_pct": round(100*cat["arrived"].mean(), 2), "mean_reward": round(cat["reward"].mean(), 2),
        "median_time_s": round(cat["time_s"].median(), 2), "mean_joule_proxy": round(cat["joule_proxy"].mean(), 3),
        "mean_throttle": round(cat["mean_throttle"].mean(), 3), "duty_cycle_pct": round(100*cat["duty_cycle"].mean(), 2),
        "peak_dbdt_T_s": round(cat["peak_dbdt_T_s"].max(), 2), "vec_rms_dbdt_T_s": round(cat["vec_rms_dbdt_T_s"].mean(), 2),
        "scalar_rms_dbdt_T_s": round(cat["scalar_rms_dbdt_T_s"].mean(), 2),
    })

_rec("Passive", [rollout(ev_dg, lambda o, e: np.zeros(2, dtype=np.float32), 30, 1000, True)])
_rec("Greedy", [rollout(ev_dg, lambda o, e: o[2:4]/max(np.linalg.norm(o[2:4]),1e-6), 30, 1000, True)])
_rec("DiscreteLoss_MPC", [rollout(ev_dg, mpc_act, 20, 1000, True)])

best_sac = None
for algo in ["ppo", "sac", "td3", "vracer_proxy"]:
    dfs = []
    for sd in [0, 1, 2]:
        et = DoubleGyreEnv(obs_mode="ftle_oracle", constant_throttle=1.0 if algo=="vracer_proxy" else None, seed=sd)
        ee = DoubleGyreEnv(obs_mode="ftle_oracle", constant_throttle=1.0 if algo=="vracer_proxy" else None, seed=sd+500)
        if algo in ("ppo", "vracer_proxy"):
            m = PPO("MlpPolicy", et, learning_rate=3e-4, n_steps=512, batch_size=64, gamma=0.99, ent_coef=0.01, seed=sd, verbose=0, device="cpu", policy_kwargs={"net_arch":[64,64]})
            m.learn(total_timesteps=50000)
        elif algo == "sac":
            m = SAC("MlpPolicy", et, learning_rate=3e-4, buffer_size=40000, batch_size=128, learning_starts=500, seed=sd, verbose=0, device=DEVICE, policy_kwargs={"net_arch":[128,128]})
            m.learn(total_timesteps=30000)
            if best_sac is None: best_sac = m
        else:
            m = TD3("MlpPolicy", et, learning_rate=3e-4, buffer_size=40000, batch_size=128, learning_starts=500, seed=sd, verbose=0, device=DEVICE, policy_kwargs={"net_arch":[128,128]})
            m.learn(total_timesteps=30000)
        dfs.append(rollout(ee, m, 30, 2000+sd*100))
    _rec(algo.upper(), dfs)
    print(f"  done {algo}")

master_df = pd.DataFrame(master_rows)
master_df.to_csv(f"{WORK_DIR}/tables/OUT-54_data_benchmark_summary_master.csv", index=False)

em = simulate_magpylib_v6(grid_n=35)
Path(f"{WORK_DIR}/emag/OUT-50_emag_summary.json").write_text(json.dumps({k: v for k, v in em.items() if isinstance(v, (int, float, str))}, indent=2))
aud_df = pd.DataFrame([
    compute_dbdt_audit(4.0, 1000.0, 1.0, "Continuous 4mT/1kHz", 1.0),
    compute_dbdt_audit(4.0, 1000.0, 0.3, "Bang-Bang 30% Duty", 1.0),
    compute_dbdt_audit(4.0, 1000.0, 1.0, "Var-Throttle u=0.65", 0.65),
    compute_dbdt_audit(4.0, 1000.0, 0.5, "Var-Throttle u=0.55 @50%", 0.55),
])
aud_df.to_csv(f"{WORK_DIR}/tables/OUT-51_safety_dbdt_fda_icnirp_audit.csv", index=False)

zs_rows = []
for c in COHORT_SPECS:
    df_c = rollout(RetinalGraphEnv(cohort=c, rbc_noise_scale=0.5), surf_act, 25, 4000, True)
    zs_rows.append({"cohort": c, "arrival_pct": round(100*df_c["arrived"].mean(), 2), "mean_joule_proxy": round(df_c["joule_proxy"].mean(), 3)})
pd.DataFrame(zs_rows).to_csv(f"{WORK_DIR}/tables/OUT-39_zero_shot_retinal_colab.csv", index=False)
'''

parts = [PREAMBLE]
for rel in [
    "scripts/colab_stage2/01_real_retinal_cohorts.py",
    "scripts/colab_stage2/02_true_policy_cftle_and_ablations.py",
    "scripts/colab_stage2/03_bifurcation_pathology_and_swarm.py",
    "scripts/colab_stage2/04_animations_saliency_and_bundle.py",
    "scripts/colab_stage3/02_novel_55_image_atlas.py",
]:
    txt = (REPO / rel).read_text(encoding="utf-8")
    # Remove Colab-specific auto-download blocks + /content paths -> /kaggle/working paths
    txt = txt.replace("/content/", "/kaggle/working/")
    txt = txt.replace("from google.colab import files\n    files.download(", "print('Ready for download:', ")
    txt = txt.replace("    files.download(zip2)", "    pass")
    txt = txt.replace("    files.download(zip_atlas)", "    pass")
    parts.append(f"\n\n# ===================== {rel} =====================\n" + txt)

# Fix any stray unmatched parenthesis from replacement cleanly by writing final packaging block cleanly
full = "\n".join(parts)
# Clean safe replacement for google.colab download lines
cleaned_lines = []
for line in full.splitlines():
    if "files.download(" in line or "from google.colab import files" in line:
        cleaned_lines.append("    pass  # Kaggle output auto-saved under /kaggle/working/")
    else:
        cleaned_lines.append(line)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(cleaned_lines) + "\n", encoding="utf-8")
print(f"Wrote {OUT} ({OUT.stat().st_size:,} bytes)")
