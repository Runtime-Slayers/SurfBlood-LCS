# Stage-2 Cell 7: Pulsatile Arterial Bifurcation (Healthy/Stenosis/Aneurysm), Latency, Step-Out & 10-ABF Swarm
# Paste directly into Colab after Cell 6 (reuses Cell 2 helpers, WORK_DIR, best_sac, DEVICE).
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import SAC

class BifurcationPathologyEnv(gym.Env):
    def __init__(self, stenosis=0.0, aneurysm=0.0, pulsatility=0.8, seed=None):
        super().__init__()
        self.stenosis, self.aneurysm, self.pi_idx = stenosis, aneurysm, pulsatility
        self.period, self.fork_x, self.dt, self.max_steps = 0.85, 0.75, 0.03, 160
        self.start_xy, self.goal_xy = np.array([0.12, -0.05]), np.array([1.85, 0.39])
        self.noise = RBCNoiseModel(base_std=0.018, scale=0.6)
        self.actuator = ABFActuator(max_swim_speed=0.55)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self.observation_space = spaces.Box(-10.0, 10.0, (12,), dtype=np.float32)
        self._pos, self._t, self._sc, self._pd = self.start_xy.copy(), 0.0, 0, 0.0
        self._rng = np.random.default_rng(seed)

    def _inlet(self, t):
        ph = 2*math.pi*t/self.period
        return max(0.15, 1.0 + self.pi_idx*(0.62*math.sin(ph) + 0.28*math.sin(2*ph-0.6) + 0.12*math.sin(3*ph-1.1)))

    def _vel(self, p, t):
        x, y = float(p[0]), float(p[1])
        U0 = self._inlet(t)
        r_p = 0.25*(1.0 - 0.45*self.stenosis*math.exp(-((x-0.45)**2)/0.02)) + 0.18*self.aneurysm*math.exp(-((x-0.45)**2)/0.04)
        if x <= self.fork_x:
            eta = np.clip(y / max(r_p, 1e-4), -1.2, 1.2)
            prof = max(0.0, 1.0 - eta**2)
            return np.array([U0*(0.25/max(r_p, 1e-4))*prof, 0.45*U0*math.sin(math.pi*np.clip(eta, -1, 1))*(0.5+0.5*math.tanh((x-0.5)*6))])
        s = np.clip((x - self.fork_x)/(2.0 - self.fork_x), 0.0, 1.0)
        yc = 0.42*(s**0.9)
        sg = 1.0 if y >= 0 else -1.0
        r_d = 0.19*(1.0 + 0.22*math.exp(-((s-0.22)**2)/0.03))
        eta = np.clip((y - sg*yc)/max(r_d, 1e-4), -1.2, 1.2)
        prof = max(0.0, 1.0 - eta**2)
        sinus = math.exp(-((s-0.22)**2)/0.025)
        recirc = -0.35*U0*sinus*max(0.0, sg*eta - 0.35)
        return np.array([0.78*U0*prof + recirc, sg*0.30*U0*prof + 0.14*U0*sinus*math.sin(2*math.pi*eta)])

    def _obs(self):
        rel = self.goal_xy - self._pos
        d = float(np.linalg.norm(rel))
        ph = 2*math.pi*self._t/self.period
        v = self._vel(self._pos, self._t)
        o = np.zeros(12, dtype=np.float32)
        o[0:2], o[2:4], o[4], o[5], o[6], o[7:9], o[10], o[11] = (
            [self._pos[0]/2, self._pos[1]/0.75], rel/max(d,1e-8), d/2.2, math.sin(ph), math.cos(ph),
            np.clip(v, -3, 3), self._inlet(self._t), abs(self._pos[0]-self.fork_x))
        return np.clip(o, -10, 10)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None: self._rng = np.random.default_rng(seed)
        self._pos = self.start_xy + self._rng.uniform(-0.03, 0.03, 2)
        self._t, self._sc = float(self._rng.uniform(0, self.period)), 0
        self._pd = float(np.linalg.norm(self.goal_xy - self._pos))
        self.actuator.reset()
        return self._obs(), {}

    def step(self, action):
        ao = self.actuator.step(action, self.dt)
        v = self._vel(self._pos, self._t)
        nxt = self._pos + self.dt*(v + ao.swim_velocity) + self.noise.sample(self._rng, self.dt)
        self._pos = np.array([np.clip(nxt[0], 0.02, 1.98), np.clip(nxt[1], -0.68, 0.68)])
        self._t += self.dt; self._sc += 1
        d = float(np.linalg.norm(self.goal_xy - self._pos))
        prog, self._pd = self._pd - d, d
        arr = d <= 0.14
        wrong = bool(self._pos[0] > 1.75 and self._pos[1] < -0.15)
        trunc = self._sc >= self.max_steps or wrong
        rew = 6.0*prog - 0.04 - 0.35*ao.joule_proxy - (5.0 if wrong else 0.0) + (25.0 if arr else 0.0)
        return self._obs(), float(rew), bool(arr), bool(trunc), {
            "arrived": arr, "throttle": ao.throttle, "joule_proxy": ao.joule_proxy,
            "peak_dbdt_T_s": ao.peak_dbdt_T_s, "phase": (2*math.pi*self._t/self.period) % (2*math.pi)
        }

BIF_STEPS = 4000 if FAST_CHECK else 30000
bif_sac = SAC("MlpPolicy", BifurcationPathologyEnv(0.0, 0.0, 0.8, 42), learning_rate=3e-4, buffer_size=25000,
              batch_size=128, learning_starts=400, seed=42, verbose=0, device=DEVICE)
bif_sac.learn(total_timesteps=BIF_STEPS)

# Test zero-shot on Healthy / 40% Stenosis / 35% Aneurysm / High Pulsatility
path_rows = []
for lbl, stn, anr, pi in [("Healthy", 0.0, 0.0, 0.8), ("Stenosis_40pct", 0.4, 0.0, 0.8),
                          ("Aneurysm_35pct", 0.0, 0.35, 0.8), ("High_HR_Pulsatility", 0.0, 0.0, 1.4)]:
    df_p = rollout(BifurcationPathologyEnv(stn, anr, pi, 123), bif_sac, 30, 7000)
    path_rows.append({"variant": lbl, "arrival_pct": round(100*df_p["arrived"].mean(), 2),
                      "mean_joule_proxy": round(df_p["joule_proxy"].mean(), 3),
                      "duty_cycle_pct": round(100*df_p["duty_cycle"].mean(), 2)})
path_df = pd.DataFrame(path_rows)
path_df.to_csv(f"{WORK_DIR}/tables/OUT-40_bifurcation_pathology_colab.csv", index=False)
print("Bifurcation pathology zero-shot:\n", path_df.to_string(index=False))

# Actuator Latency & Viscous Step-Out Stress Sweep on sac_curr (fallback best_sac) (OUT-41, OUT-42)
eval_pol = sac_curr if "sac_curr" in globals() else best_sac
lat_rows = []
for lag in [0, 1, 2, 4, 6]:
    ev_l = DoubleGyreEnv(obs_mode="ftle_oracle", random_start=True)
    ev_l.actuator = ABFActuator(max_swim_speed=0.22, lag_steps=lag)
    df_l = rollout(ev_l, eval_pol, 30, 8000)
    lat_rows.append({"lag_steps": lag, "lag_ms_proxy": lag*40, "arrival_pct": round(100*df_l["arrived"].mean(), 2),
                     "mean_joule_proxy": round(df_l["joule_proxy"].mean(), 3)})
pd.DataFrame(lat_rows).to_csv(f"{WORK_DIR}/tables/OUT-41_latency_stress_colab.csv", index=False)

step_rows = []
for fc in [400, 600, 800, 1000, 1200]:
    ev_s = DoubleGyreEnv(obs_mode="ftle_oracle", random_start=True)
    ev_s.actuator = ABFActuator(max_swim_speed=0.22, f_stepout_hz=fc)
    df_s = rollout(ev_s, eval_pol, 30, 8500)
    step_rows.append({"f_stepout_hz": fc, "arrival_pct": round(100*df_s["arrived"].mean(), 2),
                      "mean_joule_proxy": round(df_s["joule_proxy"].mean(), 3)})
pd.DataFrame(step_rows).to_csv(f"{WORK_DIR}/tables/OUT-42_stepout_stress_colab.csv", index=False)
print("Saved OUT-40, OUT-41, OUT-42!")

# 10-ABF Cooperative Swarm Test (OUT-43)
rng = np.random.default_rng(42)
dg_sw = DoubleGyreFlow()
goal_sw = np.array([1.75, 0.75])
pos_sw = np.column_stack([rng.uniform(0.15, 0.40, 10), rng.uniform(0.15, 0.55, 10)])
arr_sw = np.zeros(10, dtype=bool); disp = []
for step in range(180):
    ctr = np.mean(pos_sw, axis=0)
    for i in range(10):
        if arr_sw[i]: continue
        rel = goal_sw - pos_sw[i]; d = max(np.linalg.norm(rel), 1e-8)
        bg = dg_sw.velocity(pos_sw[i], step*0.1)
        sep = pos_sw[i] - ctr; sn = max(np.linalg.norm(sep), 1e-4)
        rep = (sep/sn) * (0.06 if sn < 0.14 else 0.0)
        cmd = rel/d + rep; cmd /= max(np.linalg.norm(cmd), 1e-8)
        u = 0.20 if (np.dot(rel/d, bg)/(np.linalg.norm(bg)+1e-3) > 0.5) else 0.75
        pos_sw[i] = np.clip(pos_sw[i] + 0.1*(bg + u*0.22*cmd) + rng.normal(0, 0.005, 2), [0.02, 0.02], [1.98, 0.98])
        if np.linalg.norm(goal_sw - pos_sw[i]) < 0.13: arr_sw[i] = True
    disp.append(float(np.mean(np.linalg.norm(pos_sw - ctr, axis=1))))
print(f"10-ABF Swarm Delivery: {100*np.mean(arr_sw):.0f}% | Final dispersion: {disp[-1]:.3f}")
