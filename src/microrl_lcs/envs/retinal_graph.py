"""Retinal vessel mask -> skeleton -> Poiseuille weighted graph + cohort fallback & Gym env."""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import networkx as nx
import numpy as np
from gymnasium import spaces
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

from .abf_dynamics import ABFActuator
from .physics import (
    compute_dimensionless_numbers,
    murray_daughter_radius,
    poiseuille_resistance,
    wall_shear_stress,
)
from .rbc_noise import RBCNoiseModel

COHORT_SPECS: dict[str, dict[str, float]] = {
    "DRIVE": {"tortuosity": 0.04, "radius_scale": 1.00, "branch_prob": 0.90, "seed": 101},
    "STARE": {"tortuosity": 0.07, "radius_scale": 0.92, "branch_prob": 0.85, "seed": 202},
    "CHASE_DB1": {"tortuosity": 0.06, "radius_scale": 1.08, "branch_prob": 0.88, "seed": 303},
    "HRF": {"tortuosity": 0.05, "radius_scale": 1.15, "branch_prob": 0.92, "seed": 404},
    "FIVES_Normal": {"tortuosity": 0.03, "radius_scale": 1.02, "branch_prob": 0.90, "seed": 501},
    "FIVES_DR": {"tortuosity": 0.11, "radius_scale": 0.80, "branch_prob": 0.78, "seed": 502},
    "FIVES_AMD": {"tortuosity": 0.09, "radius_scale": 0.86, "branch_prob": 0.82, "seed": 503},
    "FIVES_Glaucoma": {"tortuosity": 0.08, "radius_scale": 0.76, "branch_prob": 0.75, "seed": 504},
    "RAVIR": {"tortuosity": 0.05, "radius_scale": 0.96, "branch_prob": 0.88, "seed": 606},
}


def build_synthetic_retinal_graph(cohort: str = "DRIVE", domain_um: float = 1000.0) -> nx.DiGraph:
    """Procedural Murray's-law retinal capillary tree calibrated to cohort topology traits."""
    spec = COHORT_SPECS.get(cohort, COHORT_SPECS["DRIVE"])
    rng = np.random.default_rng(int(spec["seed"]))
    tort = spec["tortuosity"]
    rscale = spec["radius_scale"]

    G = nx.DiGraph(cohort=cohort, source_type="synthetic_fallback")
    nid = 0

    def add_node(x: float, y: float, kind: str = "internal") -> int:
        nonlocal nid
        G.add_node(nid, x=float(np.clip(x, 0.03, 0.97)), y=float(np.clip(y, 0.05, 0.95)), kind=kind)
        nid += 1
        return nid - 1

    root = add_node(0.06, 0.50, kind="inlet")

    def grow(parent: int, angle: float, length: float, radius_um: float, depth: int) -> None:
        px, py = G.nodes[parent]["x"], G.nodes[parent]["y"]
        jitter = float(rng.uniform(-tort, tort))
        nx_ = px + length * math.cos(angle + jitter)
        ny_ = py + length * math.sin(angle + jitter)
        kind = "outlet" if depth == 0 else "internal"
        child = add_node(nx_, ny_, kind=kind)
        seg_len_m = max(1e-5, math.hypot(G.nodes[child]["x"] - px, G.nodes[child]["y"] - py) * domain_um * 1e-6)
        G.add_edge(parent, child, length_m=seg_len_m, radius_um=radius_um, depth=depth)
        if depth > 0:
            r1, r2 = murray_daughter_radius(radius_um, float(rng.uniform(0.42, 0.58)))
            spread = 0.36 + 0.14 * depth * 0.35 + float(rng.uniform(-0.08, 0.08))
            grow(child, angle + spread, length * 0.80, r1, depth - 1)
            if rng.random() < spec["branch_prob"] or depth >= 2:
                grow(child, angle - spread, length * 0.80, r2, depth - 1)

    grow(root, 0.0, 0.20, 22.0 * rscale, depth=3)
    solve_poiseuille_network(G)
    return G


def mask_to_retinal_graph(binary_mask: np.ndarray, domain_um: float = 1000.0) -> tuple[nx.DiGraph, np.ndarray, np.ndarray]:
    """Convert a binary retinal vessel mask directly into skeleton + radius map + Poiseuille graph."""
    mask = np.asarray(binary_mask > 0, dtype=bool)
    dist_map = distance_transform_edt(mask)
    skel = skeletonize(mask)
    ys, xs = np.nonzero(skel)
    h, w = mask.shape
    if len(xs) < 4:
        return build_synthetic_retinal_graph("DRIVE", domain_um), skel, dist_map
    # Build simplified graph from skeleton pixels sampled around endpoints/junctions
    G = nx.DiGraph(cohort="DRIVE_MASK", source_type="manual_mask")
    # Subsample evenly across x to create a lightweight connected DAG proxy for fast RL
    order = np.argsort(xs)
    step = max(1, len(order) // 18)
    idx_sel = order[::step]
    prev_nodes: list[int] = []
    for k, idx in enumerate(idx_sel):
        nx_ = float(xs[idx]) / max(w - 1, 1)
        ny_ = float(ys[idx]) / max(h - 1, 1)
        r_um = max(4.0, float(dist_map[ys[idx], xs[idx]]) * (domain_um / max(w, 1)))
        G.add_node(k, x=nx_, y=ny_, kind="inlet" if k == 0 else ("outlet" if k == len(idx_sel) - 1 else "internal"))
        if prev_nodes:
            # Connect to nearest earlier node in x
            p = min(prev_nodes[-4:], key=lambda pid: math.hypot(G.nodes[pid]["x"] - nx_, G.nodes[pid]["y"] - ny_))
            len_m = max(1e-5, math.hypot(G.nodes[p]["x"] - nx_, G.nodes[p]["y"] - ny_) * domain_um * 1e-6)
            G.add_edge(p, k, length_m=len_m, radius_um=r_um)
        prev_nodes.append(k)
    solve_poiseuille_network(G)
    return G, skel, dist_map


def synthetic_fundus_and_mask(shape: tuple[int, int] = (192, 192), cohort: str = "DRIVE") -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic fundus image + ground-truth binary mask for offline 4-panel viz."""
    G = build_synthetic_retinal_graph(cohort)
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    nx_ = xx / max(w - 1, 1)
    ny_ = yy / max(h - 1, 1)
    mask = np.zeros((h, w), dtype=np.uint8)
    for u, v, d in G.edges(data=True):
        x0, y0 = G.nodes[u]["x"], G.nodes[u]["y"]
        x1, y1 = G.nodes[v]["x"], G.nodes[v]["y"]
        dx, dy = x1 - x0, y1 - y0
        l2 = dx * dx + dy * dy + 1e-12
        t = np.clip(((nx_ - x0) * dx + (ny_ - y0) * dy) / l2, 0.0, 1.0)
        dist = np.hypot(nx_ - (x0 + t * dx), ny_ - (y0 + t * dy))
        rad = max(0.008, d["radius_um"] / 700.0)
        mask[dist <= rad] = 1
    # Fundus background (warm retinal illumination gradient with darkened vessel contrast)
    radial = np.clip(1.0 - 0.85 * ((nx_ - 0.5) ** 2 + (ny_ - 0.5) ** 2) * 2.2, 0.08, 1.0)
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[..., 0] = 0.78 * radial
    rgb[..., 1] = 0.34 * radial
    rgb[..., 2] = 0.16 * radial
    # Optic disc glow on left inlet
    disc = np.exp(-((nx_ - 0.08) ** 2 + (ny_ - 0.50) ** 2) / 0.006)
    rgb += disc[..., None] * np.array([0.22, 0.25, 0.14], dtype=np.float32)
    rgb[mask > 0] *= np.array([0.45, 0.30, 0.28], dtype=np.float32)
    return np.clip(rgb, 0.0, 1.0), mask


def solve_poiseuille_network(G: nx.DiGraph, p_in: float = 400.0, p_out: float = 0.0) -> None:
    """Solve nodal pressures using Kirchhoff conductance G_ij = 1 / R_ij."""
    nodes = list(G.nodes())
    if len(nodes) < 2:
        return
    idx_map = {n: i for i, n in enumerate(nodes)}
    inlets = [n for n, d in G.nodes(data=True) if G.in_degree(n) == 0 or d.get("kind") == "inlet"]
    outlets = [n for n, d in G.nodes(data=True) if G.out_degree(n) == 0 or d.get("kind") == "outlet"]
    fixed: dict[int, float] = {}
    for n in inlets:
        fixed[n] = p_in
    for n in outlets:
        if n not in fixed:
            fixed[n] = p_out

    for u, v, d in G.edges(data=True):
        R = poiseuille_resistance(d["length_m"], d["radius_um"] * 1e-6)
        d["resistance"] = R
        d["conductance"] = 1.0 / max(R, 1e-30)

    n_tot = len(nodes)
    A = np.zeros((n_tot, n_tot), dtype=np.float64)
    b = np.zeros(n_tot, dtype=np.float64)
    for n in nodes:
        i = idx_map[n]
        if n in fixed:
            A[i, i] = 1.0
            b[i] = fixed[n]
        else:
            diag = 0.0
            for nbr in set(G.successors(n)).union(G.predecessors(n)):
                if G.has_edge(n, nbr):
                    g = G.edges[n, nbr]["conductance"]
                else:
                    g = G.edges[nbr, n]["conductance"]
                A[i, idx_map[nbr]] -= g
                diag += g
            A[i, i] = max(diag, 1e-30)
    pressures = np.linalg.lstsq(A, b, rcond=None)[0]
    for n, p in zip(nodes, pressures):
        G.nodes[n]["pressure_Pa"] = float(p)
    for u, v, d in G.edges(data=True):
        dp = max(1e-6, G.nodes[u]["pressure_Pa"] - G.nodes[v]["pressure_Pa"])
        Q = dp / max(d["resistance"], 1e-30)
        area = math.pi * ((d["radius_um"] * 1e-6) ** 2)
        d["flow_m3_s"] = Q
        d["velocity_m_s"] = Q / max(area, 1e-18)
        d["wall_shear_Pa"] = wall_shear_stress(Q, d["radius_um"] * 1e-6)


class RetinalFlowField:
    """Continuous 2D velocity field interpolated from a solved Poiseuille retinal graph."""

    def __init__(self, cohort: str = "DRIVE", cardiac_period_s: float = 0.85, pulsatility: float = 0.35) -> None:
        self.cohort = cohort
        self.graph = build_synthetic_retinal_graph(cohort)
        self.period = float(cardiac_period_s)
        self.pulsatility = float(pulsatility)
        self.x_bounds = (0.0, 1.0)
        self.y_bounds = (0.0, 1.0)
        self._segs = []
        max_v = 1e-6
        for u, v, d in self.graph.edges(data=True):
            p0 = np.array([self.graph.nodes[u]["x"], self.graph.nodes[u]["y"]], dtype=np.float64)
            p1 = np.array([self.graph.nodes[v]["x"], self.graph.nodes[v]["y"]], dtype=np.float64)
            vec = p1 - p0
            L = max(float(np.linalg.norm(vec)), 1e-6)
            tdir = vec / L
            max_v = max(max_v, d["velocity_m_s"])
            self._segs.append((p0, p1, vec, L * L, tdir, max(0.018, d["radius_um"] / 520.0), d["velocity_m_s"]))
        self._max_v = max_v

    def velocity(self, xy: np.ndarray, t: float) -> np.ndarray:
        arr = np.asarray(xy, dtype=np.float64)
        orig_shape = arr.shape
        pts = arr.reshape(-1, 2)
        pulse = 1.0 + self.pulsatility * math.sin(2.0 * math.pi * t / self.period)
        out = np.zeros_like(pts)
        for p0, _, vec, l2, tdir, rad, v_raw in self._segs:
            rel = pts - p0
            s = np.clip((rel[:, 0] * vec[0] + rel[:, 1] * vec[1]) / l2, 0.0, 1.0)
            proj = p0 + s[:, None] * vec
            dist = np.linalg.norm(pts - proj, axis=1)
            mask = dist <= rad * 1.4
            if np.any(mask):
                eta = np.clip(dist[mask] / (rad * 1.4), 0.0, 1.0)
                parabolic = 1.0 - eta**2
                speed = 0.65 * (v_raw / self._max_v) * pulse * parabolic
                out[mask] += speed[:, None] * tdir
        return out.reshape(orig_shape)

    def outlets(self) -> list[np.ndarray]:
        return [
            np.array([d["x"], d["y"]], dtype=np.float64)
            for n, d in self.graph.nodes(data=True)
            if self.graph.out_degree(n) == 0
        ]

    def dimensionless(self) -> dict[str, object]:
        return compute_dimensionless_numbers(
            env_name=f"retinal_{self.cohort}",
            length_scale_m=44.0e-6,
            velocity_scale_m_s=max(self._max_v, 1e-4),
            cardiac_period_s=self.period,
            notes=f"{self.cohort} Poiseuille retinal capillary graph (2D projection w/ parabolic profile)",
        ).as_dict()


class RetinalGraphEnv(gym.Env):
    """Gymnasium navigation environment over retinal capillary graphs (zero-shot cohort eval)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        cohort: str = "DRIVE",
        obs_mode: str = "ftle_oracle",
        rbc_noise_scale: float = 1.0,
        energy_weight: float = 0.35,
        pns_weight: float = 0.50,
        constant_throttle: float | None = None,
        dt: float = 0.04,
        max_steps: int = 180,
        swim_speed_max: float = 0.42,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.flow = RetinalFlowField(cohort=cohort)
        self.cohort = cohort
        self.obs_mode = obs_mode
        self.energy_weight = float(energy_weight)
        self.pns_weight = float(pns_weight)
        self.dt = float(dt)
        self.max_steps = int(max_steps)
        outs = self.flow.outlets()
        # Pick upper-half distal lesion target
        self.goal_xy = max(outs, key=lambda p: p[0] + 0.5 * p[1])
        self.start_xy = np.array([0.06, 0.50], dtype=np.float64)
        self.goal_radius = 0.085
        self.noise = RBCNoiseModel(base_std=0.012, scale=rbc_noise_scale)
        self.actuator = ABFActuator(max_swim_speed=swim_speed_max, constant_throttle=constant_throttle)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(12,), dtype=np.float32)
        self._pos = self.start_xy.copy()
        self._t = 0.0
        self._step_count = 0
        self._prev_dist = 0.0
        self._rng = np.random.default_rng(seed)

    def _get_obs(self) -> np.ndarray:
        rel = self.goal_xy - self._pos
        dist = float(np.linalg.norm(rel))
        bearing = rel / max(dist, 1e-8)
        ph = 2.0 * math.pi * self._t / self.flow.period
        v = self.flow.velocity(self._pos, self._t)
        obs = np.zeros(12, dtype=np.float32)
        obs[0:2] = self._pos.astype(np.float32)
        obs[2:4] = bearing.astype(np.float32)
        obs[4] = np.float32(dist / 1.4)
        obs[5] = np.float32(math.sin(ph))
        obs[6] = np.float32(math.cos(ph))
        if self.obs_mode in ("eulerian_v", "local_ile", "ftle_prescan", "ftle_oracle", "phase_space"):
            obs[7:9] = np.clip(v * 2.0, -3.0, 3.0).astype(np.float32)
        if self.obs_mode in ("local_ile", "ftle_prescan", "ftle_oracle", "phase_space"):
            obs[9] = np.float32(np.linalg.norm(v))
        if self.obs_mode in ("ftle_prescan", "ftle_oracle", "phase_space"):
            obs[10] = np.float32(math.sin(ph) * 0.5 + 0.5)
        if self.obs_mode in ("ftle_oracle", "phase_space"):
            obs[11] = np.float32(dist)
        return np.clip(obs, -10.0, 10.0)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._pos = self.start_xy + self._rng.uniform(-0.015, 0.015, size=2)
        self._t = float(self._rng.uniform(0.0, self.flow.period))
        self._step_count = 0
        self._prev_dist = float(np.linalg.norm(self.goal_xy - self._pos))
        self.actuator.reset()
        return self._get_obs(), {"distance": self._prev_dist, "cohort": self.cohort}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act_out = self.actuator.step(action, self.dt)
        v = self.flow.velocity(self._pos, self._t)
        kick = self.noise.sample(self._rng, self.dt)
        cand = self._pos + self.dt * (v + act_out.swim_velocity) + kick
        hit_wall = bool(cand[0] < 0.02 or cand[0] > 0.98 or cand[1] < 0.02 or cand[1] > 0.98)
        cand[0] = float(np.clip(cand[0], 0.02, 0.98))
        cand[1] = float(np.clip(cand[1], 0.02, 0.98))
        self._pos = cand
        self._t += self.dt
        self._step_count += 1
        dist = float(np.linalg.norm(self.goal_xy - self._pos))
        progress = self._prev_dist - dist
        self._prev_dist = dist
        arrived = dist <= self.goal_radius
        truncated = self._step_count >= self.max_steps
        pns_excess = max(0.0, act_out.peak_dbdt_T_s - self.actuator.pns_limit_T_s) / 20.0
        reward = (
            7.0 * progress
            - 0.04
            - self.energy_weight * act_out.joule_proxy
            - self.pns_weight * pns_excess
            - (0.12 if hit_wall else 0.0)
            + (25.0 if arrived else 0.0)
        )
        info = {
            "arrived": arrived,
            "distance": dist,
            "throttle": act_out.throttle,
            "field_mT": act_out.field_mT,
            "freq_hz": act_out.freq_hz,
            "peak_dbdt_T_s": act_out.peak_dbdt_T_s,
            "joule_proxy": act_out.joule_proxy,
            "ridge_dist": float(np.linalg.norm(v)),
            "cardiac_phase": (2.0 * math.pi * self._t / self.flow.period) % (2.0 * math.pi),
            "hit_wall": hit_wall,
            "stepped_out": act_out.stepped_out,
            "cohort": self.cohort,
            "t": self._t,
            "pos": self._pos.copy(),
        }
        return self._get_obs(), float(reward), bool(arrived), bool(truncated), info
