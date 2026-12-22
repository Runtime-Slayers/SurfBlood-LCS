"""Helical ABF actuator dynamics: variable throttle, step-out cap, lag, and dB/dt metrics."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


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
    """Maps normalized RL control action a in [-1, 1]^2 to physical helical ABF propulsion.

    Variable throttle u = min(1, ||a||) scales BOTH magnetic amplitude B and rotation frequency f:
        B = u * B_max,  f = min(u * f_max, f_stepout)
    so continuous coasting reduces both Joule heating (~B^2) and peak dB/dt (= 2*pi*f*B).
    """

    def __init__(
        self,
        max_swim_speed: float = 0.22,
        B_max_mT: float = 4.0,
        f_max_hz: float = 1000.0,
        f_stepout_hz: float = 1200.0,
        actuator_lag_steps: int = 0,
        constant_throttle: float | None = None,
        quantization_levels: int = 0,
        pns_limit_T_s: float = 20.0,
    ) -> None:
        self.max_swim_speed = float(max_swim_speed)
        self.B_max_mT = float(B_max_mT)
        self.f_max_hz = float(f_max_hz)
        self.f_stepout_hz = float(f_stepout_hz)
        self.actuator_lag_steps = max(0, int(actuator_lag_steps))
        self.constant_throttle = constant_throttle
        self.quantization_levels = int(quantization_levels)
        self.pns_limit_T_s = float(pns_limit_T_s)
        self._buffer: deque[np.ndarray] = deque()
        self.reset()

    def reset(self) -> None:
        self._buffer.clear()
        for _ in range(self.actuator_lag_steps):
            self._buffer.append(np.zeros(2, dtype=np.float64))

    def _quantize(self, a: np.ndarray) -> np.ndarray:
        if self.quantization_levels <= 1:
            return a
        lv = float(self.quantization_levels)
        return np.round(a * lv) / lv

    def step(self, raw_action: np.ndarray, dt: float) -> ABFStepOutput:
        a = np.asarray(raw_action, dtype=np.float64).reshape(2)
        a = np.clip(a, -1.0, 1.0)
        a = self._quantize(a)

        if self.actuator_lag_steps > 0:
            self._buffer.append(a)
            cmd = self._buffer.popleft()
        else:
            cmd = a

        mag = float(np.hypot(cmd[0], cmd[1]))
        if self.constant_throttle is not None:
            u = float(self.constant_throttle)
            direction = cmd / mag if mag > 1e-8 else np.array([1.0, 0.0], dtype=np.float64)
        else:
            u = min(1.0, mag)
            direction = cmd / mag if mag > 1e-8 else np.zeros(2, dtype=np.float64)

        field_mT = u * self.B_max_mT
        req_freq = u * self.f_max_hz
        stepped_out = req_freq > self.f_stepout_hz
        freq_hz = min(req_freq, self.f_stepout_hz)
        # Beyond step-out, synchronous swimming speed collapses sharply
        eff_ratio = (freq_hz / self.f_max_hz) * (0.25 if stepped_out else 1.0)
        swim_vel = direction * (self.max_swim_speed * eff_ratio)

        peak_dbdt = 2.0 * math.pi * freq_hz * (field_mT * 1e-3)
        # Joule proxy integral B^2 dt normalized in (mT)^2 * s
        joule_proxy = (field_mT**2) * dt

        return ABFStepOutput(
            swim_velocity=swim_vel,
            throttle=u,
            field_mT=field_mT,
            freq_hz=freq_hz,
            peak_dbdt_T_s=peak_dbdt,
            joule_proxy=joule_proxy,
            stepped_out=stepped_out,
        )
