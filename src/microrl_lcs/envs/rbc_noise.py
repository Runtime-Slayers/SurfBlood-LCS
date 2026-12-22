"""Calibrated stochastic red-blood-cell (RBC) perturbation model (0x-30x scale)."""

from __future__ import annotations

import numpy as np


class RBCNoiseModel:
    """Combines diffusive Brownian/RBC jitter with heavy-tailed collision impulses.

    Note: exact Mirheo DPD calibration constants from arXiv:2404.02171v2 are marked
    TODO_VERIFY_FROM_PDF in configs/abf_base.yaml.
    """

    def __init__(
        self,
        base_std: float = 0.015,
        impulse_prob: float = 0.04,
        impulse_df: float = 3.0,
        scale: float = 1.0,
    ) -> None:
        self.base_std = float(base_std)
        self.impulse_prob = float(impulse_prob)
        self.impulse_df = float(impulse_df)
        self.scale = float(scale)

    def sample(self, rng: np.random.Generator, dt: float, shape: tuple[int, ...] = (2,)) -> np.ndarray:
        if self.scale <= 0.0:
            return np.zeros(shape, dtype=np.float64)
        sigma = self.base_std * self.scale * np.sqrt(max(dt, 1e-9))
        gauss = rng.normal(0.0, sigma, size=shape)
        if self.impulse_prob > 0.0 and rng.random() < self.impulse_prob:
            # Heavy-tailed Student-t collision kick clipped for numerical stability
            kick = np.clip(rng.standard_t(self.impulse_df, size=shape), -5.0, 5.0)
            gauss = gauss + kick * sigma * 1.4
        return gauss

    def sample_batch(self, rng: np.random.Generator, n: int, dt: float) -> np.ndarray:
        if self.scale <= 0.0:
            return np.zeros((n, 2), dtype=np.float64)
        sigma = self.base_std * self.scale * np.sqrt(max(dt, 1e-9))
        out = rng.normal(0.0, sigma, size=(n, 2))
        mask = rng.random(n) < self.impulse_prob
        if np.any(mask):
            kicks = np.clip(rng.standard_t(self.impulse_df, size=(int(np.sum(mask)), 2)), -5.0, 5.0)
            out[mask] += kicks * sigma * 1.4
        return out
