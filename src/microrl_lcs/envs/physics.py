"""SI fluid mechanics constants and dimensionless numbers (Shadden & Taylor 2008, PMC3886852)."""

from __future__ import annotations

import math
from dataclasses import dataclass

RHO_BLOOD = 1060.0        # kg/m^3 (1.06 g/cm^3)
MU_BLOOD = 0.004          # Pa*s (0.04 g/(cm*s))
NU_BLOOD = MU_BLOOD / RHO_BLOOD  # ~3.7736e-6 m^2/s


@dataclass
class DimensionlessNumbers:
    env_name: str
    length_scale_m: float
    velocity_scale_m_s: float
    frequency_hz: float
    Re: float
    Wo: float
    St: float
    Pe: float
    hematocrit: float = 0.45
    wall_model: str = "rigid"
    rheology_model: str = "newtonian"
    notes: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "env_name": self.env_name,
            "L_m": self.length_scale_m,
            "U_m_s": self.velocity_scale_m_s,
            "f_hz": self.frequency_hz,
            "Re": round(self.Re, 6),
            "Wo": round(self.Wo, 6),
            "St": round(self.St, 8),
            "Pe": round(self.Pe, 2),
            "hematocrit": self.hematocrit,
            "wall_model": self.wall_model,
            "rheology_model": self.rheology_model,
            "notes": self.notes,
        }


def compute_dimensionless_numbers(
    env_name: str,
    length_scale_m: float,
    velocity_scale_m_s: float,
    cardiac_period_s: float,
    particle_radius_m: float = 1.5e-6,
    particle_density_kg_m3: float = 2000.0,
    diffusivity_m2_s: float = 1.0e-11,
    rho: float = RHO_BLOOD,
    mu: float = MU_BLOOD,
    notes: str = "",
) -> DimensionlessNumbers:
    """Compute Re, Wo, St, and Pe explicitly (note PMC3886852 omits Re & Wo)."""
    nu = mu / rho
    omega = 2.0 * math.pi / max(cardiac_period_s, 1e-9)
    radius_m = 0.5 * length_scale_m
    Re = rho * abs(velocity_scale_m_s) * length_scale_m / max(mu, 1e-12)
    Wo = radius_m * math.sqrt(omega / max(nu, 1e-12))
    tau_p = (2.0 / 9.0) * particle_density_kg_m3 * (particle_radius_m**2) / max(mu, 1e-12)
    tau_f = length_scale_m / max(abs(velocity_scale_m_s), 1e-12)
    St = tau_p / tau_f
    Pe = abs(velocity_scale_m_s) * length_scale_m / max(diffusivity_m2_s, 1e-18)
    return DimensionlessNumbers(
        env_name=env_name,
        length_scale_m=length_scale_m,
        velocity_scale_m_s=velocity_scale_m_s,
        frequency_hz=1.0 / max(cardiac_period_s, 1e-9),
        Re=Re,
        Wo=Wo,
        St=St,
        Pe=Pe,
        notes=notes,
    )


def murray_daughter_radius(parent_radius: float, split_fraction: float = 0.5) -> tuple[float, float]:
    """Murray's law: r0^3 = r1^3 + r2^3."""
    f = min(max(split_fraction, 0.05), 0.95)
    r1 = parent_radius * (f ** (1.0 / 3.0))
    r2 = parent_radius * ((1.0 - f) ** (1.0 / 3.0))
    return r1, r2


def poiseuille_resistance(length_m: float, radius_m: float, mu: float = MU_BLOOD) -> float:
    """Hydraulic resistance R = 8 * mu * L / (pi * r^4)."""
    r = max(radius_m, 1e-7)
    return 8.0 * mu * max(length_m, 1e-7) / (math.pi * r**4)


def wall_shear_stress(flow_rate_m3_s: float, radius_m: float, mu: float = MU_BLOOD) -> float:
    """Poiseuille wall shear stress tau_w = 4 * mu * |Q| / (pi * r^3)."""
    r = max(radius_m, 1e-7)
    return 4.0 * mu * abs(flow_rate_m3_s) / (math.pi * r**3)


def fahraeus_lindqvist_apparent_mu(radius_um: float, mu_plasma: float = 0.0012, hct: float = 0.45) -> float:
    """Pries empirical viscosity sensitivity note for microvessels (<300 um)."""
    d = max(radius_um * 2.0, 4.0)
    mu_045 = 6.0 * math.exp(-0.085 * d) + 3.2 - 2.44 * math.exp(-0.06 * (d**0.645))
    c = (0.8 + math.exp(-0.075 * d)) * (-1.0 + 1.0 / (1.0 + 1e-11 * (d**12))) + 1.0 / (1.0 + 1e-11 * (d**12))
    rel = 1.0 + (mu_045 - 1.0) * (((1.0 - hct) ** c - 1.0) / ((1.0 - 0.45) ** c - 1.0))
    return max(mu_plasma * rel, mu_plasma)
