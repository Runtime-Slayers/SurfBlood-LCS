"""EM safety & Magpylib exports."""

from .safety_and_coils import (
    FDA_HEAD_SAR_W_KG,
    FDA_STATIC_ADULT_T,
    FDA_STATIC_NEONATE_T,
    FDA_WB_SAR_W_KG,
    ICNIRP_LOCAL_TEMP_LIMIT_C,
    LEGACY_NORMAL_DBDT_T_S,
    compute_dbdt_audit,
    hyperbolic_normal_mode_limit,
    simulate_helmholtz_octomag_magpylib,
)

__all__ = [
    "FDA_HEAD_SAR_W_KG",
    "FDA_STATIC_ADULT_T",
    "FDA_STATIC_NEONATE_T",
    "FDA_WB_SAR_W_KG",
    "ICNIRP_LOCAL_TEMP_LIMIT_C",
    "LEGACY_NORMAL_DBDT_T_S",
    "compute_dbdt_audit",
    "hyperbolic_normal_mode_limit",
    "simulate_helmholtz_octomag_magpylib",
]
