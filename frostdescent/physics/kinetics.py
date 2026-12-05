"""
frostdescent.physics.kinetics
Saturation vapor density, Hertz-Knudsen / simple desublimation kinetics, and pluggable specific surface area a_iv.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import numpy as np

R_VAPOR = 8.314462618 / 18.015e-3  # J/(kg·K)

SurfaceAreaFn = Callable[[Any, float, Optional[float], Any], Any]
_SURFACE_AREA_REGISTRY: Dict[str, SurfaceAreaFn] = {}


def register_surface_area_model(name: str, fn: SurfaceAreaFn) -> None:
    """Register a custom specific interfacial area closure a_iv(phi, cell_vol, l_c, xp) -> m^-1."""
    _SURFACE_AREA_REGISTRY[str(name).lower()] = fn


def list_surface_area_models() -> List[str]:
    return sorted(_SURFACE_AREA_REGISTRY.keys())


def _a_iv_legacy_cell(phi: Any, cell_vol: float, l_c: Optional[float], xp: Any) -> Any:
    """Coarse-grained cell-scale specific area a_iv = V^{-1/3} (resolution-dependent)."""
    return float((cell_vol ** (2.0 / 3.0)) / cell_vol)


def _a_iv_fixed_length(phi: Any, cell_vol: float, l_c: Optional[float], xp: Any) -> Any:
    """Constant specific area a_iv = 1 / l_c based on a fixed mesoscale length l_c."""
    if l_c is None or l_c <= 0.0:
        raise ValueError("surface_area_model='fixed_length' requires positive characteristic_length l_c (m).")
    return float(1.0 / l_c)


register_surface_area_model("legacy_cell", _a_iv_legacy_cell)
register_surface_area_model("fixed_length", _a_iv_fixed_length)


def rho_v_sat_scalar(T: float, mode: str = "ice") -> float:
    """Saturation vapor density (scalar, kg/m^3).

    mode='ice' (default): ice-surface Magnus correlation (Alduchov & Eskridge, 1996) for T <= 0 C,
    liquid-water Magnus above 0 C.
    mode='water': liquid-water Magnus correlation (Alduchov & Eskridge, 1996; retained for legacy compatibility).
    """
    Tc = T - 273.15
    if str(mode).lower() == "ice" and Tc <= 0.0:
        P_sat = 611.21 * np.exp(22.587 * Tc / (Tc + 273.86))
    else:
        P_sat = 610.94 * np.exp(17.625 * Tc / (Tc + 243.04))
    return float(P_sat * 18.015e-3 / (8.314 * T))


def rho_v_sat_array(T: Any, xp: Any, mode: str = "ice") -> Any:
    """Saturation vapor density (array, kg/m^3).

    mode='ice' (default): ice-surface Magnus correlation (Alduchov & Eskridge, 1996) for T <= 0 C.
    mode='water': liquid-water Magnus correlation (retained for legacy compatibility).
    """
    Tc = T - 273.15
    P_water = 610.94 * xp.exp(17.625 * Tc / (Tc + 243.04))
    if str(mode).lower() == "ice":
        P_ice = 611.21 * xp.exp(22.587 * Tc / (Tc + 273.86))
        P_sat = xp.where(Tc <= 0.0, P_ice, P_water)
    else:
        P_sat = P_water
    return P_sat * (18.015e-3 / 8.314) / xp.maximum(T, 1e-12)


def compute_phase_coeff(
    T: Any,
    phi: Any,
    phase_model: str,
    accommodation_coeff: float,
    kappa: float,
    cell_vol: float,
    surface_area_model: str,
    characteristic_length: Optional[float],
    xp: Any,
) -> Any:
    """Compute volumetric linearized phase-change coefficient c_i (s^-1): m_dot''' = c_i * (rho_v - rho_sat)."""
    key_a = str(surface_area_model).lower()
    if key_a not in _SURFACE_AREA_REGISTRY:
        raise ValueError(
            f"Unsupported surface_area_model '{surface_area_model}'. Available: {list_surface_area_models()}"
        )
    a_iv = _SURFACE_AREA_REGISTRY[key_a](phi, cell_vol, characteristic_length, xp)

    key_p = str(phase_model).lower()
    if key_p == "hertz_knudsen":
        thermal_factor = xp.sqrt(R_VAPOR * xp.maximum(T, 1e-12) / (2.0 * np.pi))
        return accommodation_coeff * thermal_factor * a_iv
    if key_p == "simple":
        if np.ndim(a_iv) == 0:
            return xp.full_like(T, kappa * float(a_iv))
        return kappa * a_iv
    raise ValueError(f"Unsupported phase_model '{phase_model}'. Expected 'hertz_knudsen' or 'simple'.")
