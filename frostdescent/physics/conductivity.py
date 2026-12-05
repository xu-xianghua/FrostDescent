"""
frostdescent.physics.conductivity
Effective thermal conductivity closures and pluggable registry for porous frost.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List

ConductivityFn = Callable[[Any, float, float, float, Any], Any]
_CONDUCTIVITY_REGISTRY: Dict[str, ConductivityFn] = {}


def register_conductivity_model(name: str, fn: ConductivityFn) -> None:
    """Register a custom effective thermal conductivity closure fn(phi, k_frost, k_gas, rho_frost, xp) -> k_eff."""
    _CONDUCTIVITY_REGISTRY[str(name).lower()] = fn


def list_conductivity_models() -> List[str]:
    return sorted(_CONDUCTIVITY_REGISTRY.keys())


def _k_linear(phi: Any, k_frost: float, k_gas: float, rho_frost: float, xp: Any) -> Any:
    return phi * k_frost + (1.0 - phi) * k_gas


def _k_maxwell(phi: Any, k_frost: float, k_gas: float, rho_frost: float, xp: Any) -> Any:
    num = k_frost + 2.0 * k_gas + 2.0 * phi * (k_frost - k_gas)
    den = k_frost + 2.0 * k_gas - phi * (k_frost - k_gas)
    return k_gas * num / xp.maximum(den, 1e-30)


def _k_emt(phi: Any, k_frost: float, k_gas: float, rho_frost: float, xp: Any) -> Any:
    b = (3.0 * phi - 1.0) * k_frost + (2.0 - 3.0 * phi) * k_gas
    disc = xp.maximum(b * b + 8.0 * k_frost * k_gas, 0.0)
    return 0.25 * (b + xp.sqrt(disc))


def _k_vrh(phi: Any, k_frost: float, k_gas: float, rho_frost: float, xp: Any) -> Any:
    k_par = phi * k_frost + (1.0 - phi) * k_gas
    k_ser = 1.0 / xp.maximum(phi / k_frost + (1.0 - phi) / k_gas, 1e-30)
    return 0.5 * (k_par + k_ser)


def _k_lee1994(phi: Any, k_frost: float, k_gas: float, rho_frost: float, xp: Any) -> Any:
    rho_local = phi * rho_frost
    k_lee = 0.132 + 3.13e-4 * rho_local + 1.6e-7 * (rho_local ** 2)
    return xp.where(phi > 1e-6, xp.clip(k_lee, k_gas, k_frost), k_gas)


register_conductivity_model("linear", _k_linear)
register_conductivity_model("maxwell", _k_maxwell)
register_conductivity_model("emt", _k_emt)
register_conductivity_model("vrh", _k_vrh)
register_conductivity_model("lee1994", _k_lee1994)


def compute_k_eff(
    phi: Any,
    mode: str,
    k_frost: float,
    k_gas: float,
    rho_frost: float,
    xp: Any,
) -> Any:
    key = str(mode).lower()
    if key not in _CONDUCTIVITY_REGISTRY:
        raise ValueError(
            f"Unsupported conductivity model '{mode}'. Available: {list_conductivity_models()}"
        )
    phi_c = xp.clip(phi, 0.0, 1.0)
    return _CONDUCTIVITY_REGISTRY[key](phi_c, k_frost, k_gas, rho_frost, xp)
