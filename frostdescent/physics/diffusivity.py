"""
frostdescent.physics.diffusivity
Effective vapor diffusivity closures and pluggable registry for porous frost.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List

DiffusivityFn = Callable[[Any, float, float, Any], Any]
_DIFFUSIVITY_REGISTRY: Dict[str, DiffusivityFn] = {}


def register_diffusivity_model(name: str, fn: DiffusivityFn) -> None:
    """Register a custom effective vapor diffusivity closure fn(phi, D_v, D_frost_ratio, xp) -> D_eff."""
    _DIFFUSIVITY_REGISTRY[str(name).lower()] = fn


def list_diffusivity_models() -> List[str]:
    return sorted(_DIFFUSIVITY_REGISTRY.keys())


def _d_bruggeman(phi: Any, D_v: float, D_frost_ratio: float, xp: Any) -> Any:
    eps_por = xp.maximum(1.0 - phi, 0.0)
    return D_v * xp.maximum(eps_por ** 1.5, 1e-4)


def _d_linear(phi: Any, D_v: float, D_frost_ratio: float, xp: Any) -> Any:
    D_frost = D_v * D_frost_ratio
    return phi * D_frost + (1.0 - phi) * D_v


register_diffusivity_model("bruggeman", _d_bruggeman)
register_diffusivity_model("linear", _d_linear)


def compute_D_eff(
    phi: Any,
    mode: str,
    D_v: float,
    D_frost_ratio: float,
    xp: Any,
) -> Any:
    key = str(mode).lower()
    if key not in _DIFFUSIVITY_REGISTRY:
        raise ValueError(
            f"Unsupported diffusivity model '{mode}'. Available: {list_diffusivity_models()}"
        )
    phi_c = xp.clip(phi, 0.0, 1.0)
    return _DIFFUSIVITY_REGISTRY[key](phi_c, D_v, D_frost_ratio, xp)
