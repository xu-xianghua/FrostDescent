"""
frostdescent.physics
Pluggable mesoscale frost-growth physics closures (backend-agnostic, extensible via registries):
  - conductivity.py: Effective thermal conductivity (vrh, maxwell, emt, lee1994, linear)
  - diffusivity.py:  Effective porous vapor diffusivity (bruggeman, linear)
  - kinetics.py:     Saturation vapor density, Hertz-Knudsen / simple kinetics, and specific surface area a_iv
  - front.py:        Front/interface activation masks (hermes, hermes_surface, hayashi, constant)
  - boundary.py:     Chilton-Colburn mass transfer and headspace resistance compensation (compensated / compensated_local / series)
"""

from .boundary import (
    chilton_colburn_h_mass,
    compute_headspace_state,
    compute_top_heat_params,
    compute_top_vapor_params,
)
from .conductivity import compute_k_eff, list_conductivity_models, register_conductivity_model
from .diffusivity import compute_D_eff, list_diffusivity_models, register_diffusivity_model
from .front import compute_interface_mask
from .kinetics import (
    compute_phase_coeff,
    list_surface_area_models,
    register_surface_area_model,
    rho_v_sat_array,
    rho_v_sat_scalar,
)

__all__ = [
    "compute_k_eff",
    "register_conductivity_model",
    "list_conductivity_models",
    "compute_D_eff",
    "register_diffusivity_model",
    "list_diffusivity_models",
    "rho_v_sat_scalar",
    "rho_v_sat_array",
    "compute_phase_coeff",
    "register_surface_area_model",
    "list_surface_area_models",
    "compute_interface_mask",
    "chilton_colburn_h_mass",
    "compute_headspace_state",
    "compute_top_vapor_params",
    "compute_top_heat_params",
]
