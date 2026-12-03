"""
frostdescent.physics
可插拔的介观结霜物理闭合模块（后端无关，支持用户自定义注册）：
  - conductivity.py: 有效导热系数（vrh, maxwell, emt, lee1994, linear）
  - diffusivity.py:  多孔有效水汽扩散系数（bruggeman, linear）
  - kinetics.py:     饱和水汽密度、Hertz-Knudsen / Simple 动力学与比表面积接口 a_iv
  - front.py:        前沿/界面激活掩码（hermes, hermes_surface, hayashi, constant）
  - boundary.py:     Chilton-Colburn 传质系数与顶空边界层热/质阻补偿（compensated / compensated_local / series）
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
