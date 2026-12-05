"""
frostdescent.physics.boundary
Reduced-order external boundary-layer heat/mass resistance model:
  - Chilton-Colburn analogy for convective mass transfer h_mass
  - boundary_resistance_mode:
      * 'compensated'       (default: global headspace z > h_max compensation)
      * 'compensated_local' (column-wise local headspace z > h_local(x, y) compensation)
      * 'series'            (uncompensated Robin boundary in series with full headspace)
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

from ..backend import ArrayBackend
from ..grid import PrismaticGrid


def chilton_colburn_h_mass(
    h_conv: float,
    k_gas: float,
    rho_gas: float,
    cp_gas: float,
    D_v: float,
) -> float:
    """Compute convective mass-transfer coefficient h_mass (m/s) via the Chilton-Colburn analogy (Le^{2/3})."""
    alpha_air = k_gas / (rho_gas * cp_gas)
    lewis = alpha_air / max(D_v, 1e-12)
    return float(h_conv / (rho_gas * cp_gas * (lewis ** (2.0 / 3.0))))


def compute_headspace_state(
    phi: Any,
    mode: str,
    grid: PrismaticGrid,
    backend: ArrayBackend,
    eps: float = 1e-6,
) -> Tuple[Any, Optional[Any]]:
    """Return (l_gap, headspace_mask).

    - 'compensated':       scalar l_gap = max(Lz - h_max, 0.5*dz), headspace_mask for z > h_max
    - 'compensated_local': 2D array l_gap(ny, nx) = max(Lz - h_local(x, y), 0.5*dz),
                           headspace_mask for z > h_local(x, y)
    - 'series':            l_gap = Lz, headspace_mask = None
    """
    xp = backend.xp
    key = str(mode).lower()
    if key == "series":
        return grid.lz, None

    mask = phi >= 0.02
    any_f = xp.any(mask, axis=0)
    if key == "compensated":
        if not bool(xp.any(any_f).item()):
            h_top = 0.0
        else:
            rev_idx = xp.argmax(mask[::-1, :, :], axis=0)
            top_iz = grid.nz - 1 - rev_idx
            h_map_m = xp.where(any_f, (top_iz + 1) * grid.dz, 0.0)
            h_top = float(xp.max(h_map_m).item())
        l_gap = max(grid.lz - h_top, 0.5 * grid.dz)
        headspace_mask = (grid.z_centers[:, None, None] > h_top) & (phi <= eps)
        return l_gap, headspace_mask

    if key == "compensated_local":
        rev_idx = xp.argmax(mask[::-1, :, :], axis=0)
        top_iz = grid.nz - 1 - rev_idx
        h_local = xp.where(any_f, (top_iz + 1) * grid.dz, 0.0)
        l_gap_2d = xp.maximum(grid.lz - h_local, 0.5 * grid.dz)
        headspace_mask = (grid.z_centers[:, None, None] > h_local[None, :, :]) & (phi <= eps)
        return l_gap_2d, headspace_mask

    raise ValueError(
        f"Unsupported boundary_resistance_mode '{mode}'. "
        "Expected 'compensated', 'compensated_local', or 'series'."
    )


def compute_top_vapor_params(
    D_cell: Any,
    l_gap: Any,
    headspace_mask: Optional[Any],
    mode: str,
    top_vapor_bc: str,
    h_mass: float,
    D_v: float,
    grid: PrismaticGrid,
    backend: ArrayBackend,
) -> Tuple[Any, Any]:
    """Apply headspace vapor-diffusion compensation and return updated (D_cell, K_top_d)."""
    xp = backend.xp
    key = str(mode).lower()

    if key == "compensated" and top_vapor_bc == "robin" and h_mass > 0.0:
        r_air_d = 1.0 / h_mass
        r_gas_d = float(l_gap) / D_v
        if r_gas_d >= r_air_d:
            D_head = h_mass * float(l_gap)
            D_cell = xp.where(headspace_mask, D_head, D_cell)
            K_top_d = grid.gz_bnd * D_cell[-1, :, :]
        else:
            h_mass_top_eff = 1.0 / max(r_air_d - r_gas_d, 1e-12)
            K_diff_top = grid.gz_bnd * D_cell[-1, :, :]
            K_mass_top = h_mass_top_eff * grid.az
            K_top_d = (K_diff_top * K_mass_top) / xp.maximum(K_diff_top + K_mass_top, 1e-30)
        return D_cell, K_top_d

    if key == "compensated_local" and top_vapor_bc == "robin" and h_mass > 0.0:
        r_air_d = 1.0 / h_mass
        r_gas_d = l_gap / D_v  # 2D (ny, nx)
        use_dir = r_gas_d >= r_air_d
        D_head_3d = (h_mass * l_gap)[None, :, :]
        D_cell = xp.where(headspace_mask & use_dir[None, :, :], D_head_3d, D_cell)
        K_diff_top = grid.gz_bnd * D_cell[-1, :, :]
        h_mass_top_eff = 1.0 / xp.maximum(r_air_d - r_gas_d, 1e-12)
        K_mass_top = h_mass_top_eff * grid.az
        K_robin = (K_diff_top * K_mass_top) / xp.maximum(K_diff_top + K_mass_top, 1e-30)
        K_top_d = xp.where(use_dir, K_diff_top, K_robin)
        return D_cell, K_top_d

    K_diff_top = grid.gz_bnd * D_cell[-1, :, :]
    if top_vapor_bc == "robin":
        K_mass_top = h_mass * grid.az
        K_top_d = (K_diff_top * K_mass_top) / xp.maximum(K_diff_top + K_mass_top, 1e-30)
    else:
        K_top_d = K_diff_top
    return D_cell, K_top_d


def compute_top_heat_params(
    k_cell: Any,
    l_gap: Any,
    headspace_mask: Optional[Any],
    mode: str,
    top_heat_bc: str,
    h_conv: float,
    k_gas: float,
    grid: PrismaticGrid,
    backend: ArrayBackend,
) -> Tuple[Any, Any]:
    """Apply headspace thermal-conduction compensation and return updated (k_cell, K_top_h)."""
    xp = backend.xp
    key = str(mode).lower()

    if key == "compensated" and top_heat_bc == "convection" and h_conv > 0.0:
        r_air_h = 1.0 / h_conv
        r_gas_h = float(l_gap) / k_gas
        if r_gas_h >= r_air_h:
            k_head = h_conv * float(l_gap)
            k_cell = xp.where(headspace_mask, k_head, k_cell)
            K_top_h = grid.gz_bnd * k_cell[-1, :, :]
        else:
            h_conv_top_eff = 1.0 / max(r_air_h - r_gas_h, 1e-12)
            K_cond_top = grid.gz_bnd * k_cell[-1, :, :]
            K_conv_top = h_conv_top_eff * grid.az
            K_top_h = (K_cond_top * K_conv_top) / xp.maximum(K_cond_top + K_conv_top, 1e-30)
        return k_cell, K_top_h

    if key == "compensated_local" and top_heat_bc == "convection" and h_conv > 0.0:
        r_air_h = 1.0 / h_conv
        r_gas_h = l_gap / k_gas  # 2D (ny, nx)
        use_dir = r_gas_h >= r_air_h
        k_head_3d = (h_conv * l_gap)[None, :, :]
        k_cell = xp.where(headspace_mask & use_dir[None, :, :], k_head_3d, k_cell)
        K_cond_top = grid.gz_bnd * k_cell[-1, :, :]
        h_conv_top_eff = 1.0 / xp.maximum(r_air_h - r_gas_h, 1e-12)
        K_conv_top = h_conv_top_eff * grid.az
        K_robin = (K_cond_top * K_conv_top) / xp.maximum(K_cond_top + K_conv_top, 1e-30)
        K_top_h = xp.where(use_dir, K_cond_top, K_robin)
        return k_cell, K_top_h

    K_cond_top = grid.gz_bnd * k_cell[-1, :, :]
    if top_heat_bc == "convection":
        K_conv_top = h_conv * grid.az
        K_top_h = (K_cond_top * K_conv_top) / xp.maximum(K_cond_top + K_conv_top, 1e-30)
    else:
        K_top_h = K_cond_top
    return k_cell, K_top_h
