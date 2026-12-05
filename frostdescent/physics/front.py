"""
frostdescent.physics.front
Mesoscale frost front/interface activation rules (hermes / hermes_surface / hayashi / constant)
and Hermes clamp-rate diagnostics.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..backend import ArrayBackend
from ..config import PhysicsConfig
from ..grid import PrismaticGrid


def compute_interface_mask(
    phi: Any,
    T: Any,
    T_wall_scalar: float,
    T_wall_2d: Optional[Any],
    grid: PrismaticGrid,
    physics: PhysicsConfig,
    backend: ArrayBackend,
    return_stats: bool = False,
) -> Any:
    """Compute the active phase-change cell mask for the current time step.

    Cell states:
      - pure_gas:   phi <= eps (1e-6)
      - pure_frost: phi >= 1 - eps
      - is_mixed:   eps < phi < 1 - eps (all mixed porous cells remain active)
    A pure_gas cell activates as a front cell only when at least one direct neighbor
    satisfies phi >= phi_crit (advancing at most one neighbor ring per step).
    """
    xp = backend.xp
    eps = 1e-6
    is_mixed = (phi > eps) & (phi < 1.0 - eps)
    pure_gas = phi <= eps
    pure_frost = phi >= 1.0 - eps

    mode = str(physics.threshold_mode).lower()
    clamp_stats: Dict[str, float] = {}

    if mode == "hayashi":
        Tc = xp.minimum(T - 273.15, 0.0)
        rho_front = xp.clip(
            physics.hayashi_rho0 * xp.exp(physics.hayashi_slope * Tc),
            physics.hayashi_rho_min,
            physics.hayashi_rho_max,
        )
        th_z = rho_front / physics.rho_frost
        th_xy = xp.maximum(th_z * physics.hayashi_xy_ratio, 0.01)
        xy_src = phi >= th_xy
        z_src = phi >= th_z
    elif mode == "hermes":
        Ts_c = xp.minimum(T - 273.15, 0.0)
        if T_wall_2d is not None:
            Tw_c = xp.minimum(T_wall_2d - 273.15, 0.0)[None, :, :]
        else:
            Tw_c = min(T_wall_scalar - 273.15, 0.0)
        rho_raw = 207.0 * xp.exp(0.266 * Ts_c - 0.0615 * Tw_c)
        rho_front = xp.clip(rho_raw, physics.hermes_rho_min, physics.hermes_rho_max)
        if return_stats:
            active_src_candidates = phi > eps
            n_cand = int(xp.sum(active_src_candidates).item())
            if n_cand > 0:
                n_lo = int(xp.sum(active_src_candidates & (rho_raw <= physics.hermes_rho_min)).item())
                n_hi = int(xp.sum(active_src_candidates & (rho_raw >= physics.hermes_rho_max)).item())
                clamp_stats = {
                    "hermes_clamped_min_frac": n_lo / n_cand,
                    "hermes_clamped_max_frac": n_hi / n_cand,
                }
            else:
                clamp_stats = {"hermes_clamped_min_frac": 0.0, "hermes_clamped_max_frac": 0.0}
        th_iso = rho_front / physics.rho_frost
        xy_src = phi >= th_iso
        z_src = xy_src
    elif mode == "hermes_surface":
        frost_mask = phi >= 0.02
        any_f = xp.any(frost_mask, axis=0)
        if bool(xp.any(any_f).item()):
            rev_idx = xp.argmax(frost_mask[::-1, :, :], axis=0)
            top_iz = xp.where(any_f, grid.nz - 1 - rev_idx, 0)
            T_top = xp.take_along_axis(T, top_iz[None, :, :], axis=0)[0]
            Ts_c_val = min(float(xp.mean(T_top[any_f]).item()) - 273.15, 0.0)
        else:
            Ts_c_val = min(T_wall_scalar - 273.15, 0.0)
        Tw_c = min(T_wall_scalar - 273.15, 0.0)
        rho_front_val = float(
            np.clip(
                207.0 * np.exp(0.266 * Ts_c_val - 0.0615 * Tw_c),
                physics.hermes_rho_min,
                physics.hermes_rho_max,
            )
        )
        th_iso = rho_front_val / physics.rho_frost
        xy_src = phi >= th_iso
        z_src = xy_src
    elif mode == "constant":
        xy_src = phi >= physics.interface_xy_threshold
        z_src = phi >= physics.interface_z_threshold
    else:
        raise ValueError(
            f"Unsupported threshold_mode '{physics.threshold_mode}'. "
            "Expected 'hermes', 'hermes_surface', 'hayashi', or 'constant'."
        )

    has_xy = xp.zeros_like(pure_gas)
    if grid.nx > 1:
        has_xy[:, :, 1:] |= xy_src[:, :, :-1]
        has_xy[:, :, :-1] |= xy_src[:, :, 1:]
    if grid.ny > 1:
        if grid.grid_type == "tri_prism":
            has_xy[:, 1:, :] |= xy_src[:, :-1, :] & grid._tri_y_mask[None, :, :]
            has_xy[:, :-1, :] |= xy_src[:, 1:, :] & grid._tri_y_mask[None, :, :]
        else:
            has_xy[:, 1:, :] |= xy_src[:, :-1, :]
            has_xy[:, :-1, :] |= xy_src[:, 1:, :]
            if grid.grid_type == "hex_prism" and grid.nx > 1:
                has_xy[:, 0:-1:2, 1:] |= xy_src[:, 1::2, :-1]
                has_xy[:, 1::2, :-1] |= xy_src[:, 0:-1:2, 1:]
                if grid.ny > 2:
                    has_xy[:, 1:-1:2, :-1] |= xy_src[:, 2::2, 1:]
                    has_xy[:, 2::2, 1:] |= xy_src[:, 1:-1:2, :-1]

    has_z = xp.zeros_like(pure_gas)
    if grid.nz > 1:
        has_z[1:, :, :] |= z_src[:-1, :, :]
        has_z[:-1, :, :] |= z_src[1:, :, :]

    has_gas = xp.zeros_like(pure_gas)
    if grid.nx > 1:
        has_gas[:, :, 1:] |= pure_gas[:, :, :-1]
        has_gas[:, :, :-1] |= pure_gas[:, :, 1:]
    if grid.ny > 1:
        if grid.grid_type == "tri_prism":
            has_gas[:, 1:, :] |= pure_gas[:, :-1, :] & grid._tri_y_mask[None, :, :]
            has_gas[:, :-1, :] |= pure_gas[:, 1:, :] & grid._tri_y_mask[None, :, :]
        else:
            has_gas[:, 1:, :] |= pure_gas[:, :-1, :]
            has_gas[:, :-1, :] |= pure_gas[:, 1:, :]
            if grid.grid_type == "hex_prism" and grid.nx > 1:
                has_gas[:, 0:-1:2, 1:] |= pure_gas[:, 1::2, :-1]
                has_gas[:, 1::2, :-1] |= pure_gas[:, 0:-1:2, 1:]
                if grid.ny > 2:
                    has_gas[:, 1:-1:2, :-1] |= pure_gas[:, 2::2, 1:]
                    has_gas[:, 2::2, 1:] |= pure_gas[:, 1:-1:2, :-1]
    if grid.nz > 1:
        has_gas[1:, :, :] |= pure_gas[:-1, :, :]
        has_gas[:-1, :, :] |= pure_gas[1:, :, :]

    mask = is_mixed | (pure_gas & (has_xy | has_z)) | (pure_frost & has_gas)
    if return_stats:
        return mask, clamp_stats
    return mask
