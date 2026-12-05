"""
frostdescent.operators
Backend-agnostic (NumPy CPU / CuPy GPU) finite-volume face-conductance assembly and matrix-free operators.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from .backend import ArrayBackend
from .grid import PrismaticGrid


def build_face_conductances(
    prop: Any,
    grid: PrismaticGrid,
    backend: ArrayBackend,
) -> Tuple[Optional[Any], Optional[Any], Optional[Any], Optional[Any], Any]:
    """Build harmonic-mean face conductances and spatial diagonal sums from cell property field (D_cell or k_cell)."""
    xp = backend.xp
    Kx = (
        grid.gx
        * (2.0 * prop[:, :, :-1] * prop[:, :, 1:] / xp.maximum(prop[:, :, :-1] + prop[:, :, 1:], 1e-30))
        if grid.nx > 1
        else None
    )
    Ky = (
        grid.gy
        * (2.0 * prop[:, :-1, :] * prop[:, 1:, :] / xp.maximum(prop[:, :-1, :] + prop[:, 1:, :], 1e-30))
        if grid.ny > 1
        else None
    )
    if Ky is not None and grid.grid_type == "tri_prism":
        Ky = xp.where(grid._tri_y_mask[None, :, :], Ky, 0.0)

    Kz = (
        grid.gz
        * (2.0 * prop[:-1, :, :] * prop[1:, :, :] / xp.maximum(prop[:-1, :, :] + prop[1:, :, :], 1e-30))
        if grid.nz > 1
        else None
    )

    Kdiag = None
    if grid.grid_type == "hex_prism" and grid.ny > 1 and grid.nx > 1:
        Kdiag = xp.empty((grid.nz, grid.ny - 1, grid.nx - 1), dtype=np.float64)
        a_e, b_e = prop[:, 0:-1:2, 1:], prop[:, 1::2, :-1]
        Kdiag[:, 0::2, :] = grid.g_hex * (2.0 * a_e * b_e / xp.maximum(a_e + b_e, 1e-30))
        if grid.ny > 2:
            a_o, b_o = prop[:, 1:-1:2, :-1], prop[:, 2::2, 1:]
            Kdiag[:, 1::2, :] = grid.g_hex * (2.0 * a_o * b_o / xp.maximum(a_o + b_o, 1e-30))

    diag_spatial = xp.zeros_like(prop)
    if Kx is not None:
        diag_spatial[:, :, :-1] += Kx
        diag_spatial[:, :, 1:] += Kx
    if Ky is not None:
        diag_spatial[:, :-1, :] += Ky
        diag_spatial[:, 1:, :] += Ky
    if Kdiag is not None:
        kd_e = Kdiag[:, 0::2, :]
        diag_spatial[:, 0:-1:2, 1:] += kd_e
        diag_spatial[:, 1::2, :-1] += kd_e
        if grid.ny > 2:
            kd_o = Kdiag[:, 1::2, :]
            diag_spatial[:, 1:-1:2, :-1] += kd_o
            diag_spatial[:, 2::2, 1:] += kd_o
    if Kz is not None:
        diag_spatial[:-1, :, :] += Kz
        diag_spatial[1:, :, :] += Kz

    return Kx, Ky, Kz, Kdiag, diag_spatial


def apply_stencil_3d(
    x: Any,
    diag: Any,
    Kx: Optional[Any],
    Ky: Optional[Any],
    Kz: Optional[Any],
    Kdiag: Optional[Any] = None,
) -> Any:
    """Generic slice-based matrix-free 3D operator y = A x (shared by CPU NumPy and GPU CuPy)."""
    y = diag * x
    if Kx is not None:
        y[:, :, 1:] -= Kx * x[:, :, :-1]
        y[:, :, :-1] -= Kx * x[:, :, 1:]
    if Ky is not None:
        y[:, 1:, :] -= Ky * x[:, :-1, :]
        y[:, :-1, :] -= Ky * x[:, 1:, :]
    if Kdiag is not None:
        kd_e = Kdiag[:, 0::2, :]
        y[:, 0:-1:2, 1:] -= kd_e * x[:, 1::2, :-1]
        y[:, 1::2, :-1] -= kd_e * x[:, 0:-1:2, 1:]
        if x.shape[1] > 2:
            kd_o = Kdiag[:, 1::2, :]
            y[:, 1:-1:2, :-1] -= kd_o * x[:, 2::2, 1:]
            y[:, 2::2, 1:] -= kd_o * x[:, 1:-1:2, :-1]
    if Kz is not None:
        y[1:, :, :] -= Kz * x[:-1, :, :]
        y[:-1, :, :] -= Kz * x[1:, :, :]
    return y
