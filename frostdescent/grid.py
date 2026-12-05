"""
frostdescent.grid
Structured regular-polygon prismatic grid geometry and neighbor utilities (cartesian / hex_prism / tri_prism).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .backend import ArrayBackend


class PrismaticGrid:
    """Geometric parameters, face conductance factors, and cell-center coordinates for regular prismatic grids."""

    def __init__(
        self,
        nx: int,
        ny: int,
        nz: int,
        dx: float,
        dy: float,
        dz: float,
        grid_type: str = "hex_prism",
        backend: Optional[ArrayBackend] = None,
    ) -> None:
        self.nx = int(nx)
        self.ny = int(ny)
        self.nz = int(nz)
        self.dz = float(dz)
        self.grid_type = str(grid_type).lower()
        if self.grid_type not in ("cartesian", "hex_prism", "tri_prism"):
            raise ValueError(
                f"grid_type must be 'cartesian', 'hex_prism', or 'tri_prism', got {grid_type!r}"
            )

        if self.grid_type == "hex_prism":
            self.dx = float(dx)  # Hexagonal center-to-center pitch d_cc
            self.dy = 0.5 * np.sqrt(3.0) * self.dx
            self.az = 0.5 * np.sqrt(3.0) * (self.dx ** 2)
            self.vol = self.az * self.dz
            self.g_hex = self.dz / np.sqrt(3.0)
            self.ax = (self.dx / np.sqrt(3.0)) * self.dz
            self.ay = self.ax
            self.gx = self.g_hex
            self.gy = self.g_hex
            self.lateral_pitch = self.dx
        elif self.grid_type == "tri_prism":
            self.a_tri = 2.0 * float(dx)
            self.dx = 0.5 * self.a_tri
            self.dy = 0.5 * np.sqrt(3.0) * self.a_tri
            self.d_tri = self.a_tri / np.sqrt(3.0)
            self.az = 0.25 * np.sqrt(3.0) * (self.a_tri ** 2)
            self.vol = self.az * self.dz
            self.g_tri = np.sqrt(3.0) * self.dz
            self.ax = self.a_tri * self.dz
            self.ay = self.ax
            self.gx = self.g_tri
            self.gy = self.g_tri
            self.g_hex = 0.0
            self.lateral_pitch = self.d_tri
        else:
            self.dx = float(dx)
            self.dy = float(dy)
            self.vol = self.dx * self.dy * self.dz
            self.ax = self.dy * self.dz
            self.ay = self.dx * self.dz
            self.az = self.dx * self.dy
            self.gx = self.ax / self.dx
            self.gy = self.ay / self.dy
            self.g_hex = 0.0
            self.lateral_pitch = min(self.dx, self.dy)

        self.area_est = self.vol ** (2.0 / 3.0)
        self.area_to_vol = self.area_est / self.vol
        self.gz = self.az / self.dz
        self.gz_bnd = 2.0 * self.az / self.dz
        self.n_total = self.nx * self.ny * self.nz
        self.shape = (self.nz, self.ny, self.nx)
        self.lz = self.nz * self.dz

        self._tri_y_mask = None
        if backend is not None:
            self.init_backend_arrays(backend)

    def init_backend_arrays(self, backend: ArrayBackend) -> None:
        xp = backend.xp
        self.z_centers = (xp.arange(self.nz, dtype=np.float64) + 0.5) * self.dz
        if self.grid_type == "tri_prism" and self.ny > 1:
            jj = xp.arange(self.ny - 1, dtype=np.int32)[:, None]
            ii = xp.arange(self.nx, dtype=np.int32)[None, :]
            self._tri_y_mask = ((jj + ii) & 1) == 1
        else:
            self._tri_y_mask = None

    def get_xy_centers_2d(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return 2D coordinates (X2d, Y2d) on the z=0 plane with shape (ny, nx) in meters (low-memory initialization)."""
        xs = (np.arange(self.nx, dtype=np.float64) + 0.5) * self.dx
        ys = (np.arange(self.ny, dtype=np.float64) + 0.5) * self.dy
        if self.grid_type == "hex_prism":
            row_shift = (np.arange(self.ny, dtype=np.float64) % 2) * (0.5 * self.dx)
            X2d = xs[None, :] + row_shift[:, None]
            Y2d = np.broadcast_to(ys[:, None], (self.ny, self.nx)).copy()
            return X2d, Y2d
        if self.grid_type == "tri_prism":
            jj = np.arange(self.ny, dtype=np.int64)[:, None]
            ii = np.arange(self.nx, dtype=np.int64)[None, :]
            is_down = ((jj + ii) & 1) == 1
            X2d = np.broadcast_to(xs[None, :], (self.ny, self.nx)).copy()
            y_base = (np.arange(self.ny, dtype=np.float64) * self.dy)[:, None]
            Y2d = np.where(is_down, y_base + (2.0 / 3.0) * self.dy, y_base + (1.0 / 3.0) * self.dy)
            return X2d, Y2d
        X2d = np.broadcast_to(xs[None, :], (self.ny, self.nx)).copy()
        Y2d = np.broadcast_to(ys[:, None], (self.ny, self.nx)).copy()
        return X2d, Y2d

    def get_cell_centers(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return 3D cell-center coordinates (X, Y, Z) with shape (nz, ny, nx) in meters."""
        X2d, Y2d = self.get_xy_centers_2d()
        zs = (np.arange(self.nz, dtype=np.float64) + 0.5) * self.dz
        X = np.broadcast_to(X2d[None, :, :], self.shape).copy()
        Y = np.broadcast_to(Y2d[None, :, :], self.shape).copy()
        Z = np.broadcast_to(zs[:, None, None], self.shape).copy()
        return X, Y, Z
