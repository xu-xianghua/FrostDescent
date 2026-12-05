"""
frostdescent.linalg.pcg
Matrix-Free Jacobi-Preconditioned Conjugate Gradient (PCG) solver:
  - Version D: GPU fused CUDA kernels (apply_stencil + pcg_update_xrz + pcg_update_p)
  - Version C: GPU unfused CuPy slice implementation
  - Version A+: CPU NumPy matrix-free implementation (same operator and tolerance as GPU)
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from ..backend import ArrayBackend
from ..grid import PrismaticGrid
from ..kernels import get_fused_kernels
from ..operators import apply_stencil_3d


class MatrixFreePCGSolver:
    """Matrix-free Jacobi-PCG solver reusing a pre-allocated Ap buffer and optional fused CUDA kernels."""

    def __init__(
        self,
        grid: PrismaticGrid,
        backend: ArrayBackend,
        tol: float = 1.0e-6,
        max_iter: int = 800,
        check_every: int = 10,
        use_fused_kernels: bool = True,
    ) -> None:
        self.grid = grid
        self.backend = backend
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.check_every = max(1, int(check_every))
        self.use_fused_kernels = bool(use_fused_kernels) and backend.is_gpu

        xp = backend.xp
        self._pcg_Ap = xp.empty(grid.shape, dtype=np.float64)
        self._dummy_buf = xp.zeros(1, dtype=np.float64)
        self._cuda_block = 256
        self._cuda_grid = (grid.n_total + self._cuda_block - 1) // self._cuda_block
        if self.use_fused_kernels:
            get_fused_kernels()

    def apply_into(
        self,
        x: Any,
        diag: Any,
        Kx: Optional[Any],
        Ky: Optional[Any],
        Kz: Optional[Any],
        out: Any,
        Kdiag: Optional[Any] = None,
    ) -> Any:
        if self.use_fused_kernels:
            stencil_k, stencil_hex_k, _, _ = get_fused_kernels()
            if self.grid.grid_type == "hex_prism":
                stencil_hex_k(
                    (self._cuda_grid,),
                    (self._cuda_block,),
                    (
                        x,
                        diag,
                        Kx if Kx is not None else self._dummy_buf,
                        Ky if Ky is not None else self._dummy_buf,
                        Kdiag if Kdiag is not None else self._dummy_buf,
                        Kz if Kz is not None else self._dummy_buf,
                        out,
                        np.int32(self.grid.nx),
                        np.int32(self.grid.ny),
                        np.int32(self.grid.nz),
                    ),
                )
            else:
                stencil_k(
                    (self._cuda_grid,),
                    (self._cuda_block,),
                    (
                        x,
                        diag,
                        Kx if Kx is not None else self._dummy_buf,
                        Ky if Ky is not None else self._dummy_buf,
                        Kz if Kz is not None else self._dummy_buf,
                        out,
                        np.int32(self.grid.nx),
                        np.int32(self.grid.ny),
                        np.int32(self.grid.nz),
                    ),
                )
            return out
        out[...] = apply_stencil_3d(x, diag, Kx, Ky, Kz, Kdiag=Kdiag)
        return out

    def solve(
        self,
        x0: Any,
        rhs: Any,
        diag: Any,
        Kx: Optional[Any],
        Ky: Optional[Any],
        Kz: Optional[Any],
        Kdiag: Optional[Any] = None,
    ) -> Tuple[Any, int, float]:
        """Solve A x = rhs and return (x, iters, rel_residual)."""
        xp = self.backend.xp
        x = x0.copy()
        inv_diag = 1.0 / xp.maximum(diag, 1e-30)
        Ap = self._pcg_Ap
        self.apply_into(x, diag, Kx, Ky, Kz, Ap, Kdiag=Kdiag)
        r = rhs - Ap
        rhs_norm2 = float(xp.vdot(rhs, rhs).item())
        denom_rhs = max(rhs_norm2, 1e-30)
        tol2 = (self.tol ** 2) * denom_rhs

        r_norm2 = float(xp.vdot(r, r).item())
        if r_norm2 <= tol2:
            return x, 0, float(np.sqrt(r_norm2 / denom_rhs))

        z = inv_diag * r
        p = z.copy()
        rz = xp.vdot(r, z)

        iters = 0
        if self.use_fused_kernels:
            stencil_k, stencil_hex_k, update_xrz_k, update_p_k = get_fused_kernels()
            kx_arg = Kx if Kx is not None else self._dummy_buf
            ky_arg = Ky if Ky is not None else self._dummy_buf
            kz_arg = Kz if Kz is not None else self._dummy_buf
            kd_arg = Kdiag if Kdiag is not None else self._dummy_buf
            is_hex = self.grid.grid_type == "hex_prism"
            grid_cfg = (self._cuda_grid,)
            block_cfg = (self._cuda_block,)
            nx_i = np.int32(self.grid.nx)
            ny_i = np.int32(self.grid.ny)
            nz_i = np.int32(self.grid.nz)
            n_i = np.int32(self.grid.n_total)

            for it in range(1, self.max_iter + 1):
                if is_hex:
                    stencil_hex_k(grid_cfg, block_cfg, (p, diag, kx_arg, ky_arg, kd_arg, kz_arg, Ap, nx_i, ny_i, nz_i))
                else:
                    stencil_k(grid_cfg, block_cfg, (p, diag, kx_arg, ky_arg, kz_arg, Ap, nx_i, ny_i, nz_i))
                pAp = xp.vdot(p, Ap)
                update_xrz_k(grid_cfg, block_cfg, (x, r, z, p, Ap, inv_diag, rz, pAp, n_i))
                rz_new = xp.vdot(r, z)
                update_p_k(grid_cfg, block_cfg, (p, z, rz_new, rz, n_i))
                rz = rz_new
                iters = it

                if it % self.check_every == 0 or it == self.max_iter:
                    r_norm2 = float(xp.vdot(r, r).item())
                    if r_norm2 <= tol2:
                        break
        else:
            for it in range(1, self.max_iter + 1):
                Ap = apply_stencil_3d(p, diag, Kx, Ky, Kz, Kdiag=Kdiag)
                pAp = xp.vdot(p, Ap)
                alpha = rz / xp.maximum(pAp, 1e-30)
                x += alpha * p
                r -= alpha * Ap
                z = inv_diag * r
                rz_new = xp.vdot(r, z)
                beta = rz_new / xp.maximum(rz, 1e-30)
                p = z + beta * p
                rz = rz_new
                iters = it

                if it % self.check_every == 0 or it == self.max_iter:
                    r_norm2 = float(xp.vdot(r, r).item())
                    if r_norm2 <= tol2:
                        break

        rel_res = float(np.sqrt(max(r_norm2, 0.0) / denom_rhs))
        return x, iters, rel_res
