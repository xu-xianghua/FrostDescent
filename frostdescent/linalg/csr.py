"""
frostdescent.linalg.csr
Explicit CSR sparse-matrix assembly and same-tolerance Jacobi-PCG (CPU SciPy / GPU cuSPARSE):
  - Used in V06 operator-equivalence verification (comparing explicit Ax vs. matrix-free stencil)
  - Used in performance benchmarks Version A (CPU CSR-PCG) and Version B (GPU host-assembled CSR-PCG)
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np
import scipy.sparse as sp

from ..backend import ArrayBackend, CUPY_AVAILABLE
from ..grid import PrismaticGrid

if CUPY_AVAILABLE:
    import cupyx.scipy.sparse as cpsp
else:
    cpsp = None


def assemble_csr_matrix(
    diag: Any,
    Kx: Optional[Any],
    Ky: Optional[Any],
    Kz: Optional[Any],
    grid: PrismaticGrid,
    backend: ArrayBackend,
    Kdiag: Optional[Any] = None,
):
    """Assemble an explicit CSR matrix algebraically identical to the matrix-free stencil operator."""
    nz, ny, nx = grid.shape
    n_total = grid.n_total
    diag_np = backend.to_numpy(diag).ravel()

    idx_3d = np.arange(n_total, dtype=np.int32).reshape(nz, ny, nx)
    rows = [idx_3d.ravel()]
    cols = [idx_3d.ravel()]
    vals = [diag_np]

    def _add_symmetric(r_arr: np.ndarray, c_arr: np.ndarray, k_arr: np.ndarray) -> None:
        r_flat = r_arr.ravel()
        c_flat = c_arr.ravel()
        k_flat = -k_arr.ravel()
        rows.extend([r_flat, c_flat])
        cols.extend([c_flat, r_flat])
        vals.extend([k_flat, k_flat])

    if Kx is not None:
        _add_symmetric(idx_3d[:, :, :-1], idx_3d[:, :, 1:], backend.to_numpy(Kx))
    if Ky is not None:
        ky_np = backend.to_numpy(Ky)
        if grid.grid_type == "tri_prism":
            nz_mask = ky_np != 0.0
            _add_symmetric(idx_3d[:, :-1, :][nz_mask], idx_3d[:, 1:, :][nz_mask], ky_np[nz_mask])
        else:
            _add_symmetric(idx_3d[:, :-1, :], idx_3d[:, 1:, :], ky_np)
    if Kdiag is not None:
        kd_np = backend.to_numpy(Kdiag)
        _add_symmetric(idx_3d[:, 0:-1:2, 1:], idx_3d[:, 1::2, :-1], kd_np[:, 0::2, :])
        if ny > 2:
            _add_symmetric(idx_3d[:, 1:-1:2, :-1], idx_3d[:, 2::2, 1:], kd_np[:, 1::2, :])
    if Kz is not None:
        _add_symmetric(idx_3d[:-1, :, :], idx_3d[1:, :, :], backend.to_numpy(Kz))

    A_cpu = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_total, n_total),
        dtype=np.float64,
    ).tocsr()
    A_cpu.sum_duplicates()

    if backend.is_gpu:
        return cpsp.csr_matrix(A_cpu)
    return A_cpu


def solve_csr_pcg(
    A: Any,
    x0: Any,
    rhs: Any,
    diag: Any,
    backend: ArrayBackend,
    tol: float = 1.0e-6,
    max_iter: int = 800,
    check_every: int = 10,
) -> Tuple[Any, int, float]:
    """Jacobi-PCG solver on an explicit CSR matrix using the exact same stopping criterion as MatrixFreePCGSolver."""
    xp = backend.xp
    shape = x0.shape
    x = x0.ravel().copy()
    b = rhs.ravel()
    inv_diag = 1.0 / xp.maximum(diag.ravel(), 1e-30)

    r = b - A.dot(x)
    rhs_norm2 = float(xp.vdot(b, b).item())
    denom_rhs = max(rhs_norm2, 1e-30)
    tol2 = (tol ** 2) * denom_rhs

    r_norm2 = float(xp.vdot(r, r).item())
    if r_norm2 <= tol2:
        return x.reshape(shape), 0, float(np.sqrt(r_norm2 / denom_rhs))

    z = inv_diag * r
    p = z.copy()
    rz = xp.vdot(r, z)

    iters = 0
    for it in range(1, max_iter + 1):
        Ap = A.dot(p)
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
        if it % check_every == 0 or it == max_iter:
            r_norm2 = float(xp.vdot(r, r).item())
            if r_norm2 <= tol2:
                break

    rel_res = float(np.sqrt(max(r_norm2, 0.0) / denom_rhs))
    return x.reshape(shape), iters, rel_res
