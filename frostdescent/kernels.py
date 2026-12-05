"""
frostdescent.kernels
Fused CUDA kernels via CuPy RawKernel:
  - apply_stencil_3d      (4-neighbor Cartesian / 3-neighbor triangular prism)
  - apply_stencil_hex_3d  (6-neighbor odd-r hexagonal prism)
  - pcg_update_xrz        (fused update of x, r, z)
  - pcg_update_p          (fused update of search direction p)
"""

from __future__ import annotations

from .backend import CUPY_AVAILABLE, cp

_STENCIL3D_CUDA_SRC = r"""
extern "C" __global__
void apply_stencil_3d(
    const double* __restrict__ x,
    const double* __restrict__ diag,
    const double* __restrict__ Kx,
    const double* __restrict__ Ky,
    const double* __restrict__ Kz,
    double* __restrict__ y,
    const int nx,
    const int ny,
    const int nz
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_total = nx * ny * nz;
    if (idx >= n_total) return;

    const int nxy = nx * ny;
    const int k = idx / nxy;
    const int rem = idx - k * nxy;
    const int j = rem / nx;
    const int i = rem - j * nx;

    double val = diag[idx] * x[idx];

    if (nx > 1) {
        const int kx_row = (k * ny + j) * (nx - 1);
        if (i > 0)      val -= Kx[kx_row + (i - 1)] * x[idx - 1];
        if (i + 1 < nx) val -= Kx[kx_row + i]       * x[idx + 1];
    }
    if (ny > 1) {
        const int ky_base = k * (ny - 1) * nx + i;
        if (j > 0)      val -= Ky[ky_base + (j - 1) * nx] * x[idx - nx];
        if (j + 1 < ny) val -= Ky[ky_base + j * nx]       * x[idx + nx];
    }
    if (nz > 1) {
        const int kz_base = j * nx + i;
        if (k > 0)      val -= Kz[(k - 1) * nxy + kz_base] * x[idx - nxy];
        if (k + 1 < nz) val -= Kz[k * nxy + kz_base]       * x[idx + nxy];
    }

    y[idx] = val;
}

extern "C" __global__
void apply_stencil_hex_3d(
    const double* __restrict__ x,
    const double* __restrict__ diag,
    const double* __restrict__ Ke,
    const double* __restrict__ Kn_same,
    const double* __restrict__ Kn_diag,
    const double* __restrict__ Kz,
    double* __restrict__ y,
    const int nx,
    const int ny,
    const int nz
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_total = nx * ny * nz;
    if (idx >= n_total) return;

    const int nxy = nx * ny;
    const int k = idx / nxy;
    const int rem = idx - k * nxy;
    const int j = rem / nx;
    const int i = rem - j * nx;

    double val = diag[idx] * x[idx];

    if (nx > 1) {
        const int ke_row = (k * ny + j) * (nx - 1);
        if (i > 0)      val -= Ke[ke_row + (i - 1)] * x[idx - 1];
        if (i + 1 < nx) val -= Ke[ke_row + i]       * x[idx + 1];
    }
    if (ny > 1) {
        const int ks_base = k * (ny - 1) * nx + i;
        if (j > 0)      val -= Kn_same[ks_base + (j - 1) * nx] * x[idx - nx];
        if (j + 1 < ny) val -= Kn_same[ks_base + j * nx]       * x[idx + nx];
    }
    if (ny > 1 && nx > 1) {
        const int kd_k = k * (ny - 1) * (nx - 1);
        if ((j & 1) == 0) {
            if (i > 0) {
                if (j > 0)      val -= Kn_diag[kd_k + (j - 1) * (nx - 1) + (i - 1)] * x[idx - nx - 1];
                if (j + 1 < ny) val -= Kn_diag[kd_k + j * (nx - 1) + (i - 1)]       * x[idx + nx - 1];
            }
        } else {
            if (i + 1 < nx) {
                if (j > 0)      val -= Kn_diag[kd_k + (j - 1) * (nx - 1) + i] * x[idx - nx + 1];
                if (j + 1 < ny) val -= Kn_diag[kd_k + j * (nx - 1) + i]       * x[idx + nx + 1];
            }
        }
    }
    if (nz > 1) {
        const int kz_base = j * nx + i;
        if (k > 0)      val -= Kz[(k - 1) * nxy + kz_base] * x[idx - nxy];
        if (k + 1 < nz) val -= Kz[k * nxy + kz_base]       * x[idx + nxy];
    }

    y[idx] = val;
}
"""

_PCG_FUSED_CUDA_SRC = r"""
extern "C" __global__
void pcg_update_xrz(
    double* __restrict__ x,
    double* __restrict__ r,
    double* __restrict__ z,
    const double* __restrict__ p,
    const double* __restrict__ Ap,
    const double* __restrict__ inv_diag,
    const double* __restrict__ rz_ptr,
    const double* __restrict__ pAp_ptr,
    const int n_total
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_total) return;

    const double denom = pAp_ptr[0] > 1e-30 ? pAp_ptr[0] : 1e-30;
    const double alpha = rz_ptr[0] / denom;
    x[idx] += alpha * p[idx];
    const double r_new = r[idx] - alpha * Ap[idx];
    r[idx] = r_new;
    z[idx] = inv_diag[idx] * r_new;
}

extern "C" __global__
void pcg_update_p(
    double* __restrict__ p,
    const double* __restrict__ z,
    const double* __restrict__ rz_new_ptr,
    const double* __restrict__ rz_old_ptr,
    const int n_total
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_total) return;

    const double denom = rz_old_ptr[0] > 1e-30 ? rz_old_ptr[0] : 1e-30;
    const double beta = rz_new_ptr[0] / denom;
    p[idx] = z[idx] + beta * p[idx];
}
"""

_STENCIL3D_KERNEL = None
_STENCIL_HEX3D_KERNEL = None
_PCG_UPDATE_XRZ_KERNEL = None
_PCG_UPDATE_P_KERNEL = None


def get_fused_kernels():
    """Lazily compile and return the four fused CUDA kernels (GPU backend only)."""
    global _STENCIL3D_KERNEL, _STENCIL_HEX3D_KERNEL, _PCG_UPDATE_XRZ_KERNEL, _PCG_UPDATE_P_KERNEL
    if not CUPY_AVAILABLE:
        raise RuntimeError("Fused CUDA kernels require CuPy.")
    if _STENCIL3D_KERNEL is None:
        _STENCIL3D_KERNEL = cp.RawKernel(_STENCIL3D_CUDA_SRC, "apply_stencil_3d")
        _STENCIL_HEX3D_KERNEL = cp.RawKernel(_STENCIL3D_CUDA_SRC, "apply_stencil_hex_3d")
        _PCG_UPDATE_XRZ_KERNEL = cp.RawKernel(_PCG_FUSED_CUDA_SRC, "pcg_update_xrz")
        _PCG_UPDATE_P_KERNEL = cp.RawKernel(_PCG_FUSED_CUDA_SRC, "pcg_update_p")
    return _STENCIL3D_KERNEL, _STENCIL_HEX3D_KERNEL, _PCG_UPDATE_XRZ_KERNEL, _PCG_UPDATE_P_KERNEL
