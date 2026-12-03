# Changelog

## 1.0.0-rc2 (2026-12-03)
- Unified project and package name to **FrostDescent** (`frostdescent`).
- Added configurable interfacial saturation vapor pressure mode `saturation_mode` (`"water"` default | `"ice"` using Huang 2018 ice-saturation correlation and matching $\partial\rho_{\text{sat}}/\partial T$).
- Added supplemental CPC verification & benchmark suites: `run_v10_v11.py` (`V10` 3D variable-coefficient interior MMS, `V11` 1D planar front) and `run_v3_supplemental.py` (`V10b` production-boundary 3D MMS with bulk $L_2$ and cold-wall $q_w$ convergence, `B_dev` device-side pre-allocated cuSPARSE CSR control, and `C7` water-vs-ice saturation closure sensitivity on Lee & Ro 2002).
- Finalized V3.0 CPC manuscript (`paper/cpc/manuscript_cpc.md`, `paper/cpc/latex/manuscript_cpc.tex`) with full reproducibility map and clean publication figures.

## 1.0.0-rc1 (2026-12-02)
- Refactored `frostdescent` into a modular open-source package (`backend`, `config`, `grid`, `operators`, `kernels`, `linalg`, `physics`, `simulation`, `cli`) while preserving 100% backward compatibility for `GPUBoxFrostSolver`.
- Added unified CPU (`NumPy` matrix-free & `SciPy` CSR-PCG) and GPU (`cuSPARSE` CSR-PCG, `CuPy` unfused, fused CUDA `RawKernel`) backends sharing the exact same finite-volume discretization.
- Added pluggable registries for thermal conductivity, vapor diffusivity, and specific surface area $a_{iv}(\phi, \ell_c)$ closures.
- Added `vapor_storage_mode` (`apparent` / `porous`) and `boundary_resistance_mode` (`compensated` / `compensated_local` / `series`).
- Added TOML configuration support, CLI (`python -m frostdescent run`), checkpoint/restart, open/closed-domain mass accounting, and run manifest export.
- Added MIT license, `CITATION.cff`, pure-CPU test suite, and quick-start examples.

## 0.1.0 (2026-11-30)
- Initial matrix-free GPU-PCG 3D prismatic (`cartesian`, `hex_prism`, `tri_prism`) frost solver with fused CUDA kernels.
