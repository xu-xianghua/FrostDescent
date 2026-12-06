# Changelog

## 1.0.0 (2026-12-06)
- Formal v1.0.0 release accompanying the *Computer Physics Communications* (CPiP) manuscript submission.
- Adopted ice-surface saturation (`saturation_mode = "ice"`, Alduchov & Eskridge 1996) as the physical default across `frostdescent/config.py`, `frostdescent/solver.py`, `frostdescent/physics/kinetics.py`, and `examples/quick_start.toml`.
- Added 24.97M-cell default `ice`-saturation spatial-averaging benchmark (`paper/cpc/scripts/run_case1_25M_ice.py`).
- Consolidated verification benchmarks `V12` (headspace boundary-compensation algebraic resistance & 1D composite FVM flux continuity) and `V13` (3D latent-heat damping energy budget, 4-level $\Delta t$ sweep, and frozen-porosity residual) into `benchmarks/verification/run_v12_v13.py`.
- Added optional `record_diagnostics=True` energy/porosity accumulators in `FrostSimulation.step()` and cleaned up the bounded-source re-solve cap.
- Updated publication figures (Fig. 1 active-cell schematic, Fig. 4 layout, Fig. 6 3-panel MMS/V11, Fig. 8 `ice` vs. `water` experimental assessment, Fig. 9 effective stencil bandwidth, Fig. 10 Case 1 CV, Fig. 13 3D isosurfaces) and synchronized public repository export.

## 1.0.0-rc3 (2026-12-04)
- Translated all remaining internal comments, docstrings, and test logs across `frostdescent/`, `tests/`, `examples/`, and `benchmarks/` to English.
- Split schematic generation (`paper/cpc/scripts/make_cpc_schematics.py`) into standalone Figs. 1–3 (`fig_01_prismatic_grids.png`, `fig_02_timestep_workflow.png`, `fig_03_software_architecture.png`) with LaTeX mathtext rendering.
- Fixed `C7` experimental error evaluation in `benchmarks/verification/run_v3_supplemental.py` to filter external observations strictly to `t_s <= t_max_sim` (`6000 s`) prior to interpolation, with fallback lookup under `reproducibility/data/`.
- Added unified Case 3 Table 8 analysis script (`benchmarks/verification/analyze_case3_table8.py`) reporting both threshold-based and common-timestamp Avrami fits.
- Synchronized CPC manuscript (`manuscript_cpc.md`, `latex/manuscript_cpc.tex`, `manuscript_cpc.pdf`) with Round-4 audit revisions.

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
