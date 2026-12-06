# FrostDescent

**An open-source GPU-accelerated prismatic finite-volume framework for large-scale 3D mesoscale frost growth simulations.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![CUDA 12](https://img.shields.io/badge/CUDA-12.x-76B900.svg)](pyproject.toml)

<p align="center">
  <img src="docs/assets/gallery/frost_flower_bloom.gif" alt="3D Frost-Flower Wave Propagation" width="88%">
  <br>
  <em>Real-time 3D time-lapse of five sparse-defect frost flowers blooming, colliding into Voronoi sutures, and thickening on a chilled plate (20 μm <code>hex_prism</code>, true 1:1 physical scale).</em>
</p>

**FrostDescent** (*霜降, Shuangjiang* — named after the 18th traditional Chinese solar term marking the arrival of frost) bridges the computational scale gap between macroscopic 1D porous frost models and microscale crystal-resolving simulations. Formulated on structured regular-polygon prismatic meshes (`cartesian`, `odd-r` `hex_prism`, and `tri_prism`), it combines matrix-free Jacobi-PCG linear solvers with fused CUDA kernels (`CuPy RawKernel`) to accommodate **over 100 million control volumes** ($20\times 20\times 2\text{ mm}^3$ at $20\ \mu\text{m}$) within **`20.07 GiB`** VRAM on a single 24 GiB workstation GPU—while running the exact same finite-volume discretization on CPU (`NumPy`/`SciPy`) for verification and small-scale prototyping.

---

## Key Features

- **Single-GPU 100M-Cell Capacity**: Matrix-free storage (`~215 B/cell` end-of-run CuPy pool reserved FP64) scales to `100,082,500` control volumes on a single NVIDIA RTX 4090 (`3.7×` speedup over the unfused GPU matrix-free implementation on a `0.57M`-cell coupled-step benchmark; `681–885 GB/s` model-based effective stencil bandwidth; `11.3×` over host-assembled GPU CSR and `89.5×` over CPU SciPy CSR-PCG).
- **Unified CPU & GPU Backends**: Identical discretization across five solver modes (`CPU CSR`, `CPU Matrix-Free`, `GPU cuSPARSE CSR`, `GPU Unfused`, `GPU Fused CUDA`), verified to $\le 2\times 10^{-14}$ relative $L_2$ parity on tested $\phi$ fields.
- **Structured Prismatic Meshes**: Native `cartesian` (4-nbr), `odd-r` `hex_prism` (6-nbr, 2nd-order rotationally isotropic planar Laplacian), and `tri_prism` (3-nbr) tilings with zero unstructured indirection.
- **Pluggable Physics Registries**: Swap or register custom closures for thermal conductivity (`vrh`, `maxwell`, `emt`, `lee1994`, `linear`), vapor diffusivity (`bruggeman`, `linear`), interfacial saturation (`ice` default via Alduchov & Eskridge 1996, or `water` legacy mode), specific surface area $a_{iv}(\phi, \ell_c)$, front activation (`hermes`, `hayashi`, `constant`), vapor storage (`apparent`, `porous`), and reduced-order external transfer (`compensated`, `compensated_local`, `series`) without touching CUDA stencils.
- **Reproducible Workflows**: TOML configuration files, CLI (`python -m frostdescent run`), bit-exact checkpoint/restart, open/closed-domain water mass accounting, and JSON run manifests.

---

## Documentation

| Document | Contents |
|---|---|
| [Getting Started](docs/getting_started.md) | Installation (CPU/CUDA/PyVista), CLI & Python API tutorial, checkpoints, and memory tips |
| [Architecture & Extensibility](docs/architecture.md) | Layered package structure, 5 solver backends, and registering custom physical closures |
| [Mathematical Formulation & Algorithm](docs/algorithm.md) | Governing equations, prismatic FVM discretization, semi-implicit coupling, and CUDA kernels |
| [Verification & Benchmarks](docs/verification_and_benchmarks.md) | `V01–V09` verification suite, `C1–C6` sensitivity suite, and `A–D` performance benchmarks |

---

## Quick Start

```bash
# 1. Install (CPU-only: numpy, scipy, matplotlib)
pip install -e .
# Or with CUDA 12 GPU acceleration:
pip install -e ".[cuda12]"

# 2. Run the 26,880-cell quick-start example (~0.8 s on RTX 4090 after kernel cache warm-up; ~5–16 s on CPU depending on host)
python -m frostdescent run examples/quick_start.toml --backend gpu
python -m frostdescent run examples/quick_start.toml --backend cpu

# 3. Try registering a custom thermal conductivity closure
python examples/custom_closure_example.py

# 4. Run pure-CPU unit tests (no GPU required) & GPU regression tests
python -m unittest discover -s tests -p "test_cpu_*.py" -v
python tests/test_gpu_solver.py
```

---

## Simulation Gallery & Example Cases

All cases below run on a **single NVIDIA RTX 4090 (24 GiB VRAM)** at $20\ \mu\text{m}$ `hex_prism` resolution under sub-freezing dry-growth conditions ($T_{\text{amb}} = +5\ ^\circ\text{C}$, $\text{RH} = 75\%$, $h_{\text{conv}} = 25\ \text{W/(m}^2\cdot\text{K)}$, $t = 900\text{ s}$). Historical 100M gallery runs below used `saturation_mode = "water"`; in `v1.0.0`, `saturation_mode = "ice"` is the physical default (see `reproducibility/cpc_scripts/run_case1_25M_ice.py`).

### 1. 3D Volumetric Visualization (No Geometric Exaggeration)
Left: full $20\times 20\text{ mm}$ early-stage height fields (`t = 60 s / 150 s`). Right: independent local $4.5\times 3.5\text{ mm}$ three-dimensional volumetric $\phi(z, y, x)$ dual-isosurface visualizations ($\phi = 0.024, 0.048$) at `t = 900 s` (`reproducibility/scripts/phase3_09_realistic_3d_renders.py`).

![3D Volumetric Views](docs/assets/gallery/realistic_3d_1to1.png)

### 2. 100.08M-Cell Sparse-Defect Lateral Frost-Front Propagation (`20×20×2 mm`, `Δt = 0.25 s`, historical `water` mode)
Five isolated nucleation defects ($N_0 = 0.0125\ \text{mm}^{-2}$) launch centimeter-scale radial frost fronts at an area-equivalent expansion rate of **`33.45 μm/s`** (3,600 steps, `176.1 min`, **`20.07 GiB`** end-of-run CuPy pool reserved), with descriptive JMAK/Avrami exponent $n = 2.329$ ($R^2 = 0.9988$ over the `60–150 s` common window), colliding into persistent colony-impingement boundaries, and yielding `17.7%` lower `900 s` frost mass than the selected high-density reference plate under the same `water` closure (`reproducibility/cpc_scripts/run_case2_100M_dt025.py`).

![100M Sparse-Defect Frost-Wave Evolution](docs/assets/gallery/frost_wave_100M_evolution.png)

### 3. 100.08M-Cell Patterned Nucleation Specimen (`20×20×2 mm`, historical `water` mode)
Three functional zones simulated simultaneously on one $4\text{ cm}^2$ specimen (`100,082,500` cells, `82.9 min`, `19.38 GiB` end-of-run pool reserved): homogeneous control, sacrificial stripes (`2.50 mm` pitch), and hexagonal circular dots (`2.80 mm` pitch). Early `30 s` frost mass in the dot zone is **`-32.0%`** below control before lateral coalescence converges `900 s` mass within `2%` (`reproducibility/scripts/phase3_06_100M_biphilic_plate.py`).

![100M Patterned Plate Evolution](docs/assets/gallery/biphilic_100M_evolution.png)

### 4. 99.94M-Cell Continuous Thermal-Gradient Evaporator Fin (`40×10×2 mm`, `-25 °C → -5 °C`)
Demonstrates spatially varying wall temperatures via `T_wall_map` across a full 4 cm fin strip (`1861×537×100 = 99,935,700` cells, `83.1 min`, `19.42 GiB` pool reserved). A single simulation captures the continuous transition from tall, low-density plumes at the cold root ($h_{\text{avg}} = 1.29\text{ mm}$, $\rho_{\text{eff}} = 40.0\ \text{kg/m}^3$) to a thin, denser crust at the warm tip ($h_{\text{avg}} = 0.12\text{ mm}$, $\rho_{\text{eff}} = 127.1\ \text{kg/m}^3$) (`reproducibility/scripts/phase3_07_100M_gradient_fin.py`).

![100M Thermal-Gradient Fin Panorama](docs/assets/gallery/gradient_fin_100M_panorama.png)

### 5. 24.97M-Cell Multi-Nuclei Benchmark & Sub-Window Statistics (`10×10×2 mm`, 400 Nuclei)
Completes `900 s` in **`~18 min`** using **`~4.85 GiB`** pool reserved (`reproducibility/cpc_scripts/run_case1_25M_ice.py` for default `ice` mode; `reproducibility/scripts/phase3_04_large_scale_rev.py` for legacy `water` mode), enabling sub-window spatial-variability analysis ($L_{\text{win}} \ge 1.5\text{ mm}$ achieves $\text{CV} < 0.6\%$).

![25M Multi-Nuclei Morphology](docs/assets/gallery/multinuclei_25M_morphology.png)

### 6. Multi-Backend Performance & Memory Scaling (`A / A+ / B / C / D`)
Measured under identical `hex_prism` discretizations and iteration counts (`benchmarks/performance/run_phase_d_performance.py`): the fused GPU matrix-free implementation achieves **`3.7×`** speedup over its unfused GPU matrix-free counterpart (`11.3×` over host-assembled GPU CSR and `89.5×` over CPU SciPy CSR-PCG at `0.57M` cells), sustaining **`681–885 GB/s`** model-based effective stencil bandwidth up to `100.08M` cells.

![Multi-Backend Performance and Memory Scaling](docs/assets/gallery/performance_scaling.png)

---

## Scope & Limitations

FrostDescent is an open-source mesoscale porous-continuum framework using prescribed initial nucleation patterns and a diffusion-based reduced-order external transfer boundary layer. It does not currently resolve 3D Navier–Stokes airflow, liquid-water condensation/refreezing, or sub-voxel crystallographic ice facets.

## License & Citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
