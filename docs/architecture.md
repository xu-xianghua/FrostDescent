# Software Architecture & Extensibility

FrostDescent is structured as a modular, layered scientific Python/CUDA package designed so that **physical closures can be swapped or extended without modifying finite-volume stencils, linear solvers, or CUDA kernels**, and **CPU and GPU backends execute the exact same discretization**.

![FrostDescent Architecture and Grid Layout](assets/gallery/architecture_and_grids.png)

---

## 1. Package Layout

```text
frostdescent/
├── backend.py          # Unified ArrayBackend (NumPy CPU / CuPy GPU), sync, VRAM & device metadata
├── config.py           # Typed dataclasses (Grid/Physics/Boundary/Solver/Run) + stdlib TOML loader
├── grid.py             # PrismaticGrid: cartesian / odd-r hex_prism / tri_prism geometry & coordinates
├── operators.py        # Backend-agnostic harmonic face conductances & matrix-free stencil A*x
├── kernels.py          # Custom FP64 CUDA RawKernels (apply_stencil_*, pcg_update_xrz, pcg_update_p)
├── linalg/
│   ├── pcg.py          # MatrixFreePCGSolver (GPU fused D, GPU unfused C, CPU matrix-free A+)
│   └── csr.py          # Explicit CSR assembly & Jacobi-PCG (CPU SciPy A, GPU cuSPARSE B)
├── physics/
│   ├── conductivity.py # Pluggable k_eff(phi) registry: vrh, maxwell, emt, lee1994, linear
│   ├── diffusivity.py  # Pluggable D_eff(phi) registry: bruggeman, linear
│   ├── kinetics.py     # Magnus rho_sat(T), Hertz-Knudsen / simple kinetics & pluggable a_iv(phi, l_c)
│   ├── front.py        # Front-activation mask (hermes, hermes_surface, hayashi, constant) + clamp stats
│   └── boundary.py     # Chilton-Colburn h_mass & headspace compensation (compensated / local / series)
├── simulation.py       # FrostSimulation: time-stepper, mass/heat budget, checkpoint/restart, manifest
├── solver.py           # Backward-compatible GPUBoxFrostSolver facade
├── postprocess.py      # CSV history, VTK exporters (structured/hex/tri), and 2D plotting helpers
└── cli.py              # Command-line interface: `python -m frostdescent run <config.toml>`
```

---

## 2. Unified CPU / GPU Execution Modes

Switching between all five solver backends requires changing only two fields in `SolverConfig`:

| Benchmark ID | `backend` | `linear_solver` | `use_fused_kernels` | Purpose |
|---|---|---|---|---|
| **A** | `"cpu"` | `"csr_pcg"` | `False` | SciPy CSR baseline & reference |
| **A+** | `"cpu"` | `"matrix_free_pcg"` | `False` | NumPy matrix-free CPU baseline |
| **B** | `"gpu"` | `"csr_pcg"` | `False` | GPU cuSPARSE CSR-PCG |
| **C** | `"gpu"` | `"matrix_free_pcg"` | `False` | Unfused CuPy matrix-free |
| **D** | `"gpu"` | `"matrix_free_pcg"` | `True` | Production fused CUDA RawKernel |

All five modes share identical face conductances and PCG stopping criteria and agree to $\le 2\times 10^{-14}$ relative $L_2$ error on coupled 3D problems.

---

## 3. Extending Physical Closures

FrostDescent exposes three runtime registries in `frostdescent.physics` (also re-exported at top-level `frostdescent`). Custom functions receive `xp` (`numpy` on CPU or `cupy` on GPU), so any user-defined closure automatically runs on both CPU and GPU without modification.

### Example: Custom Thermal Conductivity Closure
```python
from frostdescent import (
    FrostSimulation, GridConfig, PhysicsConfig, SimulationConfig,
    register_conductivity_model,
)

def custom_weighted_vrh(phi, k_frost, k_gas, rho_frost, xp):
    k_par = phi * k_frost + (1.0 - phi) * k_gas
    k_ser = 1.0 / xp.maximum(phi / k_frost + (1.0 - phi) / k_gas, 1e-30)
    return 0.35 * k_par + 0.65 * k_ser

register_conductivity_model("weighted_vrh_35", custom_weighted_vrh)

cfg = SimulationConfig(
    grid=GridConfig.from_domain_mm(1.0, 1.0, 1.0, dx_um=50.0, grid_type="hex_prism"),
    physics=PhysicsConfig(thermal_conductivity_mode="weighted_vrh_35"),
)
sim = FrostSimulation(cfg)
```

### Example: Custom Specific Surface Area $a_{iv}(\phi, V, \ell_c)$
```python
from frostdescent import register_surface_area_model

def porous_parabolic_area(phi, cell_vol, l_c, xp):
    # Example: a_iv proportional to phi*(1-phi) / l_c with a small front floor
    return xp.maximum(4.0 * phi * (1.0 - phi), 0.05) / l_c

register_surface_area_model("parabolic", porous_parabolic_area)
```

See `examples/custom_closure_example.py` for a runnable end-to-end demonstration.
