# Getting Started with FrostDescent

This guide covers installation, running your first 3D frost simulation via the CLI or Python API, saving/restarting checkpoints, and troubleshooting common GPU/environment issues.

---

## 1. Requirements & Installation

FrostDescent is tested on Linux (Ubuntu/CentOS) with **Python 3.11+** (`3.12.3`), **NumPy 2.4+**, **SciPy 1.17+**, and **CuPy 14+** (CUDA 12.x). Pure-CPU execution requires no GPU or CUDA toolkit.

```bash
# Clone the repository
git clone https://github.com/<your-org>/frostdescent.git
cd frostdescent

# Option A: CPU-only installation (NumPy + SciPy + Matplotlib)
pip install -e .

# Option B: GPU acceleration (CUDA 12.x)
pip install -e ".[cuda12]"

# Option C: Optional 3D photorealistic rendering & animation tools (PyVista + Pillow)
pip install -e ".[viz]"
```

Verify your installation:
```bash
python -c "import frostdescent; print(frostdescent.__version__, 'CUPY:', frostdescent.CUPY_AVAILABLE)"
```

---

## 2. Quick Start via CLI (TOML Configuration)

FrostDescent ships with a 26,880-cell `hex_prism` quick-start configuration (`examples/quick_start.toml`, $1.5\times 1.5\times 1.5\text{ mm}^3$ at $50\ \mu\text{m}$, $t = 60\text{ s}$):

```bash
# Run on GPU (~0.8 s on RTX 4090)
python -m frostdescent run examples/quick_start.toml --backend gpu

# Run the exact same discretization on CPU (~25 s)
python -m frostdescent run examples/quick_start.toml --backend cpu
```

Outputs are written to `output/quick_start/`:
- `history.csv`: time series of average/max thickness, coverage, effective density, accumulated frost mass, cold-wall heat flux, and open-domain water mass conservation residual.
- `manifest.json`: full provenance record (FrostDescent version, Git commit, hardware/CUDA specs, VRAM usage, random seed, and complete TOML configuration).

---

## 3. Python API Quick Start

```python
from frostdescent import (
    BoundaryConfig,
    FrostSimulation,
    GridConfig,
    PhysicsConfig,
    RunConfig,
    SimulationConfig,
    SolverConfig,
)

cfg = SimulationConfig(
    grid=GridConfig.from_domain_mm(lx_mm=1.5, ly_mm=1.5, lz_mm=2.0, dx_um=20.0, grid_type="hex_prism"),
    physics=PhysicsConfig(
        thermal_conductivity_mode="vrh",
        diffusion_model="bruggeman",
        threshold_mode="hermes",
        accommodation_coeff=0.05,
    ),
    boundary=BoundaryConfig(
        T_wall=258.15,   # -15 °C
        T_amb=278.15,    # +5 °C
        rh_amb=0.75,
        h_conv=25.0,
        boundary_resistance_mode="compensated",
    ),
    solver=SolverConfig(backend="auto", linear_solver="matrix_free_pcg", pcg_tol=1e-6),
    run=RunConfig(dt=0.25, total_time=60.0, nucleation_mode="poisson", nucleation_density_per_mm2=4.0),
)

sim = FrostSimulation(cfg)
sim.seed_from_run_config()

for _ in range(240):
    sim.step(0.25)

metrics = sim.compute_metrics()
print(f"h_avg = {metrics['mean_thickness_mm']:.3f} mm, m = {metrics['mass_per_area_kg_m2']*1e3:.2f} g/m²")
```

### Spatially Varying Cold-Wall Temperature (`T_wall_map`)
Pass a 2D NumPy array of shape `(ny, nx)` in Kelvin to `FrostSimulation(cfg, T_wall_map=Tw_K_2d)` to model thermal gradients (e.g., evaporator fins).

### Checkpoint & Restart
```python
sim.save_checkpoint("output/ckpt_t300.npz")

# Later, restore bit-exact state:
sim2 = FrostSimulation(cfg)
sim2.load_checkpoint("output/ckpt_t300.npz")
```

---

## 4. Practical Guidelines & Troubleshooting

- **Time-step selection for lateral front propagation**: Because front activation advances at most one neighbor ring per step, lateral speed is bounded by $d_{\text{cc}}/\Delta t$. For $20\ \mu\text{m}$ `hex_prism` meshes, use $\Delta t \le 0.25\text{ s}$ ($d_{\text{cc}}/\Delta t = 86\ \mu\text{m/s}$) whenever lateral frost-wave speed or early coalescence timing is of interest.
- **GPU memory planning**: FP64 `hex_prism` matrix-free PCG requires approximately **`215 B/cell`** reserved VRAM (`~5.0 GiB` for 25M cells; `~20.1 GiB` for 100M cells). For domains above 10M cells, initialize `phi` on the 2D `z = 0` plane using `sim.grid.get_xy_centers_2d()` rather than calling `get_cell_centers()` (which allocates 3D coordinate arrays).
- **Read-only `$HOME` environments (HPC / containers)**: FrostDescent automatically sets `CUPY_CACHE_DIR=/tmp/cupy_cache` if unset. You can override this via environment variables if your cluster prefers node-local scratch storage.
