# Verification, Sensitivity & Performance Benchmarks

FrostDescent ships with a complete, reproducible verification and benchmarking suite covering code verification, solution verification, physical-closure sensitivity, and multi-backend performance.

---

## 1. Automated Unit & Regression Tests

```bash
# Pure-CPU unit tests (no GPU required; ~0.7 s)
python -m unittest discover -s tests -p "test_cpu_*.py" -v

# GPU regression tests (7 tests: conservation, CPU parity, 0 °C cutoff, hex/tri fused kernels, Lz invariance)
python tests/test_gpu_solver.py
```

---

## 2. Verification Suite (`V01–V09`)

```bash
python benchmarks/verification/run_v01_v09.py
```

Archived JSON outputs are stored in `reproducibility/results/` (e.g. `verification_v01_v09.json`, `verification_v10_v11.json`, `verification_v3_supplemental.json`):

| ID | Benchmark | Verified Result (`v1.0.0-rc1`) |
|---|---|---|
| `V01` | Spatial convergence (3D Poisson & interior Laplacian) | Cartesian solve `p = 2.008, 2.002`; operators: `cartesian` `1.999`, `hex_prism` `1.998`, `tri_prism` `0.884` |
| `V02` | Transient diffusion temporal order (`nz=64`) | Backward Euler `p = 0.937, 0.967, 0.980` |
| `V03` | 3-layer composite series conduction | Max flux relative error `3.18×10⁻¹¹` |
| `V04` | Closed-domain linear deposition ODE | Error vs. Backward Euler `1.90×10⁻¹¹`, mass error `8.14×10⁻¹⁶` |
| `V05` | Stiff coupled deposition–latent-heat 0D ODE | Latent damping eliminates overshoot; converges to Radau reference |
| `V06` | Explicit CSR vs. Matrix-Free (`cart/hex/tri`, CPU & GPU) | Max GPU `Ax` relative error `1.23×10⁻¹⁶` |
| `V07` | Front speed vs. $\Delta t$ (`20 μm` `hex_prism`) | $\Delta t \ge 0.5\text{ s}$ hits $d_{\text{cc}}/\Delta t$ cap; $\Delta t \le 0.25\text{ s}$ uncapped |
| `V08` | Long-time conservation & boundedness | Open `300 s`: `2.43×10⁻⁸`; Closed `60 s` (`exact_active_set`): `1.08×10⁻⁷` |
| `V09` | CPU vs. GPU parity & GPU checkpoint/restart | CPU–GPU `rel_L2(φ) = 2.01×10⁻¹⁴`; Restart `max|Δφ| = 0.00` |

---

## 3. Sensitivity Suite (`C1–C6`)

```bash
python benchmarks/sensitivity/run_phase_c_sensitivity.py
```

Quantifies decoupled $\Delta t$ vs. `pcg_tol` errors (`C1`), Hermes threshold lower-clamp fraction (`C2`, `96.1%` at $-15\ ^\circ\text{C}$), `apparent` vs. `porous` vapor storage (`C3`, `< 10⁻⁴` difference), `compensated` / `compensated_local` / `series` boundary sensitivity (`C4`), specific surface area $a_{iv}$ scaling (`C5`), and 3-/4-/6-fold contour angular harmonics (`C6`).

---

## 4. Fair Multi-Backend Performance Benchmark (`A / A+ / B / C / D`)

```bash
python benchmarks/performance/run_phase_d_performance.py
```

Evaluates identical `hex_prism` discretizations on Intel Core i7-13700K + NVIDIA RTX 4090 (24 GiB VRAM):

![Performance and VRAM Scaling](assets/gallery/performance_scaling.png)

- At `0.57M` cells (`254+140` PCG iters): **`D` (Fused GPU) = `26.15 ms/step`** vs. `C` (Unfused GPU) `96.27 ms`, `B` (GPU cuSPARSE CSR) `295.47 ms`, `A` (CPU SciPy CSR) `2,341.0 ms` → **`89.5×` over CPU CSR** and **`11.3×` over GPU CSR**.
- Effective DRAM bandwidth of `apply_stencil_hex_3d`: **`787–885 GB/s`** (`78%–88%` of RTX 4090 peak) for `2.25M–25M` cells, **`681 GB/s`** at **`100.08M` cells (`20.07 GiB` VRAM)**.
