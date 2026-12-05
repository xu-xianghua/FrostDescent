#!/usr/bin/env python3
"""
benchmarks/performance/run_phase_d_performance.py
FrostDescent CPC Phase D fair multi-backend performance and per-array memory benchmark:
  - Five same-discretization, same-tolerance implementations:
      A  : CPU SciPy CSR-PCG
      A+ : CPU NumPy Matrix-Free PCG
      B  : GPU cuSPARSE CSR-PCG
      C  : GPU Matrix-Free Unfused (CuPy slicing)
      D  : GPU Matrix-Free Fused CUDA RawKernel
  - Grid scales: 0.02M, 0.2M, 0.6M, 2.25M, 10M, 25M, 100M (hex_prism)
  - Distinguishes fixed-spacing expanding domains (20 um) vs. fixed-domain refinement (1.5 mm, 50/30/20/15 um)
  - CUDA-synchronized timing, 3-repeat medians on small/medium grids, and per-array VRAM budget

Outputs:
  - paper/cpc/results/phase_d_performance.json
  - paper/cpc/figures/fig_phase_d_performance.png
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import cupy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from frostdescent import (
    FrostSimulation,
    GridConfig,
    SimulationConfig,
    SolverConfig,
    get_backend,
)
from frostdescent.linalg.csr import assemble_csr_matrix, solve_csr_pcg
from frostdescent.linalg.pcg import MatrixFreePCGSolver
from frostdescent.operators import build_face_conductances


def _free_gpu():
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def bench_coupled_steps(
    gcfg: GridConfig,
    backend_name: str,
    linear_solver: str,
    use_fused: bool,
    n_warmup: int = 2,
    n_timed: int = 6,
    repeats: int = 1,
):
    """Measure end-to-end coupled time-step latency, PCG iterations, and memory footprint."""
    step_ms_list = []
    diff_it_avg = 0.0
    heat_it_avg = 0.0
    used_gib = 0.0
    res_gib = 0.0

    for rep in range(repeats):
        if backend_name == "gpu":
            _free_gpu()
        cfg = SimulationConfig(
            grid=gcfg,
            solver=SolverConfig(
                backend=backend_name,
                linear_solver=linear_solver,
                use_fused_kernels=use_fused,
                pcg_tol=1e-6,
                pcg_max_iter=800,
                pcg_check_every=10,
            ),
        )
        sim = FrostSimulation(cfg)
        sim.seed_from_run_config()
        for _ in range(n_warmup):
            sim.step(0.25)
        sim.backend.synchronize()

        d0, h0 = sim.total_diff_iters, sim.total_heat_iters
        t0 = time.perf_counter()
        for _ in range(n_timed):
            sim.step(0.25)
        sim.backend.synchronize()
        el_ms = (time.perf_counter() - t0) * 1000.0 / n_timed
        step_ms_list.append(el_ms)
        diff_it_avg = (sim.total_diff_iters - d0) / n_timed
        heat_it_avg = (sim.total_heat_iters - h0) / n_timed
        mem = sim.backend.memory_info_bytes()
        used_gib = mem["used_bytes"] / (1024 ** 3)
        res_gib = mem["reserved_bytes"] / (1024 ** 3)
        del sim
        if backend_name == "gpu":
            _free_gpu()

    med_ms = float(np.median(step_ms_list))
    tot_iters = max(diff_it_avg + heat_it_avg, 1.0)
    return {
        "n_cells": gcfg.nx * gcfg.ny * gcfg.nz,
        "step_ms_median": round(med_ms, 2),
        "step_ms_min": round(float(np.min(step_ms_list)), 2),
        "step_ms_max": round(float(np.max(step_ms_list)), 2),
        "diff_iters": round(diff_it_avg, 1),
        "heat_iters": round(heat_it_avg, 1),
        "ms_per_pcg_iter": round(med_ms / tot_iters, 4),
        "vram_used_gib": round(used_gib, 4),
        "vram_reserved_gib": round(res_gib, 4),
        "bytes_per_cell_reserved": round(res_gib * (1024 ** 3) / (gcfg.nx * gcfg.ny * gcfg.nz), 1) if res_gib > 0 else 0.0,
    }


def bench_stencil_bandwidth_gpu(gcfg: GridConfig, n_iters: int = 40):
    """Benchmark standalone fused hex_prism CUDA stencil throughput (Gcells/s) and model-based effective bandwidth (GB/s)."""
    _free_gpu()
    be = get_backend("gpu")
    cfg = SimulationConfig(grid=gcfg, solver=SolverConfig(backend="gpu", use_fused_kernels=True))
    sim = FrostSimulation(cfg)
    prop = cp.full(sim.grid.shape, 0.5, dtype=np.float64)
    Kx, Ky, Kz, Kdiag, diag = build_face_conductances(prop, sim.grid, be)
    diag = diag + 1.0
    x = cp.ones(sim.grid.shape, dtype=np.float64)
    y = cp.empty_like(x)
    pcg = MatrixFreePCGSolver(sim.grid, be, use_fused_kernels=True)

    # Warmup
    for _ in range(5):
        pcg.apply_into(x, diag, Kx, Ky, Kz, y, Kdiag=Kdiag)
    be.synchronize()

    ev0 = cp.cuda.Event()
    ev1 = cp.cuda.Event()
    ev0.record()
    for _ in range(n_iters):
        pcg.apply_into(x, diag, Kx, Ky, Kz, y, Kdiag=Kdiag)
    ev1.record()
    ev1.synchronize()
    ms_per_call = cp.cuda.get_elapsed_time(ev0, ev1) / n_iters

    # 56 B/cell minimum-traffic model: read diag(8) + x(8) + 4 face coeffs(32) + write y(8)
    n = sim.grid.n_total
    gcells_s = (n / (ms_per_call * 1e-3)) / 1e9
    eff_bw_gbs = (n * 56.0 / (ms_per_call * 1e-3)) / 1e9
    del sim, prop, Kx, Ky, Kz, Kdiag, diag, x, y, pcg
    _free_gpu()
    return {
        "n_cells": n,
        "stencil_ms": round(ms_per_call, 4),
        "gcells_per_s": round(gcells_s, 3),
        "eff_bandwidth_gbs_56B_model": round(eff_bw_gbs, 1),
    }


def memory_array_breakdown():
    """Theoretical FP64 (8 B/double) per-array memory budget for hex_prism matrix-free vs. explicit CSR."""
    # Matrix-free diffusion-step peak resident arrays (FP64 = 8 B, bool = 1 B)
    mf_items = [
        ("Persistent state (phi, T, rho_v)", 3 * 8),
        ("Face conductances (Ke, Kn_same, Kn_diag, Kz)", 4 * 8),
        ("Diagonal & RHS (diag_spatial, g_supply, diag, rhs)", 4 * 8),
        ("PCG workspace (x, r, z, p, Ap, inv_diag)", 6 * 8),
        ("Phase/material temporaries (D_cell, rho_sat, coeff, vc, masks)", 5 * 8 + 4),
    ]
    mf_total = sum(b for _, b in mf_items)
    # Explicit CSR matrix storage: hex_prism 9 nnz/row -> 9*(8 B val + 4 B col_idx) + 4 B row_ptr = 112 B/cell
    # Temporary COO assembly buffers (rows, cols, vals) require > 300 B/cell if resident simultaneously
    return {
        "matrix_free_breakdown_B_per_cell": [{"category": k, "bytes_per_cell": v} for k, v in mf_items],
        "matrix_free_theoretical_B_per_cell": mf_total,
        "csr_matrix_only_B_per_cell": 9 * (8 + 4) + 4,
        "csr_with_pcg_and_state_B_per_cell": 112 + (3 + 6 + 5) * 8,
    }


def main():
    t0 = time.perf_counter()
    print("=== Running FrostDescent Phase D Fair Performance & VRAM Benchmark ===", flush=True)
    dev_info = get_backend("gpu").device_info()

    # 1) Expanding domains at 20 um (plus 50 um 0.02M and 25 um 0.20M baselines)
    scales = [
        ("0.02M", GridConfig.from_domain_mm(1.5, 1.5, 1.5, 50.0, "hex_prism")),
        ("0.20M", GridConfig.from_domain_mm(1.5, 1.5, 1.5, 25.0, "hex_prism")),
        ("0.57M", GridConfig.from_domain_mm(1.5, 1.5, 2.0, 20.0, "hex_prism")),
        ("2.25M", GridConfig.from_domain_mm(3.0, 3.0, 2.0, 20.0, "hex_prism")),
        ("10.0M", GridConfig.from_domain_mm(6.35, 6.35, 2.0, 20.0, "hex_prism")),
        ("25.0M", GridConfig.from_domain_mm(10.0, 10.0, 2.0, 20.0, "hex_prism")),
        ("100.1M", GridConfig.from_domain_mm(20.0, 20.0, 2.0, 20.0, "hex_prism")),
    ]

    variants = [
        ("A_cpu_csr", "cpu", "csr_pcg", False, 600_000),
        ("Ap_cpu_mf", "cpu", "matrix_free_pcg", False, 600_000),
        ("B_gpu_csr", "gpu", "csr_pcg", False, 2_500_000),
        ("C_gpu_mf_unfused", "gpu", "matrix_free_pcg", False, 26_000_000),
        ("D_gpu_mf_fused", "gpu", "matrix_free_pcg", True, 105_000_000),
    ]

    perf_table = []
    for s_lbl, gcfg in scales:
        n_cells = gcfg.nx * gcfg.ny * gcfg.nz
        row = {"scale": s_lbl, "n_cells": n_cells, "variants": {}}
        for v_name, be, ls, fu, max_n in variants:
            if n_cells > max_n:
                row["variants"][v_name] = {"status": "skipped_scale_limit"}
                continue
            reps = 3 if n_cells <= 600_000 else 1
            n_timed = 5 if n_cells <= 26_000_000 else 3
            n_warm = 2 if n_cells <= 26_000_000 else 1
            try:
                r = bench_coupled_steps(gcfg, be, ls, fu, n_warmup=n_warm, n_timed=n_timed, repeats=reps)
                r["status"] = "ok"
                row["variants"][v_name] = r
                print(
                    f"  [{s_lbl:6s} | {v_name:16s}] {r['step_ms_median']:8.2f} ms/step "
                    f"(it={r['diff_iters']:.0f}+{r['heat_iters']:.0f}, VRAM={r['vram_reserved_gib']:.2f} GiB)",
                    flush=True,
                )
            except Exception as e:
                row["variants"][v_name] = {"status": "failed", "error": str(e)[:120]}
                print(f"  [{s_lbl:6s} | {v_name:16s}] FAILED: {e}", flush=True)
                _free_gpu()
        perf_table.append(row)

    # 2) Standalone fused CUDA stencil bandwidth and throughput
    bw_rows = []
    for s_lbl, gcfg in scales:
        r_bw = bench_stencil_bandwidth_gpu(gcfg, n_iters=30 if gcfg.nx * gcfg.ny * gcfg.nz < 30_000_000 else 10)
        r_bw["scale"] = s_lbl
        bw_rows.append(r_bw)
        print(f"  [Stencil {s_lbl:6s}] {r_bw['stencil_ms']:.3f} ms, {r_bw['gcells_per_s']:.2f} Gcells/s, ~{r_bw['eff_bandwidth_gbs_56B_model']:.0f} GB/s", flush=True)

    # 3) Fixed-domain (1.5x1.5x2.0 mm) mesh refinement PCG iteration scaling
    refine_rows = []
    for dx_um in (50.0, 30.0, 20.0, 15.0):
        gcfg = GridConfig.from_domain_mm(1.5, 1.5, 2.0, dx_um, "hex_prism")
        r = bench_coupled_steps(gcfg, "gpu", "matrix_free_pcg", True, n_warmup=5, n_timed=10, repeats=1)
        r["dx_um"] = dx_um
        refine_rows.append(r)

    mem_info = memory_array_breakdown()

    out = {
        "device_info": dev_info,
        "expanding_domain_20um": perf_table,
        "stencil_bandwidth_gpu": bw_rows,
        "fixed_domain_refinement_1p5mm": refine_rows,
        "memory_breakdown": mem_info,
    }
    out_json = REPO_ROOT / "paper" / "cpc" / "results" / "phase_d_performance.json"
    out_fig = REPO_ROOT / "paper" / "cpc" / "figures" / "fig_phase_d_performance.png"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # Plotting
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.8), dpi=200)

    # (a) Time per step across A / A+ / B / C / D
    ax = axes[0, 0]
    styles = {
        "A_cpu_csr": ("s--", "#7f7f7f", "A: CPU CSR-PCG"),
        "Ap_cpu_mf": ("^--", "#8c564b", "A+: CPU Matrix-Free"),
        "B_gpu_csr": ("d-", "#ff7f0e", "B: GPU cuSPARSE CSR"),
        "C_gpu_mf_unfused": ("v-", "#2ca02c", "C: GPU MF Unfused"),
        "D_gpu_mf_fused": ("o-", "#d62728", "D: GPU MF Fused CUDA"),
    }
    for v_name, (mk, col, lbl) in styles.items():
        xs, ys = [], []
        for row in perf_table:
            vr = row["variants"].get(v_name, {})
            if vr.get("status") == "ok":
                xs.append(row["n_cells"] / 1e6)
                ys.append(vr["step_ms_median"])
        if xs:
            ax.loglog(xs, ys, mk, color=col, lw=2.0, ms=6, label=lbl)
    ax.set_xlabel("Control volumes (millions)")
    ax.set_ylabel("Median time per coupled step (ms)")
    ax.set_title("(a) Coupled Step Time: A / A+ / B / C / D", fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.2)

    # (b) GPU VRAM reserved vs cells (with 24 GiB limit)
    ax = axes[0, 1]
    for v_name, (mk, col, lbl) in [("B_gpu_csr", ("d-", "#ff7f0e", "B: GPU CSR")),
                                   ("C_gpu_mf_unfused", ("v-", "#2ca02c", "C: GPU MF Unfused")),
                                   ("D_gpu_mf_fused", ("o-", "#d62728", "D: GPU MF Fused"))]:
        xs, ys = [], []
        for row in perf_table:
            vr = row["variants"].get(v_name, {})
            if vr.get("status") == "ok":
                xs.append(row["n_cells"] / 1e6)
                ys.append(vr["vram_reserved_gib"])
        if xs:
            ax.loglog(xs, ys, mk, color=col, lw=2.0, ms=6, label=lbl)
    ax.axhline(24.0, color="k", ls=":", lw=1.6, label="RTX 4090 24 GiB limit")
    ax.set_xlabel("Control volumes (millions)")
    ax.set_ylabel("GPU VRAM reserved (GiB)")
    ax.set_title("(b) GPU Memory Footprint vs. Problem Size", fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.5)

    # (c) Fused CUDA stencil effective bandwidth
    ax = axes[1, 0]
    ax.semilogx([r["n_cells"] / 1e6 for r in bw_rows], [r["eff_bandwidth_gbs_56B_model"] for r in bw_rows],
                "o-", color="#1f77b4", lw=2.2, ms=6, label="Effective BW (56 B/cell model)")
    ax.axhline(1008.0, color="k", ls=":", lw=1.5, label="RTX 4090 theoretical 1,008 GB/s")
    ax.set_xlabel("Control volumes (millions)")
    ax.set_ylabel("Model-based effective stencil BW (GB/s)")
    ax.set_title("(c) Model-based Effective Stencil Bandwidth (56 B/cell)", fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.5)

    # (d) Fixed-domain refinement PCG iterations vs dx
    ax = axes[1, 1]
    dxs = [r["dx_um"] for r in refine_rows]
    ax.plot(dxs, [r["diff_iters"] for r in refine_rows], "o-", lw=2, label="Diffusion PCG iters/step")
    ax.plot(dxs, [r["heat_iters"] for r in refine_rows], "s--", lw=2, label="Heat PCG iters/step")
    ax.invert_xaxis()
    ax.set_xlabel("Grid spacing Δx (μm) [fixed 1.5×1.5×2.0 mm domain]")
    ax.set_ylabel("Mean PCG iterations per step")
    ax.set_title("(d) Fixed-Domain Mesh Refinement: PCG Iteration Growth", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.suptitle("FrostDescent Multi-Backend Performance, Memory Scaling & Effective Stencil Bandwidth",
                 fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=200)
    plt.close(fig)
    print(f"\n=== Phase D Complete ({time.perf_counter() - t0:.1f} s) ===", flush=True)


if __name__ == "__main__":
    main()
