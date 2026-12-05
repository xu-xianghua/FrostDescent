#!/usr/bin/env python3
"""
paper/cpc/scripts/run_case1_25M_ice.py
Representative large-scale ice-saturation Case 1 benchmark (24.97M cells, 10x10x2 mm^3,
20 um odd-r hex_prism, t = 900 s, dt = 0.50 s, saturation_mode = "ice"):
  - Uses FrostDescent v1.0.0-rc3 default ice-saturation closure (Alduchov & Eskridge, 1996)
  - Monitors sampled maximum CuPy pool-used bytes, pool-reserved bytes, end-of-run pool
    reservation, and device-level memory occupancy
  - Computes sub-window spatial CV statistics across L_win in [0.25, 5.00] mm
  - Generates publication-quality Case 1 combined figure (morphology + window overlay + CV curves)
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cupy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from frostdescent.config import (
    BoundaryConfig,
    GridConfig,
    PhysicsConfig,
    SimulationConfig,
    SolverConfig,
)
from frostdescent.simulation import FrostSimulation
from paper.scripts.phase3_01_nucleation_density import build_nuclei_field
from paper.scripts.phase3_04_large_scale_rev import compute_rev_statistics


def main():
    fig_dir = REPO_ROOT / "paper" / "cpc" / "figures"
    res_dir = REPO_ROOT / "paper" / "cpc" / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    lx_mm, ly_mm, lz_mm, dx_um = 10.0, 10.0, 2.0, 20.0
    dz = dx_um * 1e-6
    d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
    dy_row = 0.5 * np.sqrt(3.0) * d_cc
    nx = int(round((lx_mm * 1e-3) / d_cc))
    ny = int(round((ly_mm * 1e-3) / dy_row))
    nz = int(round((lz_mm * 1e-3) / dz))

    cfg = SimulationConfig(
        grid=GridConfig(nx=nx, ny=ny, nz=nz, dx=d_cc, dy=dy_row, dz=dz, grid_type="hex_prism"),
        physics=PhysicsConfig(
            thermal_conductivity_mode="vrh",
            diffusion_model="bruggeman",
            threshold_mode="hermes",
            vapor_storage_mode="apparent",
            saturation_mode="ice",
        ),
        boundary=BoundaryConfig(
            T_wall=258.15,
            T_amb=278.15,
            rh_amb=0.75,
            h_conv=25.0,
            boundary_resistance_mode="compensated",
        ),
        solver=SolverConfig(
            backend="gpu",
            linear_solver="matrix_free_pcg",
            use_fused_kernels=True,
            pcg_tol=1e-6,
            pcg_check_every=10,
            exact_active_set=False,
        ),
    )

    sim = FrostSimulation(cfg)
    phi0 = build_nuclei_field(nx, ny, nz, d_cc, dy_row, dz, lx_mm, ly_mm, 20)
    sim.set_initial_phi(phi0)
    del phi0

    dt = 0.50
    t_end = 900.0
    n_steps = int(round(t_end / dt))
    pool = cp.get_default_memory_pool()

    max_pool_used_bytes = 0
    max_pool_res_bytes = 0
    max_dev_used_bytes = 0
    history = []

    t0 = time.perf_counter()
    print(f"=== Case 1 (ice default): {nx}x{ny}x{nz} = {sim.grid.n_total:,} cells, {n_steps} steps ===", flush=True)
    for step in range(1, n_steps + 1):
        sim.step(dt)
        if step % 60 == 0 or step == 1 or step == n_steps:
            cp.cuda.Stream.null.synchronize()
            used_b = int(pool.used_bytes())
            res_b = int(pool.total_bytes())
            free_b, total_b = cp.cuda.runtime.memGetInfo()
            dev_used_b = int(total_b - free_b)
            max_pool_used_bytes = max(max_pool_used_bytes, used_b)
            max_pool_res_bytes = max(max_pool_res_bytes, res_b)
            max_dev_used_bytes = max(max_dev_used_bytes, dev_used_b)

            met = sim.compute_metrics()
            m_info = sim.mass_balance_error()
            t_now = step * dt
            row = {
                "t_s": round(t_now, 2),
                "h_avg_mm": round(met["mean_thickness_mm"], 5),
                "h_max_mm": round(met["max_thickness_mm"], 5),
                "cov_pct": round(met["coverage_pct"], 3),
                "m_g_m2": round(met["mass_per_area_kg_m2"] * 1e3, 4),
                "rho_eff_kg_m3": round(met["mean_frost_density_kg_m3"], 3),
                "q_w_W_m2": round(met["q_wall_W_m2"], 2),
                "mass_rel_err": m_info["rel_err"],
            }
            history.append(row)
            if step % 300 == 0 or step == n_steps:
                el = time.perf_counter() - t0
                print(
                    f"  t={t_now:5.0f}s ({el/60:5.1f}m) | h={row['h_avg_mm']:.3f}mm, "
                    f"m={row['m_g_m2']:.2f}g/m^2, rho={row['rho_eff_kg_m3']:.1f}, q={row['q_w_W_m2']:.1f}W/m^2 | "
                    f"pool_res={res_b/1024**3:.2f}GiB",
                    flush=True,
                )

    cp.cuda.Stream.null.synchronize()
    total_wall = time.perf_counter() - t0
    end_res_bytes = int(pool.total_bytes())

    # 2D fields at t = 900 s for sub-window CV analysis and figure
    xp = sim.backend.xp
    mask = sim.phi >= 0.02
    any_f = xp.any(mask, axis=0)
    rev_idx = xp.argmax(mask[::-1, :, :], axis=0)
    top_iz = sim.grid.nz - 1 - rev_idx
    h_map_mm = sim.backend.to_numpy(xp.where(any_f, (top_iz + 1) * sim.grid.dz * 1e3, 0.0))
    mass_map_kg_m2 = sim.backend.to_numpy(xp.sum(sim.phi, axis=0) * sim.grid.dz * sim.physics.rho_frost)
    k_bot = sim._last_k_bot
    qw_map = sim.backend.to_numpy(k_bot * (sim.T[0, :, :] - sim.T_wall) / (0.5 * sim.grid.dz))

    rev_rows = compute_rev_statistics(h_map_mm, mass_map_kg_m2, qw_map, d_cc * 1e3, dy_row * 1e3)

    # Save CSVs, manifest, and summary JSON
    with open(res_dir / "case1_25M_ice_history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)
    with open(res_dir / "case1_25M_ice_rev_stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rev_rows[0].keys()))
        w.writeheader()
        w.writerows(rev_rows)
    sim.save_manifest(res_dir / "case1_25M_ice_manifest.json")

    summary = {
        "n_cells": sim.grid.n_total,
        "shape_zyx": list(sim.grid.shape),
        "saturation_mode": "ice",
        "dt_s": dt,
        "n_steps": n_steps,
        "wall_min": round(total_wall / 60.0, 2),
        "avg_diff_iters": round(sim.total_diff_iters / n_steps, 1),
        "avg_heat_iters": round(sim.total_heat_iters / n_steps, 1),
        "final": history[-1],
        "memory_gib": {
            "sampled_max_pool_used_gib": round(max_pool_used_bytes / 1024**3, 3),
            "sampled_max_pool_reserved_gib": round(max_pool_res_bytes / 1024**3, 3),
            "end_of_run_pool_reserved_gib": round(end_res_bytes / 1024**3, 3),
            "sampled_max_device_occupied_gib": round(max_dev_used_bytes / 1024**3, 3),
        },
        "rev_stats": rev_rows,
    }
    with open(res_dir / "case1_25M_ice_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Combined publication figure: (a) 10x10 mm height map + sample sub-windows; (b) CV vs L_win
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=240, gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.24})

    im = ax1.imshow(h_map_mm, origin="lower", extent=[0, lx_mm, 0, ly_mm], cmap="viridis")
    # Overlay representative sub-windows (0.25, 1.0, 1.5, 3.33 mm)
    win_demo = [
        (0.8, 7.8, 0.25, "#ff3b30", "0.25 mm"),
        (1.6, 7.2, 1.00, "#ff9500", "1.0 mm"),
        (3.4, 6.7, 1.50, "#00e5ff", "1.5 mm"),
        (5.8, 5.2, 3.33, "#ffffff", "3.33 mm"),
    ]
    for x0, y0, L, col, lbl in win_demo:
        ax1.add_patch(patches.Rectangle((x0, y0), L, L, fill=False, edgecolor=col, lw=1.9))
        ax1.text(x0 + 0.5 * L, y0 + L + 0.18, lbl, color=col, ha="center", va="bottom",
                 fontsize=8.2, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.12", fc="#111827", ec="none", alpha=0.68))
    ax1.set_xlabel("x (mm)")
    ax1.set_ylabel("y (mm)")
    ax1.set_title("(a) Case 1 (ice saturation, 24.97M cells, t = 900 s): Height Field", fontsize=10.6, fontweight="bold")
    plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.03, label="Local frost height h (mm)")

    Ls = [r["window_mm"] for r in rev_rows]
    cv_h = [r["cv_h_pct"] for r in rev_rows]
    cv_m = [r["cv_m_pct"] for r in rev_rows]
    cv_q = [r["cv_q_pct"] for r in rev_rows]
    ns = [r["n_samples"] for r in rev_rows]

    ax2.plot(Ls, cv_m, "o-", color="#d62728", lw=2.0, ms=6.0, label="Frost mass CV(m)")
    ax2.plot(Ls, cv_h, "s-", color="#1f77b4", lw=2.0, ms=5.8, label="Mean thickness CV(h)")
    ax2.plot(Ls, cv_q, "^-", color="#2ca02c", lw=2.0, ms=6.0, label=r"Wall heat flux CV($q_w$)")
    ax2.axhline(1.0, color="#718096", ls="--", lw=1.1, label="1% CV reference")
    ax2.axvline(1.5, color="#4a5568", ls=":", lw=1.2)
    for L_val, cm_val, n_val in zip(Ls, cv_m, ns):
        if L_val in (0.25, 1.0, 1.5, 2.5, 5.0):
            ax2.annotate(f"N={n_val}", (L_val, cm_val), textcoords="offset points", xytext=(0, 7),
                         ha="center", fontsize=7.6, color="#4a5568")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Sub-window side length $L_{\mathrm{win}}$ (mm)")
    ax2.set_ylabel("Spatial coefficient of variation, CV (%)")
    ax2.set_title("(b) Sub-Window Spatial Variability Across Mature Plate", fontsize=10.6, fontweight="bold")
    ax2.grid(True, which="both", ls=":", alpha=0.45)
    ax2.legend(fontsize=8.6, frameon=True, loc="upper right")

    fig.subplots_adjust(left=0.055, right=0.98, top=0.90, bottom=0.12)
    out_fig = fig_dir / "fig_case1_25M_ice_window_cv.png"
    fig.savefig(out_fig, dpi=240)
    plt.close(fig)
    print(f"Saved {out_fig} and summary JSON ({total_wall/60:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
