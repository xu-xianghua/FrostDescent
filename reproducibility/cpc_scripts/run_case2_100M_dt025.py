#!/usr/bin/env python3
"""
paper/cpc/scripts/run_case2_100M_dt025.py
Phase E 重算算例：使用冻结重构版 FrostSimulation（v1.0.0-rc1），以脱离前沿限速的时间步长 dt = 0.25 s
（d_cc/dt = 85.97 μm/s >> v_front）在单卡 RTX 4090 上重算 100.08M 单元 5 孤立缺陷算例（Case II, t = 900 s, 3600 步）。

输出：
  - paper/cpc/figures/fig_case2_100M_dt025_evolution.png
  - paper/cpc/figures/fig_case2_100M_dt025_kinetics.png
  - paper/cpc/results/case2_100M_dt025_summary.json
  - paper/cpc/results/case2_100M_dt025_history.csv
  - paper/cpc/results/case2_100M_dt025_manifest.json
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
CPC_DIR = REPO_ROOT / "paper" / "cpc"
OUT_DIR = REPO_ROOT / "output"
sys.path.insert(0, str(REPO_ROOT))

import cupy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from frostdescent import BoundaryConfig, FrostSimulation, GridConfig, PhysicsConfig, SimulationConfig, SolverConfig

SEEDS_MM = [
    (4.5, 4.8),
    (15.2, 5.2),
    (10.3, 10.4),
    (5.0, 15.6),
    (15.8, 15.0),
]


def build_seeds_2d(sim: FrostSimulation):
    X2d, Y2d = sim.grid.get_xy_centers_2d()
    X_mm, Y_mm = X2d * 1e3, Y2d * 1e3
    phi0 = np.zeros((sim.grid.ny, sim.grid.nx), dtype=np.float64)
    r2 = 0.045 ** 2
    for xc, yc in SEEDS_MM:
        phi0[(X_mm - xc) ** 2 + (Y_mm - yc) ** 2 <= r2] = 0.25
    d2_all = np.stack([(X_mm - xc) ** 2 + (Y_mm - yc) ** 2 for xc, yc in SEEDS_MM], axis=0)
    voronoi_id = np.argmin(d2_all, axis=0).astype(np.int8)
    return phi0, voronoi_id


def extract_2d(sim: FrostSimulation):
    mask = sim.phi >= 0.02
    any_f = cp.any(mask, axis=0)
    rev_idx = cp.argmax(mask[::-1, :, :], axis=0)
    top_iz = cp.where(any_f, sim.grid.nz - 1 - rev_idx, 0)
    del mask, rev_idx

    h_map = cp.asnumpy(cp.where(any_f, (top_iz + 1) * sim.grid.dz * 1000.0, 0.0)).astype(np.float32)
    T_top = cp.take_along_axis(sim.T, top_iz[None, :, :], axis=0)[0]
    tip_C = float(cp.max(T_top[any_f]).item()) - 273.15 if bool(cp.any(any_f).item()) else -15.0
    del any_f, top_iz, T_top

    m_map = cp.asnumpy(cp.sum(sim.phi, axis=0) * (sim.grid.dz * sim.physics.rho_frost * 1000.0)).astype(np.float32)
    k_bot = sim._last_k_bot
    q_map = cp.asnumpy(k_bot * (sim.T[0, :, :] - sim.T_wall) / (0.5 * sim.grid.dz)).astype(np.float32)
    return h_map, m_map, q_map, tip_C


def main():
    fig_dir = CPC_DIR / "figures"
    res_dir = CPC_DIR / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    lx_mm, ly_mm, lz_mm, dx_um = 20.0, 20.0, 2.0, 20.0
    dt, total_time = 0.25, 900.0
    cfg = SimulationConfig(
        grid=GridConfig.from_domain_mm(lx_mm, ly_mm, lz_mm, dx_um=dx_um, grid_type="hex_prism"),
        physics=PhysicsConfig(
            thermal_conductivity_mode="vrh",
            diffusion_model="bruggeman",
            threshold_mode="hermes",
            accommodation_coeff=0.05,
        ),
        boundary=BoundaryConfig(T_wall=258.15, T_amb=278.15, rh_amb=0.75, h_conv=25.0, boundary_resistance_mode="compensated"),
        solver=SolverConfig(backend="gpu", linear_solver="matrix_free_pcg", use_fused_kernels=True, pcg_tol=1e-6, pcg_check_every=10),
    )
    cp.get_default_memory_pool().free_all_blocks()
    sim = FrostSimulation(cfg)
    phi0_2d, voronoi_id = build_seeds_2d(sim)
    sim.set_initial_phi(phi0_2d)
    del phi0_2d

    n_steps = int(round(total_time / dt))
    rec_every = int(round(30.0 / dt))
    snap_times = {60, 150, 300, 450, 600, 900}
    snaps_h = {}
    history = []
    max_tip_C = -999.0
    cell_area_mm2 = sim.grid.az * 1e6

    print(
        f"=== Phase E Case II (dt=0.25s uncapped): {sim.grid.nx}x{sim.grid.ny}x{sim.grid.nz} = {sim.grid.n_total:,} cells, "
        f"step_cap={sim.grid.dx/dt*1e6:.2f} um/s ===",
        flush=True,
    )
    sim.backend.synchronize()
    t_start = time.perf_counter()

    for step in range(1, n_steps + 1):
        sim.step(dt)
        if step % rec_every == 0 or step == n_steps:
            sim.backend.synchronize()
            elapsed = time.perf_counter() - t_start
            t_sim = int(round(step * dt))
            h_map, m_map, q_map, tip_C = extract_2d(sim)
            max_tip_C = max(max_tip_C, tip_C)

            cov_mask = h_map > 0.0
            cov_frac = float(np.mean(cov_mask))
            cov_area = float(np.sum(cov_mask) * cell_area_mm2)
            r_eq = float(np.sqrt(cov_area / (len(SEEDS_MM) * np.pi)))
            h_avg = float(np.mean(h_map))
            m_avg = float(np.mean(m_map))
            q_avg = float(np.mean(q_map))
            rho_eff = m_avg / max(h_avg, 1e-6) if h_avg > 1e-6 else 0.0
            mb = sim.mass_balance_error()

            history.append({
                "t_s": t_sim, "elapsed_s": round(elapsed, 1),
                "T_tip_max_C": round(tip_C, 2),
                "cov_pct": round(cov_frac * 100.0, 2),
                "R_eq_mm": round(r_eq, 4),
                "h_avg_mm": round(h_avg, 4),
                "h_max_mm": round(float(np.max(h_map)), 4),
                "Rq_mm": round(float(np.std(h_map)), 4),
                "rho_eff_kg_m3": round(rho_eff, 2),
                "m_g_m2": round(m_avg, 2),
                "q_w_W_m2": round(q_avg, 1),
                "mass_rel_err": mb["rel_err"],
            })
            if t_sim in snap_times:
                snaps_h[t_sim] = h_map.copy()

            mem = sim.backend.memory_info_bytes()
            vram_gib = mem["reserved_bytes"] / (1024 ** 3)
            eta_min = (elapsed / step) * (n_steps - step) / 60.0
            if t_sim % 60 == 0 or t_sim == 30:
                print(
                    f"  [t={t_sim:3d}s | {elapsed/60:5.1f}m | ETA {eta_min:5.1f}m | VRAM {vram_gib:.2f}GiB] "
                    f"cov={cov_frac*100:5.1f}%, R_eq={r_eq:.2f}mm, h={h_avg:.3f}mm, m={m_avg:.2f} g/m², q={q_avg:.1f} W/m²",
                    flush=True,
                )

    total_wall = time.perf_counter() - t_start
    mem = sim.backend.memory_info_bytes()
    vram_gib = mem["reserved_bytes"] / (1024 ** 3)

    t_arr = np.array([r["t_s"] for r in history], dtype=np.float64)
    cov_arr = np.array([r["cov_pct"] / 100.0 for r in history], dtype=np.float64)
    req_arr = np.array([r["R_eq_mm"] for r in history], dtype=np.float64)
    free_mask = (t_arr >= 30) & (t_arr <= 90)
    v_front_um_s = float(np.polyfit(t_arr[free_mask], req_arr[free_mask], 1)[0]) * 1000.0

    av_mask = (cov_arr > 0.02) & (cov_arr < 0.95) & (t_arr > 0)
    av_n, log_k = np.polyfit(np.log(t_arr[av_mask]), np.log(-np.log(1.0 - cov_arr[av_mask])), 1)
    av_k = float(np.exp(log_k))
    av_n = float(av_n)
    cov_pred = 1.0 - np.exp(-av_k * (t_arr ** av_n))
    av_r2 = float(1.0 - np.sum((cov_arr[av_mask] - cov_pred[av_mask]) ** 2) / max(np.sum((cov_arr[av_mask] - np.mean(cov_arr[av_mask])) ** 2), 1e-12))

    with open(res_dir / "case2_100M_dt025_history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)
    sim.save_manifest(res_dir / "case2_100M_dt025_manifest.json")

    np.savez_compressed(
        OUT_DIR / "case2_100M_dt025_snapshots.npz",
        **{f"h_{k}": v for k, v in snaps_h.items()},
    )

    # Figure 1: 6-frame evolution
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.6), dpi=220)
    for ax, ts in zip(axes.flat, [60, 150, 300, 450, 600, 900]):
        im = ax.imshow(snaps_h[ts], origin="lower", extent=[0, lx_mm, 0, ly_mm], cmap="viridis", vmin=0.0, vmax=1.25)
        for sx, sy in SEEDS_MM:
            ax.plot(sx, sy, "+", color="#ff3b30", ms=5.5, mew=1.0, alpha=0.85)
        rt = [r for r in history if r["t_s"] == ts][0]
        ax.set_title(f"t = {ts} s | cov = {rt['cov_pct']:.1f}%, m = {rt['m_g_m2']:.1f} g/m²", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        plt.colorbar(im, ax=ax, fraction=0.044, pad=0.03, label="h (mm)")
    fig.suptitle(
        f"Case II (100.08M Cells, Uncapped Δt = 0.25 s, {vram_gib:.2f} GiB VRAM, {total_wall/60:.1f} min): "
        "Sparse-Defect Frost-Wave Propagation (20×20 mm)",
        fontsize=12.2, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "fig_case2_100M_dt025_evolution.png", dpi=220)
    plt.close(fig)

    summary = {
        "n_cells": sim.grid.n_total,
        "dt_s": dt,
        "n_steps": n_steps,
        "step_cap_um_s": round(sim.grid.dx / dt * 1e6, 2),
        "total_wall_min": round(total_wall / 60.0, 2),
        "ms_per_step": round(total_wall * 1000.0 / n_steps, 1),
        "vram_reserved_gib": round(vram_gib, 2),
        "avg_diff_iters": round(sim.total_diff_iters / n_steps, 1),
        "avg_heat_iters": round(sim.total_heat_iters / n_steps, 1),
        "T_tip_max_C": round(max_tip_C, 2),
        "v_front_30_90_um_s": round(v_front_um_s, 2),
        "avrami_n": round(av_n, 3),
        "avrami_r2": round(av_r2, 4),
        "t300s": [r for r in history if r["t_s"] == 300][0],
        "t600s": [r for r in history if r["t_s"] == 600][0],
        "t900s": history[-1],
    }
    with open(res_dir / "case2_100M_dt025_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== Phase E Case II (dt=0.25s) Complete in {total_wall/60:.2f} min ===", flush=True)
    print(f"  v_front={v_front_um_s:.2f} um/s (cap={sim.grid.dx/dt*1e6:.2f}), Avrami n={av_n:.3f} (R2={av_r2:.4f})", flush=True)
    print(f"  t=900s: h={history[-1]['h_avg_mm']}mm, m={history[-1]['m_g_m2']} g/m², q={history[-1]['q_w_W_m2']} W/m²", flush=True)


if __name__ == "__main__":
    main()
