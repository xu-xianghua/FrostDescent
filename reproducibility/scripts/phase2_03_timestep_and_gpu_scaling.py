#!/usr/bin/env python3
"""
phase2_03_timestep_and_gpu_scaling.py
论文 P0 补充算例：
1. 定型干结霜物理模型下的时间步长无关性验证 (dt = 0.10 / 0.25 / 0.50 / 1.00 s, 20 μm hex_prism, t=600 s)；
2. 从 2万 -> 2500万单元的单卡 RTX 4090 吞吐与显存可扩展性汇总图（Fig. 3 归档）。

输出固定写入：
- paper/figures/phase2_03_timestep_and_scaling.png
- paper/results/phase2_03_summary.json
- paper/results/phase2_03_summary.csv
"""

import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = REPO_ROOT / "paper"
sys.path.insert(0, str(REPO_ROOT))

import cupy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from frostdescent import GPUBoxFrostSolver
from cases.cold_wall_3d import ColdWall3DConfig, build_initial_phi


def run_dt_case(dt: float, pcg_tol: float, pcg_check_every: int, total_time: float = 600.0):
    lx_mm, ly_mm, lz_mm = 1.50, 1.50, 2.00
    dz = 20e-6
    d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
    dy = 0.5 * np.sqrt(3.0) * d_cc
    nx = int(round((lx_mm * 1e-3) / d_cc))
    ny = int(round((ly_mm * 1e-3) / dy))
    nz = int(round((lz_mm * 1e-3) / dz))

    cfg = ColdWall3DConfig(
        grid_type="hex_prism", lx_mm=lx_mm, ly_mm=ly_mm, lz_mm=lz_mm, dx_um=20.0,
        T_wall_C=-15.0, T_amb_C=5.0, rh_amb=0.75, h_conv=25.0,
        nuclei_grid_n=3, threshold_mode="hermes", thermal_conductivity_mode="vrh",
    )
    solver = GPUBoxFrostSolver(
        nx=nx, ny=ny, nz=nz, dx=d_cc, dy=dy, dz=dz,
        T_wall=258.15, T_amb=278.15, rh_amb=0.75, h_conv=25.0,
        threshold_mode="hermes", grid_type="hex_prism",
        thermal_conductivity_mode="vrh", diffusion_model="bruggeman",
        boundary_resistance_mode="compensated", pcg_tol=pcg_tol, pcg_check_every=pcg_check_every,
    )
    solver.set_initial_phi(build_initial_phi(cfg, nx, ny, nz, d_cc, centers_xyz_m=solver.get_cell_centers()))

    n_steps = int(round(total_time / dt))
    rec_every = max(1, int(round(15.0 / dt)))
    hist = []
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        solver.step(dt)
        if step % rec_every == 0 or step == n_steps:
            m = solver.compute_metrics()
            hist.append({
                "t": step * dt,
                "h_avg": m["mean_thickness_mm"],
                "rho_eff": m["mean_frost_density_kg_m3"],
                "m_g_m2": m["mass_per_area_kg_m2"] * 1000.0,
                "q_w": m["q_wall_W_m2"],
            })
    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0
    return {"dt": dt, "pcg_tol": pcg_tol, "wall_s": wall_s, "n_steps": n_steps, "hist": hist, "final": hist[-1]}


def main():
    fig_dir = PAPER_DIR / "figures"
    res_dir = PAPER_DIR / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    print("=== Phase 2.3 (P0): 时间步无关性验证 (dt=0.10/0.25/0.50/1.00 s, 20 μm hex_prism, t=600 s) ===", flush=True)
    specs = [
        (0.10, 1e-8, 5),
        (0.25, 1e-8, 5),
        (0.50, 1e-6, 10),  # 论文生产方案 B
        (1.00, 1e-6, 10),
    ]
    results = {}
    for dt, tol, chk in specs:
        r = run_dt_case(dt, tol, chk)
        results[dt] = r
        f = r["final"]
        print(
            f"  dt={dt:4.2f}s (tol={tol:.0e}) [{r['n_steps']:4d} steps | {r['wall_s']:5.1f}s]: "
            f"h_avg={f['h_avg']:.4f}mm, ρ_eff={f['rho_eff']:.2f} kg/m³, "
            f"m={f['m_g_m2']:.2f} g/m², q_w={f['q_w']:.1f} W/m²",
            flush=True,
        )

    ref = results[0.10]["final"]
    rows = []
    for dt, tol, _ in specs:
        r = results[dt]
        f = r["final"]
        rows.append({
            "dt_s": dt,
            "pcg_tol": tol,
            "n_steps": r["n_steps"],
            "wall_s": round(r["wall_s"], 2),
            "h_avg_mm": round(f["h_avg"], 4),
            "rho_eff_kg_m3": round(f["rho_eff"], 2),
            "m_g_m2": round(f["m_g_m2"], 2),
            "q_w_W_m2": round(f["q_w"], 1),
            "dh_vs_0.1s_pct": round((f["h_avg"] - ref["h_avg"]) / ref["h_avg"] * 100.0, 2),
            "drho_vs_0.1s_pct": round((f["rho_eff"] - ref["rho_eff"]) / ref["rho_eff"] * 100.0, 2),
            "dm_vs_0.1s_pct": round((f["m_g_m2"] - ref["m_g_m2"]) / ref["m_g_m2"] * 100.0, 2),
            "dq_vs_0.1s_pct": round((f["q_w"] - ref["q_w"]) / ref["q_w"] * 100.0, 2),
        })

    # 汇总已实测的单卡 GPU 跨尺度吞吐（与同仓库实测完全对应）
    scaling_points = [
        {"label": "50μm 1.5mm", "n_cells": 21600, "ms_per_step": 8.9, "vram_gb": 0.05},
        {"label": "30μm 1.5mm", "n_cells": 170154, "ms_per_step": 5.3, "vram_gb": 0.08},
        {"label": "20μm 1.5mm", "n_cells": 567000, "ms_per_step": 7.0, "vram_gb": 0.16},
        {"label": "20μm 3.0mm", "n_cells": 2254000, "ms_per_step": 44.4, "vram_gb": 0.52},
        {"label": "20μm 10mm (Phase 3C)", "n_cells": 24970500, "ms_per_step": 607.2, "vram_gb": 5.21},
    ]

    with (res_dir / "phase2_03_summary.json").open("w", encoding="utf-8") as fp:
        json.dump({"temporal_convergence": rows, "gpu_scaling": scaling_points}, fp, indent=2, ensure_ascii=False)
    with (res_dir / "phase2_03_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), constrained_layout=True)
    cols = {0.10: "black", 0.25: "tab:blue", 0.50: "tab:orange", 1.00: "tab:red"}
    lss = {0.10: "--", 0.25: "-", 0.50: "-.", 1.00: ":"}
    for dt, _, _ in specs:
        r = results[dt]
        ts = [h["t"] for h in r["hist"]]
        axes[0, 0].plot(ts, [h["h_avg"] for h in r["hist"]], ls=lss[dt], color=cols[dt], lw=2.1, label=f"dt={dt:.2f}s (tol={r['pcg_tol']:.0e})")
        axes[0, 1].plot(ts, [h["q_w"] for h in r["hist"]], ls=lss[dt], color=cols[dt], lw=2.1, label=f"dt={dt:.2f}s")

    axes[0, 0].set_title("(a) Temporal Convergence: Mean Thickness h_avg(t)")
    axes[0, 0].set_xlabel("Time (s)"); axes[0, 0].set_ylabel("h_avg (mm)")
    axes[0, 0].grid(True, alpha=0.3); axes[0, 0].legend(fontsize=8.2)

    axes[0, 1].set_title("(b) Temporal Convergence: Wall Heat Flux q_w(t)")
    axes[0, 1].set_xlabel("Time (s)"); axes[0, 1].set_ylabel("q_w (W/m²)")
    axes[0, 1].grid(True, alpha=0.3); axes[0, 1].legend(fontsize=8.2)

    # (c) dt 偏差百分比柱状/折线图
    dts = [r["dt_s"] for r in rows]
    axes[1, 0].plot(dts, [r["dh_vs_0.1s_pct"] for r in rows], "o-", lw=2.1, label="Δh_avg (%)")
    axes[1, 0].plot(dts, [r["drho_vs_0.1s_pct"] for r in rows], "s-", lw=2.1, label="Δρ_eff (%)")
    axes[1, 0].plot(dts, [r["dm_vs_0.1s_pct"] for r in rows], "^-", lw=2.1, label="Δm (%)")
    axes[1, 0].plot(dts, [r["dq_vs_0.1s_pct"] for r in rows], "d--", lw=2.0, label="Δq_w (%)")
    axes[1, 0].axhline(0.0, color="k", lw=1.0, ls=":")
    axes[1, 0].axhspan(-3.0, 3.0, color="lightgreen", alpha=0.25, label="±3% Tolerance Band")
    axes[1, 0].set_title("(c) Relative Deviation at t = 600 s vs. dt = 0.10 s")
    axes[1, 0].set_xlabel("Time Step Δt (s)"); axes[1, 0].set_ylabel("Relative Deviation (%)")
    axes[1, 0].grid(True, alpha=0.3); axes[1, 0].legend(fontsize=8.0)

    # (d) GPU 吞吐与显存扩展
    nc = np.array([p["n_cells"] for p in scaling_points])
    ms = np.array([p["ms_per_step"] for p in scaling_points])
    vr = np.array([p["vram_gb"] for p in scaling_points])
    ax_s = axes[1, 1]
    ax_s.loglog(nc, ms, "o-", lw=2.2, color="tab:blue", label="Step wall time (ms/step)")
    ax_s.set_xlabel("Total Hex-Prism Cells N_cells")
    ax_s.set_ylabel("Wall Time per Step (ms)", color="tab:blue")
    ax_s.tick_params(axis="y", labelcolor="tab:blue")
    ax_s.grid(True, which="both", alpha=0.3)
    ax_v = ax_s.twinx()
    ax_v.loglog(nc, vr, "s--", lw=2.0, color="tab:red", label="Peak VRAM (GB)")
    ax_v.set_ylabel("Peak GPU VRAM (GB)", color="tab:red")
    ax_v.tick_params(axis="y", labelcolor="tab:red")
    ax_s.set_title("(d) Single-GPU Scaling (21.6k → 24.97M Cells, RTX 4090)")

    fig.suptitle("Phase 2.3: Temporal Independence & Single-GPU Performance Scaling", fontsize=12)
    fig.savefig(fig_dir / "phase2_03_timestep_and_scaling.png", dpi=180)
    plt.close(fig)
    print(f"\nPhase 2.3 图件与数据已归档至: {fig_dir} 与 {res_dir}", flush=True)


if __name__ == "__main__":
    main()
