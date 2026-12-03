#!/usr/bin/env python3
"""
phase2_04_alpha_sensitivity.py
论文评审回应补充（Point 2 — Hertz-Knudsen 调节系数 α 敏感性与扩散控制区判定）：
在定型干结霜基准工况 (20 μm hex_prism, 1.5×1.5×2.0 mm, 567,000 单元,
T_w = -15 °C, T_amb = +5 °C, RH = 75%, h_conv = 25 W/(m²·K), t = 900 s) 下，
测试 Hertz-Knudsen 质量调节系数 α ∈ {0.005, 0.01, 0.05, 0.20, 1.00}
跨越 200 倍变化时对宏观结霜厚度、等效密度、总霜质量与冷壁热流的影响，
并计算局部动力学-扩散 Damköhler 数 Da = V_cell * c_i / (D_v * g_hex) 以定量证明模型处于扩散控制区。

输出固定写入：
- paper/figures/phase2_04_alpha_sensitivity.png
- paper/results/phase2_04_summary.json
- paper/results/phase2_04_summary.csv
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


def run_alpha(alpha_val: float, total_time: float = 900.0, dt: float = 0.50):
    lx_mm, ly_mm, lz_mm, dx_um = 1.50, 1.50, 2.00, 20.0
    dz = dx_um * 1e-6
    d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
    dy_row = 0.5 * np.sqrt(3.0) * d_cc
    nx = int(round((lx_mm * 1e-3) / d_cc))
    ny = int(round((ly_mm * 1e-3) / dy_row))
    nz = int(round((lz_mm * 1e-3) / dz))

    cfg = ColdWall3DConfig(
        grid_type="hex_prism", lx_mm=lx_mm, ly_mm=ly_mm, lz_mm=lz_mm, dx_um=dx_um,
        T_wall_C=-15.0, T_amb_C=5.0, rh_amb=0.75, h_conv=25.0,
        nuclei_grid_n=3, threshold_mode="hermes", thermal_conductivity_mode="vrh",
    )
    solver = GPUBoxFrostSolver(
        nx=nx, ny=ny, nz=nz, dx=d_cc, dy=dy_row, dz=dz,
        T_wall=-15.0 + 273.15, T_amb=5.0 + 273.15,
        rh_amb=0.75, h_conv=25.0,
        accommodation_coeff=alpha_val,
        threshold_mode="hermes", grid_type="hex_prism",
        thermal_conductivity_mode="vrh", diffusion_model="bruggeman",
        boundary_resistance_mode="compensated", pcg_tol=1e-6, pcg_check_every=10,
    )
    X, Y, Z = solver.get_cell_centers()
    solver.set_initial_phi(build_initial_phi(cfg, nx, ny, nz, d_cc, centers_xyz_m=(X, Y, Z)))

    # 单元尺度相变-扩散 Damköhler 数: Da_cell = (V * c_i) / (D_v * g_hex)
    T_ref = 265.0  # K (-8.15 °C 典型界面温度)
    vc = alpha_val * np.sqrt(solver.R_vapor * T_ref / (2.0 * np.pi)) * (solver.vol ** (2.0 / 3.0))
    k_diff_cell = solver.D_v * solver.g_hex
    da_cell = float(vc / k_diff_cell)

    n_steps = int(round(total_time / dt))
    rec_every = int(round(30.0 / dt))
    ts, hs, rhos, ms, qws = [], [], [], [], []
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        solver.step(dt)
        if step % rec_every == 0 or step == n_steps:
            m = solver.compute_metrics()
            ts.append(step * dt)
            hs.append(m["mean_thickness_mm"])
            rhos.append(m["mean_frost_density_kg_m3"])
            ms.append(m["mass_per_area_kg_m2"] * 1000.0)
            qws.append(m["q_wall_W_m2"])
    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0
    return {
        "alpha": alpha_val,
        "da_cell": da_cell,
        "wall_s": wall_s,
        "t": ts,
        "h_avg": hs,
        "rho_eff": rhos,
        "m": ms,
        "q_w": qws,
        "final": {
            "h_avg_mm": hs[-1],
            "rho_eff_kg_m3": rhos[-1],
            "m_g_m2": ms[-1],
            "q_w_W_m2": qws[-1],
        },
    }


def main():
    fig_dir = PAPER_DIR / "figures"
    res_dir = PAPER_DIR / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    alphas = (0.005, 0.01, 0.05, 0.20, 1.00)
    runs = {}
    print("=== Phase 2.4: Hertz-Knudsen 调节系数 α 敏感性测试 (T_w=-15°C, T_amb=+5°C, RH=75%, t=900 s) ===", flush=True)
    for a in alphas:
        runs[a] = run_alpha(a)
        f = runs[a]["final"]
        print(
            f"  [alpha={a:5.3f} | Da={runs[a]['da_cell']:6.1f} | {runs[a]['wall_s']:4.1f}s] "
            f"h={f['h_avg_mm']:.4f}mm, ρ={f['rho_eff_kg_m3']:.2f}, m={f['m_g_m2']:.2f} g/m², q_w={f['q_w_W_m2']:.1f}",
            flush=True,
        )

    ref = runs[0.05]["final"]
    rows = []
    for a in alphas:
        f = runs[a]["final"]
        row = {
            "alpha": a,
            "Da_cell": round(runs[a]["da_cell"], 2),
            "wall_s": round(runs[a]["wall_s"], 2),
            "h_avg_mm": round(f["h_avg_mm"], 4),
            "rho_eff_kg_m3": round(f["rho_eff_kg_m3"], 2),
            "m_g_m2": round(f["m_g_m2"], 2),
            "q_w_W_m2": round(f["q_w_W_m2"], 1),
            "dh_vs_0.05_pct": round((f["h_avg_mm"] - ref["h_avg_mm"]) / ref["h_avg_mm"] * 100.0, 3),
            "drho_vs_0.05_pct": round((f["rho_eff_kg_m3"] - ref["rho_eff_kg_m3"]) / ref["rho_eff_kg_m3"] * 100.0, 3),
            "dm_vs_0.05_pct": round((f["m_g_m2"] - ref["m_g_m2"]) / ref["m_g_m2"] * 100.0, 3),
            "dq_vs_0.05_pct": round((f["q_w_W_m2"] - ref["q_w_W_m2"]) / ref["q_w_W_m2"] * 100.0, 3),
        }
        rows.append(row)

    with (res_dir / "phase2_04_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(rows, fp, indent=2, ensure_ascii=False)
    with (res_dir / "phase2_04_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7), constrained_layout=True)
    x_a = [r["alpha"] for r in rows]
    axes[0].semilogx(x_a, [r["dh_vs_0.05_pct"] for r in rows], "o-", lw=2, label="Δh_avg (%)")
    axes[0].semilogx(x_a, [r["drho_vs_0.05_pct"] for r in rows], "s-", lw=2, label="Δρ_eff (%)")
    axes[0].semilogx(x_a, [r["dm_vs_0.05_pct"] for r in rows], "^-", lw=2, label="Δm (%)")
    axes[0].semilogx(x_a, [r["dq_vs_0.05_pct"] for r in rows], "d--", lw=2, label="Δq_w (%)")
    axes[0].axhspan(-1.0, 1.0, color="green", alpha=0.10, label="±1% Band")
    axes[0].axvline(0.05, color="k", ls=":", lw=1.2, label="Baseline α = 0.05")
    axes[0].set_title("(a) Deviation vs. Baseline α = 0.05 Across 200× Span")
    axes[0].set_xlabel("Accommodation Coefficient α")
    axes[0].set_ylabel("Relative Deviation at t = 900 s (%)")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8.2)

    for a in (0.01, 0.05, 0.20, 1.00):
        ls = "--" if a == 0.05 else "-"
        axes[1].plot(runs[a]["t"], runs[a]["m"], ls=ls, lw=2.0, label=f"α={a:g} (Da={runs[a]['da_cell']:.1f})")
    axes[1].set_title("(b) Diffusion-Limited Collapse of Frost Mass m(t)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Frost Mass per Area (g/m²)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.suptitle("Phase 2.4: Hertz–Knudsen Accommodation Coefficient α Sensitivity & Diffusion-Limited Proof", fontsize=11.5)
    fig.savefig(fig_dir / "phase2_04_alpha_sensitivity.png", dpi=180)
    plt.close(fig)
    print(f"Phase 2.4 已保存至 {fig_dir} 与 {res_dir}", flush=True)


if __name__ == "__main__":
    main()
