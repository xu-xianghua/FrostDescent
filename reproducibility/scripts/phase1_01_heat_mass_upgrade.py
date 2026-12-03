#!/usr/bin/env python3
"""
phase1_01_heat_mass_upgrade.py
论文 Phase 1.1 可重复验证脚本：
1. 对比物理升级前 (series + linear) vs. 升级后 (compensated + bruggeman) 在 T_w=-15°C 下的 q_w(t), h(t), ρ_eff(t) 与 ρ_f(z)；
2. 在 Hermes et al. (2009, Exp. Therm. Fluid Sci. 33: 371-379) 实验工况区间
   (T_amb=16°C, RH=80%, h_conv=20 W/(m²·K), T_w=-5/-10/-15°C, t=900 s) 下检验 3D Hex-Prism 预测表现。

输出固定写入：
- paper/figures/phase1_01_heat_mass_validation.png
- paper/results/phase1_01_summary.json
- paper/results/phase1_01_summary.csv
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


def lee1994_k_frost(rho_f: float) -> float:
    return 0.132 + 3.13e-4 * rho_f + 1.6e-7 * (rho_f ** 2)


def hermes2009_rho(Ts_C: float, Tw_C: float) -> float:
    return float(207.0 * np.exp(0.266 * Ts_C - 0.0615 * Tw_C))


def run_case(
    T_wall_C: float,
    T_amb_C: float = 16.0,
    rh_amb: float = 0.80,
    h_conv: float = 20.0,
    dx_um: float = 30.0,
    lz_mm: float = 2.0,
    total_time: float = 900.0,
    dt: float = 0.50,
    diffusion_model: str = "bruggeman",
    boundary_resistance_mode: str = "compensated",
):
    dz = dx_um * 1e-6
    d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
    dy = 0.5 * np.sqrt(3.0) * d_cc
    lx_mm, ly_mm = 1.50, 1.50
    nx = int(round((lx_mm * 1e-3) / d_cc))
    ny = int(round((ly_mm * 1e-3) / dy))
    nz = int(round((lz_mm * 1e-3) / dz))

    cfg = ColdWall3DConfig(
        grid_type="hex_prism", lx_mm=lx_mm, ly_mm=ly_mm, lz_mm=lz_mm, dx_um=dx_um,
        T_wall_C=T_wall_C, T_amb_C=T_amb_C, rh_amb=rh_amb, h_conv=h_conv,
        threshold_mode="hermes",
    )
    solver = GPUBoxFrostSolver(
        nx=nx, ny=ny, nz=nz, dx=d_cc, dy=dy, dz=dz,
        T_wall=T_wall_C + 273.15, T_amb=T_amb_C + 273.15,
        rh_amb=rh_amb, h_conv=h_conv,
        threshold_mode="hermes", grid_type="hex_prism",
        diffusion_model=diffusion_model,
        boundary_resistance_mode=boundary_resistance_mode,
        pcg_tol=1e-6, pcg_check_every=10,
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
            mask = solver.phi >= 0.02
            any_f = cp.any(mask, axis=0)
            rev_idx = cp.argmax(mask[::-1, :, :], axis=0)
            top_iz = cp.where(any_f, nz - 1 - rev_idx, 0)
            T_top = cp.take_along_axis(solver.T, top_iz[None, :, :], axis=0)[0]
            Ts_C = float(cp.mean(T_top[any_f]).item()) - 273.15 if bool(cp.any(any_f).item()) else T_wall_C
            dT_frost = max(Ts_C - T_wall_C, 0.2)
            k_macro = m["q_wall_W_m2"] * (m["mean_thickness_mm"] * 1e-3) / dT_frost if m["mean_thickness_mm"] > 0.05 else 0.0
            hist.append({
                "t": step * dt,
                "h_avg": m["mean_thickness_mm"],
                "h_max": m["max_thickness_mm"],
                "rho_eff": m["mean_frost_density_kg_m3"],
                "m_g_m2": m["mass_per_area_kg_m2"] * 1000.0,
                "q_w": m["q_wall_W_m2"],
                "Ts_C": Ts_C,
                "k_macro": k_macro,
                "profile_z": m["density_profile_z"],
            })

    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0
    zs_mm = (np.arange(nz) + 0.5) * dz * 1000.0
    return {"hist": hist, "final": hist[-1], "zs_mm": zs_mm, "wall_s": wall_s, "n_cells": nx * ny * nz}


def main():
    fig_dir = PAPER_DIR / "figures"
    res_dir = PAPER_DIR / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    print("=== Phase 1.1: 边界层自洽补偿 + Bruggeman 曲折度扩散验证 ===")
    r_old = run_case(-15.0, diffusion_model="linear", boundary_resistance_mode="series")
    r_new = run_case(-15.0, diffusion_model="bruggeman", boundary_resistance_mode="compensated")

    temp_res = {}
    summary_rows = []

    def make_row(case_id: str, Tw: float, mode: str, r: dict) -> dict:
        f = r["final"]
        rho_h = hermes2009_rho(f["Ts_C"], Tw)
        k_lee = lee1994_k_frost(f["rho_eff"])
        return {
            "case_id": case_id,
            "T_wall_C": Tw,
            "model_mode": mode,
            "n_cells": r["n_cells"],
            "wall_s": round(r["wall_s"], 2),
            "h_avg_mm": round(f["h_avg"], 4),
            "h_max_mm": round(f["h_max"], 4),
            "rho_eff_kg_m3": round(f["rho_eff"], 2),
            "rho_hermes_kg_m3": round(rho_h, 2),
            "rho_err_pct": round((f["rho_eff"] - rho_h) / rho_h * 100.0, 2),
            "Ts_C": round(f["Ts_C"], 2),
            "m_g_m2": round(f["m_g_m2"], 2),
            "q_w_init_W_m2": round(r["hist"][0]["q_w"], 1),
            "q_w_final_W_m2": round(f["q_w"], 1),
            "k_macro_W_mK": round(f["k_macro"], 4),
            "k_lee94_W_mK": round(k_lee, 4),
        }

    summary_rows.append(make_row("old_Tw-15C", -15.0, "series+linear", r_old))
    for Tw in (-5.0, -10.0, -15.0):
        r = r_new if Tw == -15.0 else run_case(Tw)
        temp_res[Tw] = r
        row = make_row(f"new_Tw{int(Tw)}C", Tw, "compensated+bruggeman", r)
        summary_rows.append(row)
        print(
            f"  {row['case_id']:12s} [{row['wall_s']:5.2f}s] h_avg={row['h_avg_mm']:.3f}mm, "
            f"ρ_sim={row['rho_eff_kg_m3']:5.1f} vs ρ_Hermes={row['rho_hermes_kg_m3']:5.1f} ({row['rho_err_pct']:+.1f}%), "
            f"q_w={row['q_w_init_W_m2']:.0f}->{row['q_w_final_W_m2']:.0f} W/m², k_macro={row['k_macro_W_mK']:.3f}"
        )

    # 保存结构化摘要 JSON 与 CSV
    with (res_dir / "phase1_01_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary_rows, fp, indent=2, ensure_ascii=False)
    with (res_dir / "phase1_01_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # 绘制四联图
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2), constrained_layout=True)

    axes[0, 0].plot([h["t"] for h in r_old["hist"]], [h["q_w"] for h in r_old["hist"]], "--", lw=2.0, color="gray", label="Old (series+linear, -15°C)")
    for Tw, col in ((-5.0, "tab:blue"), (-10.0, "tab:green"), (-15.0, "tab:red")):
        r = temp_res[Tw]
        axes[0, 0].plot([h["t"] for h in r["hist"]], [h["q_w"] for h in r["hist"]], lw=2.2, color=col, label=f"New (comp+Brug, {Tw:.0f}°C)")
    axes[0, 0].set_title("Cold-Wall Heat Flux q_w(t): Decay vs. Old Series Artifact")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("q_w (W/m²)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8.5)

    axes[0, 1].plot([h["t"] for h in r_old["hist"]], [h["h_avg"] for h in r_old["hist"]], "--", lw=2.0, color="gray", label="Old (-15°C)")
    for Tw, col in ((-5.0, "tab:blue"), (-10.0, "tab:green"), (-15.0, "tab:red")):
        r = temp_res[Tw]
        axes[0, 1].plot([h["t"] for h in r["hist"]], [h["h_avg"] for h in r["hist"]], lw=2.2, color=col, label=f"New ({Tw:.0f}°C)")
    axes[0, 1].set_title("Mean Frost Thickness h_avg(t) (Hermes 2009 Envelope)")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("h_avg (mm)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=8.5)

    axes[1, 0].plot([h["t"] for h in r_old["hist"]], [h["rho_eff"] for h in r_old["hist"]], "--", lw=2.0, color="gray", label="Old (-15°C)")
    for Tw, col in ((-5.0, "tab:blue"), (-10.0, "tab:green"), (-15.0, "tab:red")):
        r = temp_res[Tw]
        f = r["final"]
        axes[1, 0].plot([h["t"] for h in r["hist"]], [h["rho_eff"] for h in r["hist"]], lw=2.2, color=col, label=f"New ({Tw:.0f}°C)")
        axes[1, 0].scatter([900.0], [hermes2009_rho(f["Ts_C"], Tw)], color=col, marker="*", s=110, zorder=5)
    axes[1, 0].scatter([], [], color="black", marker="*", s=90, label="Hermes(2009) ρ_f(Ts, Tw)")
    axes[1, 0].set_title("Effective Density ρ_eff(t) vs. Hermes(2009) Correlation")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("Density (kg/m³)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=8.5)

    axes[1, 1].plot(r_old["final"]["profile_z"], r_old["zs_mm"], "--", lw=2.0, color="gray", label="Old (-15°C, linear D)")
    for Tw, col in ((-5.0, "tab:blue"), (-10.0, "tab:green"), (-15.0, "tab:red")):
        r = temp_res[Tw]
        axes[1, 1].plot(r["final"]["profile_z"], r["zs_mm"], lw=2.2, color=col, label=f"New ({Tw:.0f}°C, Bruggeman D)")
    axes[1, 1].set_title("Vertical Density Profile ρ_f(z) at t = 900 s")
    axes[1, 1].set_xlabel("Horizontal-average density (kg/m³)")
    axes[1, 1].set_ylabel("Height z (mm)")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=8.5)

    fig.suptitle("Phase 1.1: Boundary-Layer Compensation + Bruggeman Tortuosity Diffusion", fontsize=12)
    out_png = fig_dir / "phase1_01_heat_mass_validation.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"已归档至: {out_png} 与 {res_dir}")


if __name__ == "__main__":
    main()
