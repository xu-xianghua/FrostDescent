#!/usr/bin/env python3
"""
phase4_02_conductivity_attribution.py
论文评审回应补充（Point 3 — 局部本构选择 vs. 3D 几何效应对 k_macro ≈ 1.237 k_YS67 的归因分解）：
1) 在定型干结霜基准工况 (20 μm hex_prism, 1.5×1.5×2.0 mm, 567,000 单元,
   T_w = -15 °C, T_amb = +5 °C, RH = 75%, h_conv = 25 W/(m²·K), t = 900 s) 下，
   同口径对比 4 种局部导热闭合 (vrh / maxwell / emt / lee1994)；
2) 将 3D 反演宏观有效导热 k_macro 与均质场 k_VRH(φ̄=ρ_eff/917)、Maxwell-Eucken、Bruggeman EMT，
   以及经典实验关联式 Yonko & Sepsy (1967)、Ostin & Andersson (1991)、Lee et al. (1994) 同场对照，
   定量厘清“局部连通骨架模型选择”与“三维孔隙分层/粗糙表面几何效应”各自的贡献。

输出固定写入：
- paper/figures/phase4_02_conductivity_attribution.png
- paper/results/phase4_02_summary.json
- paper/results/phase4_02_summary.csv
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


K_ICE, K_GAS, RHO_ICE = 2.2, 0.026, 917.0


def k_vrh_local(rho):
    phi = np.asarray(rho) / RHO_ICE
    k_par = phi * K_ICE + (1.0 - phi) * K_GAS
    k_ser = 1.0 / (phi / K_ICE + (1.0 - phi) / K_GAS)
    return 0.5 * (k_par + k_ser)


def k_maxwell_local(rho):
    phi = np.asarray(rho) / RHO_ICE
    num = K_ICE + 2.0 * K_GAS + 2.0 * phi * (K_ICE - K_GAS)
    den = K_ICE + 2.0 * K_GAS - phi * (K_ICE - K_GAS)
    return K_GAS * (num / den)


def k_emt_local(rho):
    phi = np.asarray(rho) / RHO_ICE
    b = (3.0 * phi - 1.0) * K_ICE + (3.0 * (1.0 - phi) - 1.0) * K_GAS
    return 0.25 * (b + np.sqrt(np.maximum(b * b + 8.0 * K_ICE * K_GAS, 0.0)))


def k_ys67(rho):
    r = np.asarray(rho)
    return 0.02422 + 7.214e-4 * r + 1.1797e-6 * (r ** 2)


def k_ostin91(rho):
    # Ostin & Andersson (1991) Int. J. Heat Mass Transfer: k = -8.71e-3 + 4.39e-4*rho + 1.05e-6*rho^2
    r = np.asarray(rho)
    return -8.71e-3 + 4.39e-4 * r + 1.05e-6 * (r ** 2)


def k_lee94(rho):
    r = np.asarray(rho)
    return 0.132 + 3.13e-4 * r + 1.6e-7 * (r ** 2)


def run_dry_kmode(k_mode: str, total_time: float = 900.0, dt: float = 0.50):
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
        nuclei_grid_n=3, threshold_mode="hermes", thermal_conductivity_mode=k_mode,
    )
    solver = GPUBoxFrostSolver(
        nx=nx, ny=ny, nz=nz, dx=d_cc, dy=dy_row, dz=dz,
        T_wall=-15.0 + 273.15, T_amb=5.0 + 273.15,
        rh_amb=0.75, h_conv=25.0,
        threshold_mode="hermes", grid_type="hex_prism",
        thermal_conductivity_mode=k_mode, diffusion_model="bruggeman",
        boundary_resistance_mode="compensated", pcg_tol=1e-6, pcg_check_every=10,
    )
    X, Y, Z = solver.get_cell_centers()
    solver.set_initial_phi(build_initial_phi(cfg, nx, ny, nz, d_cc, centers_xyz_m=(X, Y, Z)))

    n_steps = int(round(total_time / dt))
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    max_tip_T = -999.0
    for step in range(1, n_steps + 1):
        solver.step(dt)
        if step % 60 == 0 or step == n_steps:
            mask = solver.phi >= 0.02
            any_f = cp.any(mask, axis=0)
            if bool(cp.any(any_f).item()):
                rev_idx = cp.argmax(mask[::-1, :, :], axis=0)
                top_iz = cp.where(any_f, nz - 1 - rev_idx, 0)
                T_top = cp.take_along_axis(solver.T, top_iz[None, :, :], axis=0)[0]
                max_tip_T = max(max_tip_T, float(cp.max(T_top[any_f]).item()) - 273.15)
    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0

    m = solver.compute_metrics()
    mask = solver.phi >= 0.02
    any_f = cp.any(mask, axis=0)
    rev_idx = cp.argmax(mask[::-1, :, :], axis=0)
    top_iz = cp.where(any_f, nz - 1 - rev_idx, 0)
    T_top = cp.take_along_axis(solver.T, top_iz[None, :, :], axis=0)[0]
    Ts_C = float(cp.mean(T_top[any_f]).item()) - 273.15
    dT = max(Ts_C - (-15.0), 0.1)
    h_avg_m = m["mean_thickness_mm"] * 1e-3
    q_w = m["q_wall_W_m2"]
    rho_eff = m["mean_frost_density_kg_m3"]
    k_macro = q_w * h_avg_m / dT

    if k_mode == "vrh":
        k_homog = float(k_vrh_local(rho_eff))
    elif k_mode == "maxwell":
        k_homog = float(k_maxwell_local(rho_eff))
    elif k_mode == "emt":
        k_homog = float(k_emt_local(rho_eff))
    else:
        k_homog = float(k_lee94(rho_eff))

    return {
        "k_mode": k_mode,
        "wall_s": round(wall_s, 2),
        "T_tip_max_C": round(max_tip_T, 2),
        "h_avg_mm": round(m["mean_thickness_mm"], 4),
        "rho_eff_kg_m3": round(rho_eff, 2),
        "m_g_m2": round(m["mass_per_area_kg_m2"] * 1000.0, 2),
        "Ts_C": round(Ts_C, 2),
        "q_w_W_m2": round(q_w, 1),
        "k_macro_W_mK": round(k_macro, 4),
        "k_homog_cell_law_W_mK": round(k_homog, 4),
        "geom_ratio_k_macro_over_k_homog": round(k_macro / max(k_homog, 1e-6), 4),
        "k_YS67_W_mK": round(float(k_ys67(rho_eff)), 4),
        "k_macro_over_YS67": round(k_macro / float(k_ys67(rho_eff)), 4),
    }


def main():
    fig_dir = PAPER_DIR / "figures"
    res_dir = PAPER_DIR / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    print("=== Phase 4.2: 纯干结霜下局部导热本构 vs. 3D 几何效应归因分析 ===", flush=True)
    rows = []
    for km in ("maxwell", "emt", "vrh", "lee1994"):
        r = run_dry_kmode(km)
        rows.append(r)
        print(
            f"  [{km:7s} | {r['wall_s']:4.1f}s | Ttip={r['T_tip_max_C']:+.1f}°C] "
            f"h={r['h_avg_mm']:.3f}mm, ρ={r['rho_eff_kg_m3']:.1f}, q_w={r['q_w_W_m2']:.1f}, "
            f"k_macro={r['k_macro_W_mK']:.4f} vs k_homog={r['k_homog_cell_law_W_mK']:.4f} (ratio={r['geom_ratio_k_macro_over_k_homog']:.3f}), "
            f"YS67={r['k_YS67_W_mK']:.4f}",
            flush=True,
        )

    # 读取已有 9 组 900s VRH 3D 点 (Phase 3A + Phase 3C)
    with (res_dir / "phase3_02_summary.json").open("r", encoding="utf-8") as fp:
        p3a = json.load(fp)
    with (res_dir / "phase3_04_summary.json").open("r", encoding="utf-8") as fp:
        p3c = json.load(fp)
    vrh_pts = list(p3a) + [{
        "rho_eff_kg_m3": p3c["final"]["rho_eff_kg_m3"],
        "k_macro_W_mK": p3c["final"]["k_macro_W_mK"],
    }]
    vrh_rhos = np.array([p["rho_eff_kg_m3"] for p in vrh_pts])
    vrh_kmac = np.array([p["k_macro_W_mK"] for p in vrh_pts])
    vrh_khom = k_vrh_local(vrh_rhos)
    mean_geom_ratio = float(np.mean(vrh_kmac / vrh_khom))
    mean_ys_ratio = float(np.mean(vrh_kmac / k_ys67(vrh_rhos)))

    summary = {
        "dry_baseline_kmode_comparison": rows,
        "vrh_9cases_mean_k_macro_over_k_homog_VRH": round(mean_geom_ratio, 4),
        "vrh_9cases_mean_k_macro_over_YS67": round(mean_ys_ratio, 4),
    }
    with (res_dir / "phase4_02_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    with (res_dir / "phase4_02_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(
        f"\n  [9组VRH干结霜汇总] k_macro / k_homog_VRH(ρ_eff) = {mean_geom_ratio:.3f} "
        f"| k_macro / k_YS67 = {mean_ys_ratio:.3f}",
        flush=True,
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True)
    rho_g = np.linspace(38.0, 120.0, 200)
    axes[0].plot(rho_g, k_lee94(rho_g), "r-.", lw=1.8, label="Lee et al. (1994) Exp. Corr.")
    axes[0].plot(rho_g, k_vrh_local(rho_g), "b-", lw=2.0, label="Local VRH Law k_VRH(φ̄)")
    axes[0].plot(rho_g, k_ys67(rho_g), "k--", lw=1.8, label="Yonko & Sepsy (1967) Exp. Corr.")
    rho_oa = rho_g[rho_g >= 80.0]
    axes[0].plot(rho_oa, k_ostin91(rho_oa), color="purple", ls=":", lw=1.8, label="Ostin & Andersson (1991, ρ≥80)")
    axes[0].plot(rho_g, k_maxwell_local(rho_g), color="gray", ls="--", lw=1.6, label="Maxwell-Eucken / EMT (φ < φ_c)")
    axes[0].scatter(vrh_rhos, vrh_kmac, color="darkorange", edgecolors="k", s=70, zorder=6, label="3D VRH Dry-Growth k_macro (9 runs)")
    for r in rows:
        if r["k_mode"] != "vrh":
            axes[0].scatter([r["rho_eff_kg_m3"]], [r["k_macro_W_mK"]], marker="D", s=65, zorder=7, label=f"3D {r['k_mode']} baseline")
    axes[0].set_title("(a) Cell Constitutive Bounds vs. Experimental Scatter & 3D k_macro")
    axes[0].set_xlabel("Effective Frost Density ρ_eff (kg/m³)")
    axes[0].set_ylabel("Thermal Conductivity k (W/(m·K))")
    axes[0].set_ylim(0.02, 0.20)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.3, loc="upper left")

    modes = [r["k_mode"] for r in rows]
    xp = np.arange(len(modes))
    bw = 0.34
    axes[1].bar(xp - bw / 2, [r["k_homog_cell_law_W_mK"] for r in rows], width=bw, color="steelblue", label="Homogeneous Law k(ρ_eff)")
    axes[1].bar(xp + bw / 2, [r["k_macro_W_mK"] for r in rows], width=bw, color="darkorange", label="Inverted 3D k_macro")
    axes[1].axhline(k_ys67(58.63), color="k", ls="--", lw=1.4, label=f"YS67 at 58.6 kg/m³ ({k_ys67(58.63):.3f})")
    axes[1].axhline(k_lee94(58.63), color="r", ls="-.", lw=1.4, label=f"Lee94 at 58.6 kg/m³ ({k_lee94(58.63):.3f})")
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(modes)
    axes[1].set_title("(b) Local Law vs. Inverted 3D k_macro (T_w=-15°C, T_amb=+5°C)")
    axes[1].set_ylabel("Thermal Conductivity (W/(m·K))")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.0)

    fig.suptitle("Phase 4.2: Disentangling Local Constitutive Selection (VRH) from 3D Geometric Effects", fontsize=11.5)
    fig.savefig(fig_dir / "phase4_02_conductivity_attribution.png", dpi=180)
    plt.close(fig)
    print(f"Phase 4.2 已保存至 {fig_dir} 与 {res_dir}", flush=True)


if __name__ == "__main__":
    main()
