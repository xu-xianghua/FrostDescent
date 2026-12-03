#!/usr/bin/env python3
"""
phase3_02_thermodynamic_map.py
论文 Phase 3 矩阵 A（环境热力学参数图谱，严格无融化干结霜区间 T_amb = +5.0 °C）：
在 1.50 × 1.50 × 2.00 mm、20 μm 正六棱柱（56.7 万单元）与 Phase 1 定型零调参模型
（hex_prism + VRH 导热 + Bruggeman 扩散 + z>h_max 自洽补偿边界层 + Hermes 局部闭合）下，
正交扫描三组热力学参数（共 8 个 900 s 独立工况）：
  1. 壁温扫描: T_w = -10 / -15 / -20 / -25 °C (RH=75%, h_conv=25)
  2. 湿度扫描: RH  = 60% / 75% / 90%           (T_w=-15°C, h_conv=25)
  3. 对流扫描: h_conv = 15 / 25 / 40 W/(m²·K)  (T_w=-15°C, RH=75%)

全程校验最高霜尖温度 T_tip_max < -1.0 °C，确保零融化干凝华适用边界。

输出固定写入：
- paper/figures/phase3_02_thermodynamic_map.png
- paper/figures/phase3_02_k_macro_and_profiles.png
- paper/results/phase3_02_summary.json
- paper/results/phase3_02_summary.csv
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


def lee1994_k(rho):
    return 0.132 + 3.13e-4 * rho + 1.6e-7 * (rho ** 2)


def yonko_sepsy_k(rho):
    return 0.02422 + 7.214e-4 * rho + 1.1797e-6 * (rho ** 2)


def run_case(case_id: str, T_wall_C: float, rh_amb: float, h_conv: float, T_amb_C: float = 5.0, total_time: float = 900.0, dt: float = 0.50):
    lx_mm, ly_mm, lz_mm = 1.50, 1.50, 2.00
    dx_um = 20.0
    dz = dx_um * 1e-6
    d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
    dy_row = 0.5 * np.sqrt(3.0) * d_cc
    nx = int(round((lx_mm * 1e-3) / d_cc))
    ny = int(round((ly_mm * 1e-3) / dy_row))
    nz = int(round((lz_mm * 1e-3) / dz))

    cfg = ColdWall3DConfig(
        grid_type="hex_prism", lx_mm=lx_mm, ly_mm=ly_mm, lz_mm=lz_mm, dx_um=dx_um,
        T_wall_C=T_wall_C, T_amb_C=T_amb_C, rh_amb=rh_amb, h_conv=h_conv,
        nuclei_grid_n=3, threshold_mode="hermes", thermal_conductivity_mode="vrh",
    )
    solver = GPUBoxFrostSolver(
        nx=nx, ny=ny, nz=nz, dx=d_cc, dy=dy_row, dz=dz,
        T_wall=T_wall_C + 273.15, T_amb=T_amb_C + 273.15,
        rh_amb=rh_amb, h_conv=h_conv,
        threshold_mode="hermes", grid_type="hex_prism",
        thermal_conductivity_mode="vrh",
        diffusion_model="bruggeman",
        boundary_resistance_mode="compensated",
        pcg_tol=1e-6, pcg_check_every=10,
    )
    X, Y, Z = solver.get_cell_centers()
    solver.set_initial_phi(build_initial_phi(cfg, nx, ny, nz, d_cc, centers_xyz_m=(X, Y, Z)))

    n_steps = int(round(total_time / dt))
    rec_every = max(1, int(round(15.0 / dt)))
    hist = []
    max_tip_T_ever = -999.0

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
            if bool(cp.any(any_f).item()):
                Ts_C = float(cp.mean(T_top[any_f]).item()) - 273.15
                T_tip_max = float(cp.max(T_top[any_f]).item()) - 273.15
            else:
                Ts_C, T_tip_max = T_wall_C, T_wall_C
            max_tip_T_ever = max(max_tip_T_ever, T_tip_max)

            dT_frost = max(Ts_C - T_wall_C, 0.2)
            R_frost = dT_frost / max(m["q_wall_W_m2"], 1.0)
            k_macro = m["q_wall_W_m2"] * (m["mean_thickness_mm"] * 1e-3) / dT_frost if m["mean_thickness_mm"] > 0.05 else 0.0
            hist.append({
                "t": step * dt,
                "h_avg": m["mean_thickness_mm"],
                "h_max": m["max_thickness_mm"],
                "rho_eff": m["mean_frost_density_kg_m3"],
                "m_g_m2": m["mass_per_area_kg_m2"] * 1000.0,
                "q_w": m["q_wall_W_m2"],
                "Ts_C": Ts_C,
                "T_tip_max_C": T_tip_max,
                "R_frost": R_frost,
                "k_macro": k_macro,
            })

    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0

    phi_h, _, _ = solver.get_fields_host()
    frost_cond_rho = np.zeros(nz, dtype=np.float64)
    for k in range(nz):
        sl = phi_h[k]
        mk = sl >= 0.02
        if np.any(mk):
            frost_cond_rho[k] = float(np.mean(sl[mk]) * 917.0)

    mask_h = phi_h >= 0.02
    any_fh = np.any(mask_h, axis=0)
    rev_h = np.argmax(mask_h[::-1, :, :], axis=0)
    h_map = np.where(any_fh, (nz - 1 - rev_h + 1) * dz * 1000.0, 0.0)
    peak_iy = int(np.unravel_index(np.argmax(h_map), h_map.shape)[0])
    phi_xz = phi_h[:, peak_iy, :]

    f = hist[-1]
    print(
        f"  [{case_id:18s} | {wall_s:5.1f}s] h_avg={f['h_avg']:.3f}mm (max={f['h_max']:.2f}), "
        f"ρ={f['rho_eff']:5.1f} kg/m³, m={f['m_g_m2']:5.1f} g/m², "
        f"q_w={hist[0]['q_w']:.0f}->{f['q_w']:.0f} W/m², k_macro={f['k_macro']:.3f}, "
        f"T_tip_max={max_tip_T_ever:+.1f}°C",
        flush=True,
    )
    return {
        "case_id": case_id,
        "T_wall_C": T_wall_C,
        "rh_amb": rh_amb,
        "h_conv": h_conv,
        "T_amb_C": T_amb_C,
        "n_cells": nx * ny * nz,
        "wall_s": wall_s,
        "max_tip_T_ever": max_tip_T_ever,
        "hist": hist,
        "final": f,
        "zs_mm": (np.arange(nz) + 0.5) * dz * 1000.0,
        "frost_cond_rho": frost_cond_rho,
        "phi_xz": phi_xz,
    }


def main():
    fig_dir = PAPER_DIR / "figures"
    res_dir = PAPER_DIR / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    print("=== Phase 3A: 环境热力学参数图谱 (T_amb=+5°C 无融化干结霜, 20 μm Hex-Prism, t=900 s) ===", flush=True)
    specs = [
        ("Tw-10_RH75_h25", -10.0, 0.75, 25.0),
        ("Tw-15_RH75_h25", -15.0, 0.75, 25.0),
        ("Tw-20_RH75_h25", -20.0, 0.75, 25.0),
        ("Tw-25_RH75_h25", -25.0, 0.75, 25.0),
        ("Tw-15_RH60_h25", -15.0, 0.60, 25.0),
        ("Tw-15_RH90_h25", -15.0, 0.90, 25.0),
        ("Tw-15_RH75_h15", -15.0, 0.75, 15.0),
        ("Tw-15_RH75_h40", -15.0, 0.75, 40.0),
    ]

    results = {}
    rows = []
    for cid, Tw, rh, hc in specs:
        r = run_case(cid, Tw, rh, hc)
        results[cid] = r
        f = r["final"]
        rows.append({
            "case_id": cid,
            "T_wall_C": Tw,
            "T_amb_C": 5.0,
            "rh_amb": rh,
            "h_conv_W_m2K": hc,
            "wall_s": round(r["wall_s"], 1),
            "h_avg_mm": round(f["h_avg"], 4),
            "h_max_mm": round(f["h_max"], 4),
            "rho_eff_kg_m3": round(f["rho_eff"], 2),
            "m_g_m2": round(f["m_g_m2"], 2),
            "q_w_init_W_m2": round(r["hist"][0]["q_w"], 1),
            "q_w_final_W_m2": round(f["q_w"], 1),
            "q_w_drop_pct": round((f["q_w"] - r["hist"][0]["q_w"]) / r["hist"][0]["q_w"] * 100.0, 2),
            "Ts_final_C": round(f["Ts_C"], 2),
            "T_tip_max_ever_C": round(r["max_tip_T_ever"], 2),
            "R_frost_m2K_W": round(f["R_frost"], 5),
            "k_macro_W_mK": round(f["k_macro"], 4),
            "dry_growth_ok": r["max_tip_T_ever"] < -1.0,
        })

    with (res_dir / "phase3_02_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(rows, fp, indent=2, ensure_ascii=False)
    with (res_dir / "phase3_02_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # --- 图 1：3×3 参数扫描主图 (列: T_w / RH / h_conv; 行: h_avg / ρ_eff / q_w) ---
    fig, axes = plt.subplots(3, 3, figsize=(14.5, 10.5), sharex=True, constrained_layout=True)

    groups = [
        ("Wall Temp T_w (RH=75%, h=25)", [
            ("Tw-10_RH75_h25", "T_w = -10°C", "tab:blue"),
            ("Tw-15_RH75_h25", "T_w = -15°C", "tab:green"),
            ("Tw-20_RH75_h25", "T_w = -20°C", "tab:orange"),
            ("Tw-25_RH75_h25", "T_w = -25°C", "tab:red"),
        ]),
        ("Humidity RH (T_w=-15°C, h=25)", [
            ("Tw-15_RH60_h25", "RH = 60%", "tab:blue"),
            ("Tw-15_RH75_h25", "RH = 75%", "tab:green"),
            ("Tw-15_RH90_h25", "RH = 90%", "tab:red"),
        ]),
        ("Convection h_conv (T_w=-15°C, RH=75%)", [
            ("Tw-15_RH75_h15", "h_conv = 15", "tab:blue"),
            ("Tw-15_RH75_h25", "h_conv = 25", "tab:green"),
            ("Tw-15_RH75_h40", "h_conv = 40", "tab:red"),
        ]),
    ]

    for col_idx, (g_title, items) in enumerate(groups):
        for cid, lbl, col in items:
            h = results[cid]["hist"]
            ts = [x["t"] for x in h]
            axes[0, col_idx].plot(ts, [x["h_avg"] for x in h], lw=2.1, color=col, label=lbl)
            axes[1, col_idx].plot(ts, [x["rho_eff"] for x in h], lw=2.1, color=col, label=lbl)
            axes[2, col_idx].plot(ts, [x["q_w"] for x in h], lw=2.1, color=col, label=lbl)

        axes[0, col_idx].set_title(g_title, fontsize=10.5)
        axes[0, col_idx].legend(fontsize=8.2)
        axes[2, col_idx].set_xlabel("Time (s)")
        for row_idx in range(3):
            axes[row_idx, col_idx].grid(True, alpha=0.3)

    axes[0, 0].set_ylabel("Mean Thickness h_avg (mm)")
    axes[1, 0].set_ylabel("Effective Density ρ_eff (kg/m³)")
    axes[2, 0].set_ylabel("Cold-Wall Heat Flux q_w (W/m²)")
    fig.suptitle("Phase 3A: 3D Dry-Growth Frosting Thermodynamic Map (T_amb = +5°C, 20 μm Hex-Prism, t = 900 s)", fontsize=12.5)
    fig.savefig(fig_dir / "phase3_02_thermodynamic_map.png", dpi=180)
    plt.close(fig)

    # --- 图 2：宏观有效导热 k_macro(ρ) + 纵向干结霜密度剖面 + 热阻 + 典型截面 ---
    fig = plt.figure(figsize=(13.6, 8.8))
    gs = fig.add_gridspec(2, 4, wspace=0.35, hspace=0.34, left=0.06, right=0.96, top=0.91, bottom=0.08)

    # (a) k_macro vs rho_eff 与经典关联式对比
    ax_k = fig.add_subplot(gs[0, 0:2])
    rhos_line = np.linspace(30.0, 200.0, 100)
    ax_k.plot(rhos_line, lee1994_k(rhos_line), "k--", lw=1.6, label="Lee et al. (1994)")
    ax_k.plot(rhos_line, yonko_sepsy_k(rhos_line), "k:", lw=1.6, label="Yonko & Sepsy (1967)")
    for row in rows:
        ax_k.scatter([row["rho_eff_kg_m3"]], [row["k_macro_W_mK"]], s=75, zorder=5, label=row["case_id"])
    ax_k.set_title("3D Macroscopic Conductivity k_macro vs. Density (t = 900 s)")
    ax_k.set_xlabel("Effective Frost Density ρ_eff (kg/m³)")
    ax_k.set_ylabel("k_macro (W/(m·K))")
    ax_k.grid(True, alpha=0.3)
    ax_k.legend(fontsize=7.0, ncol=2)

    # (b) 纵向霜柱本体密度剖面 (验证无融化底密上疏)
    ax_p = fig.add_subplot(gs[0, 2:4])
    for cid, lbl, col in groups[0][1]:
        r = results[cid]
        ax_p.plot(r["frost_cond_rho"], r["zs_mm"], lw=2.2, color=col, label=f"{lbl} (T_tip={r['max_tip_T_ever']:.1f}°C)")
    ax_p.set_title("Vertical Frost-Body Density ρ_body(z) (Pure Dry Growth)")
    ax_p.set_xlabel("Density Inside Frost Columns (kg/m³)")
    ax_p.set_ylabel("Height z (mm)")
    ax_p.grid(True, alpha=0.3)
    ax_p.legend(fontsize=8.2)

    # (c) 典型 x-z 截面对比: T_w = -10°C vs T_w = -25°C
    for idx, (cid, ttl) in enumerate([
        ("Tw-10_RH75_h25", "x-z Slice: T_w = -10°C (Dense & Smooth)"),
        ("Tw-25_RH75_h25", "x-z Slice: T_w = -25°C (Tall & Porous)"),
    ]):
        ax_s = fig.add_subplot(gs[1, idx * 2 : (idx + 1) * 2])
        r = results[cid]
        im = ax_s.imshow(
            r["phi_xz"] * 917.0, origin="lower", extent=[0, 1.50, 0, 2.00],
            aspect="equal", cmap="Blues", vmin=0.0, vmax=260.0,
        )
        ax_s.set_title(f"{ttl}\nh={r['final']['h_avg']:.2f}mm, ρ={r['final']['rho_eff']:.0f} kg/m³, T_tip={r['max_tip_T_ever']:.1f}°C", fontsize=9.2)
        ax_s.set_xlabel("x (mm)")
        ax_s.set_ylabel("z (mm)")
        fig.colorbar(im, ax=ax_s, shrink=0.82, label="ρ (kg/m³)")

    fig.suptitle("Phase 3A Synthesis: Macroscopic Conductivity, Dry-Growth Density Profiles & 3D Morphologies", fontsize=12)
    fig.savefig(fig_dir / "phase3_02_k_macro_and_profiles.png", dpi=180)
    plt.close(fig)
    print(f"\nPhase 3A 图件与摘要已归档至: {fig_dir} 与 {res_dir}", flush=True)


if __name__ == "__main__":
    main()
