#!/usr/bin/env python3
"""
phase1_06_experimental_validation.py
论文评审回应补充（Point 1 — 与公开发表“原始实验时间序列散点”的直接对比验证）：
从 paper/data/external_experiments.csv（摘录自 Léoni et al., Int. J. Refrig. 2016 对原文献矢量图的数字化，
原始实验文献：Lee & Ro, ETFS 2002；Hermes et al., ETFS 2009 & Hermes, IJHMT 2012）读取原始实验点，
使用定型零特定工况调参模型 (20 μm hex_prism, vrh + bruggeman + compensated + hermes) 在与实验完全一致的环境条件
（由经典传热关联式直接计算 h_conv，不做参数反演拟合）下开展 3D 模拟直接叠加对比：

1. 纯亚冰点干结霜实验基准 — Lee & Ro (2002):
   T_a = +5.0 °C, RH = 56%, v = 0.35 m/s, L = 0.082 m, T_w = -15 °C & -20 °C (t = 0–6000 s)
   (由层流强迫+自然混合对流关联式 Nu = (Nu_f^3 + Nu_n^3)^(1/3) 直接导出 h_conv ≈ 9.3–9.5 W/(m²·K))

2. 经典水平冷板实验基准 — Hermes et al. (2009) / Hermes (2012):
   T_a = +16.0 °C, RH = 80%, v = 0.70 m/s, L = 0.10 m, T_w = -16 °C & -12 °C (t = 0–1800 s)
   (按层流平板/风洞试验段关联式 h_conv = 15.0 W/(m²·K) 运行，并透明标注高温环境霜尖接近 0 °C 结壳阈值边界)

输出固定写入：
- paper/figures/phase1_06_experimental_validation.png
- paper/results/phase1_06_summary.json
- paper/results/phase1_06_summary.csv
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


def calc_vertical_mixed_hconv(T_amb_C: float, T_wall_C: float, v_m_s: float, L_m: float) -> float:
    T_film = 0.5 * (T_amb_C + T_wall_C) + 273.15
    nu = 1.35e-5 * ((T_film / 273.15) ** 1.7)
    k_air = 0.0242 * ((T_film / 273.15) ** 0.85)
    Pr = 0.715
    Re = v_m_s * L_m / nu
    Nu_f = 0.664 * (Re ** 0.5) * (Pr ** (1.0 / 3.0))
    beta = 1.0 / T_film
    Gr = 9.81 * beta * abs(T_amb_C - T_wall_C) * (L_m ** 3) / (nu ** 2)
    Nu_n = 0.59 * ((Gr * Pr) ** 0.25)
    Nu_mix = ((Nu_f ** 3) + (Nu_n ** 3)) ** (1.0 / 3.0)
    return float(Nu_mix * k_air / L_m)


def load_exp_points(csv_path: Path):
    rows = []
    with csv_path.open("r", encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            rows.append({
                "source": r["source"],
                "T_amb_C": float(r["T_amb_C"]),
                "T_wall_C": float(r["T_wall_C"]),
                "rh_pct": float(r["rh_pct"]),
                "t_s": float(r["t_s"]),
                "h_mm": float(r["h_mm"]) if r["h_mm"] else None,
                "rho_kg_m3": float(r["rho_kg_m3"]) if r["rho_kg_m3"] else None,
            })
    return rows


def run_exp_case(T_wall_C: float, T_amb_C: float, rh_amb: float, h_conv: float, total_time: float, lz_mm: float, dx_um: float = 20.0, dt: float = 0.50, saturation_mode: str = "ice"):
    lx_mm, ly_mm = 1.50, 1.50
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
        thermal_conductivity_mode="vrh", diffusion_model="bruggeman",
        boundary_resistance_mode="compensated", saturation_mode=saturation_mode,
        pcg_tol=1e-6, pcg_check_every=10,
    )
    X, Y, Z = solver.get_cell_centers()
    solver.set_initial_phi(build_initial_phi(cfg, nx, ny, nz, d_cc, centers_xyz_m=(X, Y, Z)))

    n_steps = int(round(total_time / dt))
    rec_every = int(round(30.0 / dt))
    ts, hs, hmaxs, rhos, tip_Ts = [], [], [], [], []
    max_tip_T = -999.0
    t_hit_0C = None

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
            tip_val = float(cp.max(T_top[any_f]).item()) - 273.15 if bool(cp.any(any_f).item()) else T_wall_C
            max_tip_T = max(max_tip_T, tip_val)
            if t_hit_0C is None and tip_val >= -0.2:
                t_hit_0C = step * dt
            ts.append(step * dt)
            hs.append(m["mean_thickness_mm"])
            hmaxs.append(m["max_thickness_mm"])
            rhos.append(m["mean_frost_density_kg_m3"])
            tip_Ts.append(tip_val)
    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0
    return {
        "n_cells": nx * ny * nz,
        "wall_s": wall_s,
        "max_tip_T": max_tip_T,
        "t_hit_0C": t_hit_0C,
        "t": np.array(ts),
        "h_avg": np.array(hs),
        "h_max": np.array(hmaxs),
        "rho_eff": np.array(rhos),
    }


def eval_mape(sim_t, sim_y, exp_t, exp_y, tmax):
    pairs = [(t, y) for t, y in zip(exp_t, exp_y) if 60.0 <= t <= tmax and y > 1e-6]
    if not pairs:
        return None, 0
    et = np.array([p[0] for p in pairs])
    ey = np.array([p[1] for p in pairs])
    pred = np.interp(et, sim_t, sim_y)
    return float(np.mean(np.abs(pred - ey) / ey) * 100.0), len(pairs)


def main():
    fig_dir = PAPER_DIR / "figures"
    res_dir = PAPER_DIR / "results"
    exp_rows = load_exp_points(PAPER_DIR / "data/external_experiments.csv")

    print("=== Phase 1.6: 原始文献实验时间序列散点直接对比验证 ===", flush=True)
    summary = []

    # 1) Lee & Ro (2002): T_a = +5.0 °C, RH = 56%, v = 0.35 m/s, L = 0.082 m (t <= 6000 s)
    lee_res = {}
    for Tw in (-15.0, -20.0):
        hc = calc_vertical_mixed_hconv(5.0, Tw, 0.35, 0.082)
        for sat_mode in ("ice", "water"):
            r = run_exp_case(Tw, T_amb_C=5.0, rh_amb=0.56, h_conv=hc, total_time=6000.0, lz_mm=2.50, saturation_mode=sat_mode)
            lee_res[(Tw, sat_mode)] = r
            exp_h = [(x["t_s"], x["h_mm"]) for x in exp_rows if x["source"].startswith("LeeRo2002") and x["T_wall_C"] == Tw and x["h_mm"] is not None]
            exp_r = [(x["t_s"], x["rho_kg_m3"]) for x in exp_rows if x["source"].startswith("LeeRo2002") and x["T_wall_C"] == Tw and x["rho_kg_m3"] is not None]
            mape_h, nh = eval_mape(r["t"], r["h_avg"], [p[0] for p in exp_h], [p[1] for p in exp_h], 6000.0)
            mape_rho, nr = eval_mape(r["t"], r["rho_eff"], [p[0] for p in exp_r], [p[1] for p in exp_r], 6000.0)
            row = {
                "benchmark": "LeeRo2002_dry_growth", "saturation_mode": sat_mode,
                "T_amb_C": 5.0, "T_wall_C": Tw, "rh_pct": 56.0, "h_conv_W_m2K": round(hc, 2),
                "t_end_s": 6000.0, "wall_s": round(r["wall_s"], 1), "T_tip_max_C": round(r["max_tip_T"], 2),
                "h_sim_end_mm": round(float(r["h_avg"][-1]), 3), "rho_sim_end": round(float(r["rho_eff"][-1]), 1),
                "n_exp_h": nh, "MAPE_h_pct": round(mape_h, 2) if mape_h is not None else None,
                "n_exp_rho": nr, "MAPE_rho_pct": round(mape_rho, 2) if mape_rho is not None else None,
            }
            summary.append(row)
            print(f"  [Lee&Ro 2002 Tw={Tw:5.1f}°C ({sat_mode:5s}) | h_conv={hc:.2f} | {r['wall_s']:4.1f}s | Ttip={r['max_tip_T']:+.1f}°C] "
                  f"h(6000s)={row['h_sim_end_mm']:.3f}mm (MAPE={mape_h}% on {nh} pts), "
                  f"ρ(6000s)={row['rho_sim_end']:.1f} (MAPE={mape_rho}% on {nr} pts)", flush=True)

    # 2) Hermes et al. (2009) / Hermes (2012): T_a = +16.0 °C, RH = 80%, v = 0.70 m/s, L = 0.10 m (t <= 1800 s)
    hermes_res = {}
    for Tw in (-16.0, -12.0):
        hc = 15.0
        r = run_exp_case(Tw, T_amb_C=16.0, rh_amb=0.80, h_conv=hc, total_time=1800.0, lz_mm=3.50, saturation_mode="water")
        hermes_res[Tw] = r
        exp_h = [(x["t_s"], x["h_mm"]) for x in exp_rows if x["source"].startswith("Hermes2012") and x["T_wall_C"] == Tw and x["h_mm"] is not None]
        exp_r = [(x["t_s"], x["rho_kg_m3"]) for x in exp_rows if x["source"].startswith("Hermes2009") and x["T_wall_C"] == Tw and x["rho_kg_m3"] is not None]
        mape_h, nh = eval_mape(r["t"], r["h_avg"], [p[0] for p in exp_h], [p[1] for p in exp_h], 1800.0)
        mape_rho, nr = eval_mape(r["t"], r["rho_eff"], [p[0] for p in exp_r], [p[1] for p in exp_r], 1800.0)
        row = {
            "benchmark": "Hermes2009_2012_flat_plate", "saturation_mode": "water",
            "T_amb_C": 16.0, "T_wall_C": Tw, "rh_pct": 80.0, "h_conv_W_m2K": hc,
            "t_end_s": 1800.0, "wall_s": round(r["wall_s"], 1), "T_tip_max_C": round(r["max_tip_T"], 2),
            "t_hit_0C_s": r["t_hit_0C"],
            "h_sim_end_mm": round(float(r["h_avg"][-1]), 3), "rho_sim_end": round(float(r["rho_eff"][-1]), 1),
            "n_exp_h": nh, "MAPE_h_pct": round(mape_h, 2) if mape_h is not None else None,
            "n_exp_rho": nr, "MAPE_rho_pct": round(mape_rho, 2) if mape_rho is not None else None,
        }
        summary.append(row)
        print(f"  [Hermes Tw={Tw:5.1f}°C (water) | h_conv={hc:.1f} | {r['wall_s']:4.1f}s | Ttip={r['max_tip_T']:+.1f}°C | t_exit={r['t_hit_0C']}] "
              f"h(1800s)={row['h_sim_end_mm']:.3f}mm (MAPE={mape_h}% on {nh} pts), "
              f"ρ(1800s)={row['rho_sim_end']:.1f} (MAPE={mape_rho}% on {nr} pts)", flush=True)

    with (res_dir / "phase1_06_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    keys = sorted({k for row in summary for k in row.keys()})
    with (res_dir / "phase1_06_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=keys)
        w.writeheader()
        w.writerows(summary)

    # 2x2 直接实验散点叠加对比图
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.4), constrained_layout=True)
    pal_lee = {-15.0: "tab:blue", -20.0: "tab:red"}
    for Tw in (-15.0, -20.0):
        col = pal_lee[Tw]
        r_ice = lee_res[(Tw, "ice")]
        r_wat = lee_res[(Tw, "water")]
        exp_h = [(x["t_s"], x["h_mm"]) for x in exp_rows if x["source"].startswith("LeeRo2002") and x["T_wall_C"] == Tw and x["h_mm"] is not None and x["t_s"] <= 6000]
        exp_r = [(x["t_s"], x["rho_kg_m3"]) for x in exp_rows if x["source"].startswith("LeeRo2002") and x["T_wall_C"] == Tw and x["rho_kg_m3"] is not None and x["t_s"] <= 6000]
        axes[0, 0].plot(r_ice["t"], r_ice["h_avg"], "-", lw=2.2, color=col, label=f"Sim ice h_avg (Tw={int(Tw)}°C)")
        axes[0, 0].plot(r_wat["t"], r_wat["h_avg"], "--", lw=1.6, color=col, alpha=0.80, label=f"Sim water h_avg (Tw={int(Tw)}°C)")
        axes[0, 0].scatter([p[0] for p in exp_h], [p[1] for p in exp_h], marker="s", s=65, color=col, edgecolors="k", zorder=6, label=f"Lee & Ro (2002) Exp (Tw={int(Tw)}°C)")
        axes[0, 1].plot(r_ice["t"], r_ice["rho_eff"], "-", lw=2.2, color=col, label=f"Sim ice ρ_eff (Tw={int(Tw)}°C)")
        axes[0, 1].plot(r_wat["t"], r_wat["rho_eff"], "--", lw=1.6, color=col, alpha=0.80, label=f"Sim water ρ_eff (Tw={int(Tw)}°C)")
        axes[0, 1].scatter([p[0] for p in exp_r], [p[1] for p in exp_r], marker="s", s=55, color=col, edgecolors="k", zorder=6, label=f"Lee & Ro (2002) Exp (Tw={int(Tw)}°C)")

    axes[0, 0].set_title("(a) Dry-Growth Thickness vs. Lee & Ro (2002)\n(Ta=+5 °C, RH=56%, v=0.35 m/s; solid: ice, dashed: water)", fontsize=9.5)
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Frost Thickness (mm)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=7.0, ncol=2)

    axes[0, 1].set_title("(b) Dry-Growth Density vs. Lee & Ro (2002)\n(Ta=+5 °C, RH=56%, v=0.35 m/s; solid: ice, dashed: water)", fontsize=9.5)
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Frost Density (kg/m³)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=7.0, ncol=2)

    pal_her = {-16.0: "tab:green", -12.0: "tab:purple"}
    for Tw in (-16.0, -12.0):
        col = pal_her[Tw]
        r = hermes_res[Tw]
        exp_h = [(x["t_s"], x["h_mm"]) for x in exp_rows if x["source"].startswith("Hermes2012") and x["T_wall_C"] == Tw and x["h_mm"] is not None and x["t_s"] <= 1900]
        exp_r = [(x["t_s"], x["rho_kg_m3"]) for x in exp_rows if x["source"].startswith("Hermes2009") and x["T_wall_C"] == Tw and x["rho_kg_m3"] is not None and x["t_s"] <= 1900]
        axes[1, 0].plot(r["t"], r["h_avg"], "-", lw=2.2, color=col, label=f"Sim water h_avg (Tw={int(Tw)}°C)")
        axes[1, 0].plot(r["t"], r["h_max"], ":", lw=1.4, color=col, alpha=0.75, label=f"Sim water h_max (Tw={int(Tw)}°C)")
        axes[1, 0].scatter([p[0] for p in exp_h], [p[1] for p in exp_h], marker="^", s=65, color=col, edgecolors="k", zorder=6, label=f"Hermes (2012) Exp (Tw={int(Tw)}°C)")
        axes[1, 1].plot(r["t"], r["rho_eff"], "-", lw=2.2, color=col, label=f"Sim water ρ_eff (Tw={int(Tw)}°C)")
        axes[1, 1].scatter([p[0] for p in exp_r], [p[1] for p in exp_r], marker="^", s=65, color=col, edgecolors="k", zorder=6, label=f"Hermes et al. (2009) Exp (Tw={int(Tw)}°C)")
        if r["t_hit_0C"] is not None:
            axes[1, 0].axvline(r["t_hit_0C"], color=col, ls="--", lw=1.1, alpha=0.65)
            axes[1, 1].axvline(r["t_hit_0C"], color=col, ls="--", lw=1.1, alpha=0.65)

    axes[1, 0].set_title("(c) High-Ta Thickness vs. Hermes (2012)\n(Ta=+16 °C, RH=80%; dashed: T_tip = -0.2 °C dry-growth exit)", fontsize=9.5)
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("Frost Thickness (mm)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=7.1, ncol=2)

    axes[1, 1].set_title("(d) High-Ta Density vs. Hermes et al. (2009)\n(Ta=+16 °C, RH=80%; dashed: T_tip = -0.2 °C dry-growth exit)", fontsize=9.5)
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_ylabel("Frost Density (kg/m³)")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=7.5)

    fig.suptitle("FrostDescent Preliminary Physical Assessment vs. Published Experimental Time-Series", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / "phase1_06_experimental_validation.png", dpi=200)
    cpc_fig = PAPER_DIR / "cpc" / "figures" / "fig_05_experimental_validation.png"
    cpc_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(cpc_fig, dpi=200)
    plt.close(fig)
    print(f"Phase 1.6 已保存至 {fig_dir} 与 {res_dir}", flush=True)


if __name__ == "__main__":
    main()
