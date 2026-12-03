#!/usr/bin/env python3
"""
phase3_07_100M_gradient_fin.py
单卡 RTX 4090 亿级单元（99,935,700 cells ≈ 1.00×10^8）真实翅片尺度（40×10×2 mm, 4 cm², 20 μm）
连续壁温梯度冷板（翅根 -25 °C → 翅尖 -5 °C）三维结霜形态相变全景旗舰算例（Scheme B）：

物理构型：
  - 计算域：40.0 × 10.0 × 2.0 mm（真实蒸发器翅片长度 4 cm），20 μm hex_prism（1861×537×100 = 99,935,700 单元）
  - 连续壁温分布：T_w(x) = -25.0 + 20.0 * (x / 40.0) °C（每 2 mm 升高 1 °C）
  - 环境工况：T_amb = +5.0 °C, RH = 75%, h_conv = 25.0 W/(m²·K), t = 900 s (dt = 0.50 s, 1800 steps)
  - 初始成核：全板 400 mm² 空间泊松均匀随机播撒 1,600 颗冰核 (N0 = 4.0 /mm²)

输出固定写入：
  - paper/figures/phase3_07_100M_fin_panorama.png
  - paper/figures/phase3_07_100M_fin_profiles_and_efficiency.png
  - paper/results/phase3_07_summary.json
  - paper/results/phase3_07_profiles_x.csv
  - output/phase3_07_100M_fin_snapshots.npz
"""

import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = REPO_ROOT / "paper"
OUT_DIR = REPO_ROOT / "output"
sys.path.insert(0, str(REPO_ROOT))

import cupy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from frostdescent import GPUBoxFrostSolver


def build_fin_inputs(nx: int, ny: int, d_cc: float, dy_row: float, lx_mm: float = 40.0, ly_mm: float = 10.0, seed: int = 2026):
    xs_base = (np.arange(nx, dtype=np.float64) + 0.5) * d_cc * 1000.0
    ys = (np.arange(ny, dtype=np.float64) + 0.5) * dy_row * 1000.0
    row_shift = (np.arange(ny, dtype=np.float64) % 2) * (0.5 * d_cc * 1000.0)
    X2d = xs_base[None, :] + row_shift[:, None]
    Y2d = np.broadcast_to(ys[:, None], (ny, nx))

    # 连续线性壁温梯度: x=0 -> -25 °C, x=40 mm -> -5 °C
    Tw_C_2d = np.clip(-25.0 + 20.0 * (X2d / lx_mm), -25.0, -5.0)
    Tw_K_2d = Tw_C_2d + 273.15

    # 400 mm² 上均匀空间泊松成核 N0 = 4.0 /mm² (1600 seeds)
    phi0 = np.zeros((ny, nx), dtype=np.float64)
    rng = np.random.default_rng(seed)
    n_seeds = 1600
    r_seed = 0.045
    r_seed2 = r_seed ** 2
    cx_list = rng.uniform(0.15, lx_mm - 0.15, size=n_seeds)
    cy_list = rng.uniform(0.15, ly_mm - 0.15, size=n_seeds)
    for xc, yc in zip(cx_list, cy_list):
        i0 = max(0, int((xc - r_seed) / (d_cc * 1000.0)) - 2)
        i1 = min(nx, int((xc + r_seed) / (d_cc * 1000.0)) + 3)
        j0 = max(0, int((yc - r_seed) / (dy_row * 1000.0)) - 2)
        j1 = min(ny, int((yc + r_seed) / (dy_row * 1000.0)) + 3)
        sub_d2 = (X2d[j0:j1, i0:i1] - xc) ** 2 + (Y2d[j0:j1, i0:i1] - yc) ** 2
        phi0[j0:j1, i0:i1] = np.where(sub_d2 <= r_seed2, 0.25, phi0[j0:j1, i0:i1])

    return phi0, Tw_K_2d, Tw_C_2d, xs_base


def extract_2d_fields_gpu(solver: GPUBoxFrostSolver):
    mask = solver.phi >= 0.02
    any_f = cp.any(mask, axis=0)
    rev_idx = cp.argmax(mask[::-1, :, :], axis=0)
    top_iz = cp.where(any_f, solver.nz - 1 - rev_idx, 0)
    del mask, rev_idx

    h_map_mm = cp.asnumpy(cp.where(any_f, (top_iz + 1) * solver.dz * 1000.0, 0.0)).astype(np.float32)
    T_top = cp.take_along_axis(solver.T, top_iz[None, :, :], axis=0)[0]
    tip_max_C = float(cp.max(T_top[any_f]).item()) - 273.15 if bool(cp.any(any_f).item()) else -25.0
    del any_f, top_iz, T_top

    m_map_g_m2 = cp.asnumpy(cp.sum(solver.phi, axis=0) * (solver.dz * solver.rho_frost * 1000.0)).astype(np.float32)
    k_bot = solver._last_k_bot if solver._last_k_bot is not None else solver._compute_k_eff_gpu(solver.phi[0, :, :])
    tw_bot = solver._T_wall_2d if solver._T_wall_2d is not None else solver.T_wall
    q_map_W_m2 = cp.asnumpy(k_bot * (solver.T[0, :, :] - tw_bot) / (0.5 * solver.dz)).astype(np.float32)
    return h_map_mm, m_map_g_m2, q_map_W_m2, tip_max_C


def main():
    fig_dir = PAPER_DIR / "figures"
    res_dir = PAPER_DIR / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    lx_mm, ly_mm, lz_mm, dx_um = 40.0, 10.0, 2.0, 20.0
    T_amb_C, rh_amb, h_conv = 5.0, 0.75, 25.0
    total_time, dt = 900.0, 0.50

    dz = dx_um * 1e-6
    d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
    dy_row = 0.5 * np.sqrt(3.0) * d_cc
    nx = int(round((lx_mm * 1e-3) / d_cc))
    ny = int(round((ly_mm * 1e-3) / dy_row))
    nz = int(round((lz_mm * 1e-3) / dz))
    n_cells = nx * ny * nz

    print(f"=== Phase 3.7 (Scheme B): 1 亿单元连续壁温梯度真实翅片 ({lx_mm}x{ly_mm}x{lz_mm} mm, {dx_um} μm) ===", flush=True)
    print(f"  Grid: {nx} x {ny} x {nz} = {n_cells:,} hex_prism cells | T_w(x): -25 °C -> -5 °C", flush=True)

    phi0_2d, Tw_K_2d, Tw_C_2d, xs_mm = build_fin_inputs(nx, ny, d_cc, dy_row, lx_mm, ly_mm, seed=2026)
    q_bare_x = h_conv * (T_amb_C - np.mean(Tw_C_2d, axis=0))
    q_bare_mean = float(np.mean(q_bare_x))

    cp.get_default_memory_pool().free_all_blocks()
    solver = GPUBoxFrostSolver(
        nx=nx, ny=ny, nz=nz, dx=d_cc, dy=dy_row, dz=dz,
        T_wall_map=Tw_K_2d, T_amb=T_amb_C + 273.15,
        rh_amb=rh_amb, h_conv=h_conv,
        threshold_mode="hermes", grid_type="hex_prism",
        thermal_conductivity_mode="vrh", diffusion_model="bruggeman",
        boundary_resistance_mode="compensated", pcg_tol=1e-6, pcg_check_every=10,
    )
    solver.phi[0, :, :] = cp.asarray(phi0_2d)
    del phi0_2d

    n_steps = int(round(total_time / dt))
    rec_every = int(round(60.0 / dt))
    snap_times = {300, 600, 900}
    snaps_q_x = {}
    snaps_h = {}
    history = []
    max_tip_T_all = -999.0

    cp.cuda.Stream.null.synchronize()
    t_start = time.perf_counter()

    for step in range(1, n_steps + 1):
        solver.step(dt)
        if step % rec_every == 0 or step == n_steps:
            cp.cuda.Stream.null.synchronize()
            elapsed = time.perf_counter() - t_start
            t_sim = int(round(step * dt))
            h_map, m_map, q_map, tip_C = extract_2d_fields_gpu(solver)
            max_tip_T_all = max(max_tip_T_all, tip_C)

            q_mean = float(np.mean(q_map))
            h_mean = float(np.mean(h_map))
            m_mean = float(np.mean(m_map))
            eta_frost = q_mean / q_bare_mean

            history.append({
                "t_s": t_sim, "elapsed_s": round(elapsed, 1),
                "T_tip_max_C": round(tip_C, 2),
                "h_avg_mm": round(h_mean, 4), "m_avg_g_m2": round(m_mean, 2),
                "q_avg_W_m2": round(q_mean, 1), "eta_frost": round(eta_frost, 4),
            })
            if t_sim in snap_times:
                snaps_q_x[t_sim] = np.mean(q_map, axis=0)
                if t_sim == 900:
                    snaps_h[900] = h_map.copy()
                    final_m_map = m_map.copy()
                    final_q_map = q_map.copy()

            vram_gb = cp.get_default_memory_pool().total_bytes() / (1024 ** 3)
            eta_min = (elapsed / step) * (n_steps - step) / 60.0
            print(
                f"  [t={t_sim:3d}s | {elapsed/60:5.1f}m | ETA {eta_min:4.1f}m | VRAM {vram_gb:.2f}GB | Ttip {tip_C:+.1f}°C] "
                f"h_avg={h_mean:.3f}mm, m={m_mean:.2f} g/m², q_avg={q_mean:.1f} W/m² (η={eta_frost:.3f})",
                flush=True,
            )

    cp.cuda.Stream.null.synchronize()
    total_wall_s = time.perf_counter() - t_start
    peak_vram_gb = cp.get_default_memory_pool().total_bytes() / (1024 ** 3)

    j_mid = ny // 2
    phi_xz = cp.asnumpy(solver.phi[:, j_mid, :]).astype(np.float32)
    T_xz_C = (cp.asnumpy(solver.T[:, j_mid, :]) - 273.15).astype(np.float32)

    # 沿 x 方向分 20 个 2.0 mm (1 °C) 统计带
    bins_rows = []
    n_bins = 20
    for b in range(n_bins):
        xa, xb = b * 2.0, (b + 1) * 2.0
        mk = (xs_mm >= xa) & (xs_mm < xb)
        hb = snaps_h[900][:, mk]
        mb = final_m_map[:, mk]
        qb = final_q_map[:, mk]
        qbare_b = float(np.mean(q_bare_x[mk]))
        h_avg_b = float(np.mean(hb))
        m_avg_b = float(np.mean(mb))
        rho_b = (m_avg_b / h_avg_b) if h_avg_b > 1e-6 else 0.0
        q_avg_b = float(np.mean(qb))
        bins_rows.append({
            "x_center_mm": round(0.5 * (xa + xb), 1),
            "T_wall_C": round(-25.0 + 20.0 * (0.5 * (xa + xb) / lx_mm), 2),
            "h_avg_mm": round(h_avg_b, 4),
            "h_max_mm": round(float(np.max(hb)), 3),
            "Rq_mm": round(float(np.std(hb)), 4),
            "rho_eff_kg_m3": round(rho_b, 2),
            "m_g_m2": round(m_avg_b, 2),
            "q_bare_W_m2": round(qbare_b, 1),
            "q_900s_W_m2": round(q_avg_b, 1),
            "dq_pct": round((q_avg_b - qbare_b) / qbare_b * 100.0, 2),
        })

    summary = {
        "domain_mm": [lx_mm, ly_mm, lz_mm],
        "dx_um": dx_um,
        "grid_shape_nz_ny_nx": [nz, ny, nx],
        "n_cells": n_cells,
        "n_steps": n_steps,
        "dt_s": dt,
        "total_wall_s": round(total_wall_s, 1),
        "total_wall_min": round(total_wall_s / 60.0, 2),
        "ms_per_step": round(total_wall_s * 1000.0 / n_steps, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "avg_diff_iters": round(solver.total_diff_iters / n_steps, 1),
        "avg_heat_iters": round(solver.total_heat_iters / n_steps, 1),
        "T_tip_max_C": round(max_tip_T_all, 2),
        "q_bare_avg_W_m2": round(q_bare_mean, 1),
        "final_900s_fin_avg": history[-1],
        "root_bin_minus24C": bins_rows[0],
        "mid_bin_minus15C": bins_rows[10],
        "tip_bin_minus6C": bins_rows[-1],
    }
    with (res_dir / "phase3_07_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    with (res_dir / "phase3_07_profiles_x.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(bins_rows[0].keys()))
        w.writeheader()
        w.writerows(bins_rows)

    np.savez_compressed(
        OUT_DIR / "phase3_07_100M_fin_snapshots.npz",
        h_900=snaps_h[900], m_900=final_m_map, q_900=final_q_map,
        phi_xz=phi_xz, T_xz_C=T_xz_C, xs_mm=xs_mm,
        q_bare_x=q_bare_x, q_300_x=snaps_q_x[300], q_600_x=snaps_q_x[600], q_900_x=snaps_q_x[900],
    )

    # --- 图 1：40×10 mm 全景 + 40 mm 截面 + 4 个典型壁温局部放大 ---
    fig = plt.figure(figsize=(15.5, 10.0), constrained_layout=True)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.15, 0.95, 1.1])

    ax_top = fig.add_subplot(gs[0, :])
    im0 = ax_top.imshow(snaps_h[900], origin="lower", extent=[0, lx_mm, 0, ly_mm], cmap="viridis", vmin=0.0, vmax=1.80, aspect="auto")
    ax_top.set_title("(a) Full 40×10 mm Thermal-Gradient Fin Height Field h(x, y) at t = 900 s (99.94M hex_prism cells)", fontsize=11)
    ax_top.set_xlabel("Fin Distance from Root x (mm)")
    ax_top.set_ylabel("y (mm)")
    ax_top2 = ax_top.twiny()
    ax_top2.set_xlim(-25.0, -5.0)
    ax_top2.set_xlabel("Local Cold-Wall Temperature T_w(x) (°C)")
    fig.colorbar(im0, ax=ax_top, fraction=0.015, pad=0.01, label="h (mm)")

    ax_mid = fig.add_subplot(gs[1, :])
    im1 = ax_mid.imshow(phi_xz * 917.0, origin="lower", extent=[0, lx_mm, 0, lz_mm], cmap="YlGnBu", vmin=0.0, vmax=320.0, aspect="auto")
    ax_mid.set_title("(b) Full-Length 40 mm Cross-Section (y = 5 mm, t = 900 s): Local Frost Density ρ(x, z) [kg/m³]", fontsize=11)
    ax_mid.set_xlabel("x (mm)")
    ax_mid.set_ylabel("z (mm)")
    fig.colorbar(im1, ax=ax_mid, fraction=0.015, pad=0.01, label="kg/m³")

    zoom_centers = [(4.0, -23.0), (14.0, -18.0), (26.0, -12.0), (36.0, -7.0)]
    for idx, (xc, twc) in enumerate(zoom_centers):
        axz = fig.add_subplot(gs[2, idx])
        xa, xb = xc - 1.5, xc + 1.5
        ya, yb = 3.5, 6.5
        ia, ib = int(xa / lx_mm * nx), int(xb / lx_mm * nx)
        ja, jb = int(ya / ly_mm * ny), int(yb / ly_mm * ny)
        imz = axz.imshow(snaps_h[900][ja:jb, ia:ib], origin="lower", extent=[xa, xb, ya, yb], cmap="viridis", vmin=0.0, vmax=1.80)
        axz.set_title(f"({chr(99+idx)}) Zoom x≈{xc:.0f}mm (T_w≈{twc:.0f}°C)", fontsize=9.8)
        axz.set_xlabel("x (mm)")
        if idx == 0:
            axz.set_ylabel("y (mm)")
        fig.colorbar(imz, ax=axz, fraction=0.046, pad=0.03)

    fig.suptitle(
        f"Phase 3.7 (99.94M Cells on Single RTX 4090, {peak_vram_gb:.2f} GB VRAM, {total_wall_s/60:.1f} min): "
        "Continuous Morphological Phase Transition Along a 40 mm Evaporator Fin",
        fontsize=12.2,
    )
    fig.savefig(fig_dir / "phase3_07_100M_fin_panorama.png", dpi=200)
    plt.close(fig)

    # --- 图 2：沿翅片定量剖面 + Phase 3A 离散基准叠画 + 翅片热效率衰减 ---
    with (res_dir / "phase3_02_summary.json").open("r", encoding="utf-8") as fp:
        p3a = [r for r in json.load(fp) if r["rh_amb"] == 0.75 and r["h_conv_W_m2K"] == 25.0]

    bx = [r["T_wall_C"] for r in bins_rows]
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), constrained_layout=True)

    axes[0, 0].plot(bx, [r["h_avg_mm"] for r in bins_rows], "b-o", lw=2.0, ms=4, label="100M Gradient Fin h_avg(T_w)")
    axes[0, 0].plot(bx, [r["Rq_mm"] for r in bins_rows], "g--s", lw=1.8, ms=4, label="100M Gradient Fin Rq(T_w)")
    axes[0, 0].scatter([r["T_wall_C"] for r in p3a], [r["h_avg_mm"] for r in p3a], color="red", marker="*", s=130, zorder=6, label="Phase 3A Isothermal 1.5mm Ref")
    axes[0, 0].set_title("(a) Local Frost Thickness & Roughness Along Fin (t = 900 s)")
    axes[0, 0].set_xlabel("Local Wall Temperature T_w(x) (°C)")
    axes[0, 0].set_ylabel("Thickness / Roughness (mm)")
    axes[0, 0].grid(True, alpha=0.3); axes[0, 0].legend(fontsize=8.2)

    axes[0, 1].plot(bx, [r["rho_eff_kg_m3"] for r in bins_rows], "m-o", lw=2.0, ms=4, label="100M Gradient Fin ρ_eff(T_w)")
    axes[0, 1].scatter([r["T_wall_C"] for r in p3a], [r["rho_eff_kg_m3"] for r in p3a], color="red", marker="*", s=130, zorder=6, label="Phase 3A Isothermal 1.5mm Ref")
    axes[0, 1].set_title("(b) Continuous Density Gradient: Fluffy Root -> Dense Tip")
    axes[0, 1].set_xlabel("Local Wall Temperature T_w(x) (°C)")
    axes[0, 1].set_ylabel("Effective Frost Density (kg/m³)")
    axes[0, 1].grid(True, alpha=0.3); axes[0, 1].legend(fontsize=8.2)

    axes[1, 0].plot(xs_mm, q_bare_x, "k--", lw=1.8, label="Bare Fin t = 0 s (h_conv·ΔT)")
    for ts_k, col in ((300, "tab:green"), (600, "tab:orange"), (900, "tab:blue")):
        # 20-cell moving smooth for clean display
        kernel = np.ones(40) / 40.0
        qs = np.convolve(snaps_q_x[ts_k], kernel, mode="same")
        axes[1, 0].plot(xs_mm[20:-20], qs[20:-20], color=col, lw=2.0, label=f"Frosted Fin t = {ts_k} s")
    axes[1, 0].set_title("(c) Local Heat Flux Degradation Profile q_w(x, t)")
    axes[1, 0].set_xlabel("Distance from Fin Root x (mm)  [-25 °C -> -5 °C]")
    axes[1, 0].set_ylabel("Local Wall Heat Flux q_w (W/m²)")
    axes[1, 0].grid(True, alpha=0.3); axes[1, 0].legend(fontsize=8.2)

    t_h = [r["t_s"] for r in history]
    axes[1, 1].plot(t_h, [r["eta_frost"] * 100.0 for r in history], "r-o", lw=2.2, ms=4, label="Fin Heat Transfer Retention Q(t)/Q_bare (%)")
    axes[1, 1].set_title("(d) Global 40 mm Fin Thermal Performance Degradation")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_ylabel("Normalized Fin Heat Transfer (%)")
    axes[1, 1].grid(True, alpha=0.3); axes[1, 1].legend(fontsize=8.5)

    fig.suptitle("Phase 3.7 (99.94M Cells): Local Frost Scaling vs. Isothermal Benchmarks & Fin Heat-Transfer Degradation", fontsize=11.8)
    fig.savefig(fig_dir / "phase3_07_100M_fin_profiles_and_efficiency.png", dpi=180)
    plt.close(fig)

    print(f"\n=== Phase 3.7 完成！总耗时 {total_wall_s/60:.2f} min ({summary['ms_per_step']} ms/step), 峰值显存 {peak_vram_gb:.2f} GB ===", flush=True)
    print(f"  Root (-24°C): h={bins_rows[0]['h_avg_mm']}mm, ρ={bins_rows[0]['rho_eff_kg_m3']}, dq={bins_rows[0]['dq_pct']}%", flush=True)
    print(f"  Mid  (-15°C): h={bins_rows[10]['h_avg_mm']}mm, ρ={bins_rows[10]['rho_eff_kg_m3']}, dq={bins_rows[10]['dq_pct']}%", flush=True)
    print(f"  Tip  ( -6°C): h={bins_rows[-1]['h_avg_mm']}mm, ρ={bins_rows[-1]['rho_eff_kg_m3']}, dq={bins_rows[-1]['dq_pct']}%", flush=True)


if __name__ == "__main__":
    main()
