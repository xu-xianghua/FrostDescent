#!/usr/bin/env python3
"""
phase3_08_100M_frost_wave.py
单卡 RTX 4090 亿级单元（100,082,500 cells ≈ 1.00×10^8）超洁净冷板稀疏微缺陷触发的
跨尺度“冬日窗花 / 霜波蔓延与 Voronoi 碰撞”旗舰算例（Scheme C）：

物理构型：
  - 计算域：20.0 × 20.0 × 2.0 mm（4 cm²），20 μm hex_prism（931 × 1075 × 100 = 100,082,500 单元）
  - 等温干结霜工况（与 Phase 3A/3C/3.6 完全同口径）：
    T_w = -15.0 °C, T_amb = +5.0 °C, RH = 75%, h_conv = 25.0 W/(m²·K), t = 900 s (dt = 0.50 s, 1800 steps)
  - 稀疏微缺陷成核：整块 400 mm² 超洁净冷板上仅布置 5 颗孤立微尘/冰核（N_0 = 0.0125 /mm²，
    比常规冷板 N_0 = 4.0 /mm² 稀疏 320 倍），观察：
    1) 孤立霜花波阵面的径向扩张速率 v_front(t) 与 JMAK (Avrami) 表面覆盖动力学；
    2) 相邻霜花领地碰撞形成的宏观 Voronoi 缝合线（suture boundaries）与内部 λ_MS 自组织枝晶；
    3) 稀疏成核相对常规冷板（Phase 3C）的全程抑霜减重与热流增益。

输出固定写入：
  - paper/figures/phase3_08_100M_frost_wave_evolution.png
  - paper/figures/phase3_08_100M_frost_wave_kinetics_and_zoom.png
  - paper/results/phase3_08_summary.json
  - paper/results/phase3_08_history.csv
  - output/phase3_08_100M_frost_wave_snapshots.npz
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


# 5 颗微非对称分布的孤立冰核坐标 (mm)，确保早期独立扩张、中期形成自然 Voronoi 碰撞缝合线、后期席卷全板
SEEDS_MM = [
    (4.5, 4.8),
    (15.2, 5.2),
    (10.3, 10.4),
    (5.0, 15.6),
    (15.8, 15.0),
]


def build_sparse_seeds_2d(nx: int, ny: int, d_cc: float, dy_row: float):
    """在 z=0 平面上构建仅含 5 颗孤立微核的 2D 初始场（仅占用 ~8 MB 内存）。"""
    xs_base = (np.arange(nx, dtype=np.float64) + 0.5) * d_cc * 1000.0
    ys = (np.arange(ny, dtype=np.float64) + 0.5) * dy_row * 1000.0
    row_shift = (np.arange(ny, dtype=np.float64) % 2) * (0.5 * d_cc * 1000.0)
    X2d = xs_base[None, :] + row_shift[:, None]
    Y2d = np.broadcast_to(ys[:, None], (ny, nx))

    phi0 = np.zeros((ny, nx), dtype=np.float64)
    r_seed = 0.045
    r_seed2 = r_seed ** 2
    for xc, yc in SEEDS_MM:
        i0 = max(0, int((xc - r_seed) / (d_cc * 1000.0)) - 2)
        i1 = min(nx, int((xc + r_seed) / (d_cc * 1000.0)) + 3)
        j0 = max(0, int((yc - r_seed) / (dy_row * 1000.0)) - 2)
        j1 = min(ny, int((yc + r_seed) / (dy_row * 1000.0)) + 3)
        sub_d2 = (X2d[j0:j1, i0:i1] - xc) ** 2 + (Y2d[j0:j1, i0:i1] - yc) ** 2
        phi0[j0:j1, i0:i1] = np.where(sub_d2 <= r_seed2, 0.25, phi0[j0:j1, i0:i1])

    # 预计算 Voronoi 最近种子归属图，用于统计早期单菌落等效半径
    d2_all = np.stack([(X2d - xc) ** 2 + (Y2d - yc) ** 2 for xc, yc in SEEDS_MM], axis=0)
    voronoi_id = np.argmin(d2_all, axis=0).astype(np.int8)
    return phi0, voronoi_id


def extract_2d_fields_gpu(solver: GPUBoxFrostSolver):
    """在 GPU 上直接归约 2D 高度场、单位面积霜重与冷壁热流，避免整块 3D 数组回传。"""
    mask = solver.phi >= 0.02
    any_f = cp.any(mask, axis=0)
    rev_idx = cp.argmax(mask[::-1, :, :], axis=0)
    top_iz = cp.where(any_f, solver.nz - 1 - rev_idx, 0)
    del mask, rev_idx

    h_map_mm = cp.asnumpy(cp.where(any_f, (top_iz + 1) * solver.dz * 1000.0, 0.0)).astype(np.float32)
    T_top = cp.take_along_axis(solver.T, top_iz[None, :, :], axis=0)[0]
    tip_max_C = float(cp.max(T_top[any_f]).item()) - 273.15 if bool(cp.any(any_f).item()) else -15.0
    del any_f, top_iz, T_top

    m_map_g_m2 = cp.asnumpy(cp.sum(solver.phi, axis=0) * (solver.dz * solver.rho_frost * 1000.0)).astype(np.float32)
    k_bot = solver._last_k_bot if solver._last_k_bot is not None else solver._compute_k_eff_gpu(solver.phi[0, :, :])
    q_map_W_m2 = cp.asnumpy(k_bot * (solver.T[0, :, :] - solver.T_wall) / (0.5 * solver.dz)).astype(np.float32)
    return h_map_mm, m_map_g_m2, q_map_W_m2, tip_max_C


def main():
    fig_dir = PAPER_DIR / "figures"
    res_dir = PAPER_DIR / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    lx_mm, ly_mm, lz_mm, dx_um = 20.0, 20.0, 2.0, 20.0
    T_wall_C, T_amb_C, rh_amb, h_conv = -15.0, 5.0, 0.75, 25.0
    total_time, dt = 900.0, 0.50

    dz = dx_um * 1e-6
    d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
    dy_row = 0.5 * np.sqrt(3.0) * d_cc
    nx = int(round((lx_mm * 1e-3) / d_cc))
    ny = int(round((ly_mm * 1e-3) / dy_row))
    nz = int(round((lz_mm * 1e-3) / dz))
    n_cells = nx * ny * nz
    area_mm2 = lx_mm * ly_mm
    cell_area_mm2 = (d_cc * dy_row) * 1e6

    print(f"=== Phase 3.8 (Scheme C): 1 亿单元超洁净冷板稀疏微缺陷霜波蔓延 ({lx_mm}x{ly_mm}x{lz_mm} mm, {dx_um} μm) ===", flush=True)
    print(f"  Grid: {nx} x {ny} x {nz} = {n_cells:,} hex_prism cells | 5 seeds (N0 = {len(SEEDS_MM)/area_mm2:.4f} /mm²)", flush=True)

    phi0_2d, voronoi_id = build_sparse_seeds_2d(nx, ny, d_cc, dy_row)

    cp.get_default_memory_pool().free_all_blocks()
    solver = GPUBoxFrostSolver(
        nx=nx, ny=ny, nz=nz, dx=d_cc, dy=dy_row, dz=dz,
        T_wall=T_wall_C + 273.15, T_amb=T_amb_C + 273.15,
        rh_amb=rh_amb, h_conv=h_conv,
        threshold_mode="hermes", grid_type="hex_prism",
        thermal_conductivity_mode="vrh", diffusion_model="bruggeman",
        boundary_resistance_mode="compensated", pcg_tol=1e-6, pcg_check_every=10,
    )
    solver.phi[0, :, :] = cp.asarray(phi0_2d)
    del phi0_2d

    n_steps = int(round(total_time / dt))
    rec_every = int(round(30.0 / dt))
    snap_times = {60, 150, 300, 450, 600, 900}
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

            cov_mask = h_map > 0.0
            cov_frac = float(np.mean(cov_mask))
            cov_area_mm2 = float(np.sum(cov_mask) * cell_area_mm2)
            # 等效单菌落半径 R_eq = sqrt(A_cov / (5 * pi))
            r_eq_mm = float(np.sqrt(cov_area_mm2 / (len(SEEDS_MM) * np.pi)))
            # 中心菌落 (index=2) 独立半径
            c_area_mm2 = float(np.sum(cov_mask & (voronoi_id == 2)) * cell_area_mm2)
            r_center_mm = float(np.sqrt(c_area_mm2 / np.pi))

            h_avg_all = float(np.mean(h_map))
            h_avg_cov = float(np.mean(h_map[cov_mask])) if np.any(cov_mask) else 0.0
            h_max = float(np.max(h_map))
            rq_all = float(np.std(h_map))
            m_avg = float(np.mean(m_map))
            rho_eff = float(m_avg / max(h_avg_all, 1e-6)) if h_avg_all > 1e-6 else 0.0
            q_avg = float(np.mean(q_map))

            history.append({
                "t_s": t_sim,
                "elapsed_s": round(elapsed, 1),
                "T_tip_max_C": round(tip_C, 2),
                "cov_pct": round(cov_frac * 100.0, 2),
                "R_eq_mm": round(r_eq_mm, 4),
                "R_center_mm": round(r_center_mm, 4),
                "h_avg_mm": round(h_avg_all, 4),
                "h_cov_mm": round(h_avg_cov, 4),
                "h_max_mm": round(h_max, 4),
                "Rq_mm": round(rq_all, 4),
                "rho_eff_kg_m3": round(rho_eff, 2),
                "m_g_m2": round(m_avg, 2),
                "q_w_W_m2": round(q_avg, 1),
            })

            if t_sim in snap_times:
                snaps_h[t_sim] = h_map.copy()
                if t_sim == 900:
                    final_m_map = m_map.copy()
                    final_q_map = q_map.copy()

            vram_gb = cp.get_default_memory_pool().total_bytes() / (1024 ** 3)
            eta_min = (elapsed / step) * (n_steps - step) / 60.0
            if t_sim % 60 == 0 or t_sim == 30:
                print(
                    f"  [t={t_sim:3d}s | {elapsed/60:5.1f}m | ETA {eta_min:5.1f}m | VRAM {vram_gb:.2f}GB | Ttip {tip_C:5.1f}°C] "
                    f"cov={cov_frac*100:5.1f}%, R_eq={r_eq_mm:.2f}mm, h={h_avg_all:.3f}mm, m={m_avg:.2f} g/m², q={q_avg:.1f} W/m²",
                    flush=True,
                )

    total_wall = time.perf_counter() - t_start
    peak_vram_gb = cp.get_default_memory_pool().total_bytes() / (1024 ** 3)

    # 提取中心水平纵截面 (穿过中心核 y = 10.4 mm) 以及斜向碰撞截面 (y = 5.0 mm，穿过前两颗核)
    iy_mid = int(round((10.4 / ly_mm) * (ny - 1)))
    iy_bot = int(round((5.0 / ly_mm) * (ny - 1)))
    phi_slice_mid = cp.asnumpy(solver.phi[:, iy_mid, :]).astype(np.float32)
    phi_slice_bot = cp.asnumpy(solver.phi[:, iy_bot, :]).astype(np.float32)

    # 拟合自由扩张阶段 (t <= 240 s) 平均径向波速 & JMAK (Avrami) 动力学指数
    t_arr = np.array([r["t_s"] for r in history], dtype=np.float64)
    cov_arr = np.array([r["cov_pct"] / 100.0 for r in history], dtype=np.float64)
    req_arr = np.array([r["R_eq_mm"] for r in history], dtype=np.float64)

    free_mask = (t_arr >= 60) & (t_arr <= 240) & (cov_arr < 0.45)
    if np.sum(free_mask) >= 2:
        v_front_mm_s = float(np.polyfit(t_arr[free_mask], req_arr[free_mask], 1)[0])
    else:
        v_front_mm_s = float(req_arr[1] / max(t_arr[1], 1.0))
    v_front_um_s = v_front_mm_s * 1000.0

    # Avrami fit: ln(-ln(1 - f)) = ln(K) + n * ln(t) over 0.02 < f < 0.95
    av_mask = (cov_arr > 0.02) & (cov_arr < 0.95) & (t_arr > 0)
    if np.sum(av_mask) >= 3:
        x_av = np.log(t_arr[av_mask])
        y_av = np.log(-np.log(1.0 - cov_arr[av_mask]))
        avrami_n, log_k = np.polyfit(x_av, y_av, 1)
        avrami_k = float(np.exp(log_k))
        avrami_n = float(avrami_n)
        cov_avrami_pred = 1.0 - np.exp(-avrami_k * (t_arr ** avrami_n))
        avrami_r2 = float(1.0 - np.sum((cov_arr[av_mask] - cov_avrami_pred[av_mask]) ** 2) /
                          max(np.sum((cov_arr[av_mask] - np.mean(cov_arr[av_mask])) ** 2), 1e-12))
    else:
        avrami_n, avrami_k, avrami_r2 = 0.0, 0.0, 0.0
        cov_avrami_pred = np.zeros_like(t_arr)

    # 保存历史 CSV
    csv_path = res_dir / "phase3_08_history.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    # 保存轻量 2D 快照包至 output/
    np.savez_compressed(
        OUT_DIR / "phase3_08_100M_frost_wave_snapshots.npz",
        **{f"h_{k}": v for k, v in snaps_h.items()},
        m_900=final_m_map, q_900=final_q_map,
        phi_slice_mid=phi_slice_mid, phi_slice_bot=phi_slice_bot,
        seeds_mm=np.array(SEEDS_MM, dtype=np.float32),
    )

    # 载入 Phase 3C (25M 常规冷板 N0=4/mm²) 历史曲线作定量对比
    ref3c_hist = None
    ref3c_csv = res_dir / "phase3_04_history.csv"
    if ref3c_csv.exists():
        with open(ref3c_csv, encoding="utf-8") as f:
            ref3c_hist = list(csv.DictReader(f))

    # ==================== 绘图 1：6 帧时间演化全景电影条 ====================
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.6), dpi=220)
    show_times = [60, 150, 300, 450, 600, 900]
    for ax, ts in zip(axes.flat, show_times):
        hm = snaps_h[ts]
        im = ax.imshow(hm, origin="lower", extent=[0, lx_mm, 0, ly_mm], cmap="viridis", vmin=0.0, vmax=1.25)
        for sx, sy in SEEDS_MM:
            ax.plot(sx, sy, marker="+", color="#ff3b30", markersize=5.5, markeredgewidth=1.0, alpha=0.85)
        row_t = [r for r in history if r["t_s"] == ts][0]
        ax.set_title(
            f"t = {ts} s | cov = {row_t['cov_pct']:.1f}%, m = {row_t['m_g_m2']:.1f} g/m²",
            fontsize=10.5, fontweight="bold",
        )
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        plt.colorbar(im, ax=ax, fraction=0.044, pad=0.03, label="h (mm)")

    fig.suptitle(
        f"Phase 3.8 (100.08M Cells on Single RTX 4090, {peak_vram_gb:.2f} GB VRAM, {total_wall/60:.1f} min): "
        "Sparse-Defect Frost-Wave Propagation & Voronoi Suture Formation (20×20 mm)",
        fontsize=12.5, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig1_path = fig_dir / "phase3_08_100M_frost_wave_evolution.png"
    fig.savefig(fig1_path, dpi=220)
    plt.close(fig)

    # ==================== 绘图 2：动力学曲线 + Voronoi 碰撞特写 + 20 mm 纵截面 ====================
    fig = plt.figure(figsize=(16.5, 10.2), dpi=220)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.34, wspace=0.28)

    # (a) Avrami 覆盖动力学 & 等效半径扩张
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t_arr, cov_arr * 100.0, "o-", color="#1f77b4", lw=2.0, ms=4, label="100M Frost-Wave Coverage (%)")
    ax1.plot(t_arr, cov_avrami_pred * 100.0, "--", color="#d62728", lw=1.8,
             label=f"JMAK Fit (n={avrami_n:.2f}, R²={avrami_r2:.3f})")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Frosted Area Coverage (%)")
    ax1.set_title("(a) 2D Frost-Wave Percolation & JMAK Kinetics", fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5, loc="lower right")

    ax1b = ax1.twinx()
    ax1b.plot(t_arr, req_arr, "s:", color="#2ca02c", lw=1.5, ms=3.5, label=f"R_eq (v≈{v_front_um_s:.1f} μm/s)")
    ax1b.set_ylabel("Equivalent Colony Radius R_eq (mm)", color="#2ca02c")
    ax1b.tick_params(axis="y", labelcolor="#2ca02c")
    ax1b.legend(fontsize=8.2, loc="upper left")

    # (b) 霜重与热流 vs Phase 3C 常规冷板 (N0=4/mm²)
    ax2 = fig.add_subplot(gs[0, 1])
    m_arr = np.array([r["m_g_m2"] for r in history], dtype=np.float64)
    q_arr = np.array([r["q_w_W_m2"] for r in history], dtype=np.float64)
    ax2.plot(t_arr, m_arr, "o-", color="#1f77b4", lw=2.0, ms=4, label="Sparse 5-Defect (N₀=0.0125/mm²)")
    if ref3c_hist:
        t_key = "t_s" if "t_s" in ref3c_hist[0] else "t"
        t3c = np.array([float(r[t_key]) for r in ref3c_hist])
        m3c = np.array([float(r["m_g_m2"]) for r in ref3c_hist])
        ax2.plot(t3c, m3c, "--", color="#ff7f0e", lw=2.0, label="Conventional Plate (Phase 3C, N₀=4/mm²)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Accumulated Frost Mass m (g/m²)")
    ax2.set_title("(b) Frost Mass Suppression vs. Conventional Plate", fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5, loc="upper left")

    # (c) 局部放大：两个相邻霜波碰撞形成的 Voronoi 缝合线（t=900s，中心核与左下/右下核之间）
    ax3 = fig.add_subplot(gs[0, 2])
    h900 = snaps_h[900]
    # 选取 [5.5, 13.5] x [5.5, 13.5] mm 区域，清晰涵盖中心核及与周边 4 核的碰撞缝合线
    ix0, ix1 = int(round(5.5 / lx_mm * nx)), int(round(13.5 / lx_mm * nx))
    iy0, iy1 = int(round(5.5 / ly_mm * ny)), int(round(13.5 / ly_mm * ny))
    im3 = ax3.imshow(h900[iy0:iy1, ix0:ix1], origin="lower", extent=[5.5, 13.5, 5.5, 13.5],
                     cmap="viridis", vmin=0.0, vmax=1.25)
    ax3.plot(10.3, 10.4, "+", color="#ff3b30", ms=8, mew=1.5)
    ax3.set_xlabel("x (mm)")
    ax3.set_ylabel("y (mm)")
    ax3.set_title("(c) Zoom [5.5–13.5 mm]²: Central Colony & Voronoi Sutures", fontweight="bold")
    plt.colorbar(im3, ax=ax3, fraction=0.044, pad=0.03, label="h (mm)")

    # (d) 全宽 20 mm x-z 截面密度场 (y = 5.0 mm，同时穿过左右两颗冰核与中间碰撞谷底)
    ax4 = fig.add_subplot(gs[1, :])
    im4 = ax4.imshow(phi_slice_bot * 917.0, origin="lower", extent=[0, lx_mm, 0, lz_mm],
                     aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=280.0)
    ax4.axvline(4.5, color="#ff3b30", ls=":", lw=1.1, alpha=0.8, label="Nucleation defect x ≈ 4.5, 15.2 mm")
    ax4.axvline(15.2, color="#ff3b30", ls=":", lw=1.1, alpha=0.8)
    ax4.set_xlabel("x (mm)")
    ax4.set_ylabel("z (mm)")
    ax4.set_title("(d) Full 20 mm Cross-Section (y = 5.0 mm, t = 900 s): Domed Frost Colonies & Mid-Gap Collision Suture",
                  fontweight="bold")
    ax4.legend(fontsize=9, loc="upper right")
    plt.colorbar(im4, ax=ax4, pad=0.012, label="Local Frost Density ρ (kg/m³)")

    fig.suptitle(
        "Phase 3.8 (100.08M Cells): Frost-Wave Kinetics, Mass Reduction & Multi-Scale Dome/Suture Architecture",
        fontsize=12.5, fontweight="bold",
    )
    fig2_path = fig_dir / "phase3_08_100M_frost_wave_kinetics_and_zoom.png"
    fig.savefig(fig2_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "domain_mm": [lx_mm, ly_mm, lz_mm],
        "dx_um": dx_um,
        "grid_shape_nz_ny_nx": [nz, ny, nx],
        "n_cells": n_cells,
        "n_seeds": len(SEEDS_MM),
        "N0_per_mm2": round(len(SEEDS_MM) / area_mm2, 5),
        "seeds_mm": SEEDS_MM,
        "n_steps": n_steps,
        "dt_s": dt,
        "total_wall_s": round(total_wall, 1),
        "total_wall_min": round(total_wall / 60.0, 2),
        "ms_per_step": round(total_wall * 1000.0 / n_steps, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "avg_diff_iters": round(solver.total_diff_iters / n_steps, 1),
        "avg_heat_iters": round(solver.total_heat_iters / n_steps, 1),
        "T_tip_max_C": round(max_tip_T_all, 2),
        "free_expansion_v_front_um_s": round(v_front_um_s, 2),
        "avrami_n": round(avrami_n, 3),
        "avrami_k": avrami_k,
        "avrami_r2": round(avrami_r2, 4),
        "t300s": [r for r in history if r["t_s"] == 300][0],
        "t600s": [r for r in history if r["t_s"] == 600][0],
        "t900s": history[-1],
    }
    with open(res_dir / "phase3_08_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n=== Phase 3.8 完成！总耗时 {total_wall/60:.2f} min ({total_wall*1000/n_steps:.1f} ms/step), 峰值显存 {peak_vram_gb:.2f} GB ===", flush=True)
    print(f"  自由扩张波速 v_front ≈ {v_front_um_s:.2f} μm/s | JMAK 指数 n = {avrami_n:.3f} (R² = {avrami_r2:.4f})", flush=True)
    print(f"  t=900s: cov={history[-1]['cov_pct']:.1f}%, h_avg={history[-1]['h_avg_mm']:.4f}mm, "
          f"m={history[-1]['m_g_m2']:.2f} g/m², q_w={history[-1]['q_w_W_m2']:.1f} W/m²", flush=True)


if __name__ == "__main__":
    main()
