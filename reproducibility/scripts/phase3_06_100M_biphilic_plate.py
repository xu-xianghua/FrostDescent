#!/usr/bin/env python3
"""
phase3_06_100M_biphilic_plate.py
单卡 RTX 4090 亿级单元（100,082,500 cells ≈ 1.00×10^8）真实样片尺度（20×20×2 mm, 4 cm², 20 μm）
双亲仿生防霜表面三维全耦合结霜旗舰算例（Scheme A）：

在同一块 20×20 mm（4 cm²）真实实验冷板样片上同场设置三个功能分区：
  1. Zone 1 — Control（常规均质冷板对照区，x ∈ [0, 5.0) mm，1.0 cm²）：
     空间泊松随机成核 N0 = 4.0 /mm²（400 颗冰核，与 Phase 3C 10×10 mm 基准一致）
  2. Zone 2 — Biphilic Stripes（亲水牺牲条带 + 宽疏水干区，x ∈ [5.0, 12.5) mm，1.5 cm²）：
     3 条垂直亲水成核条带（x = 6.25, 8.75, 11.25 mm，条宽 0.24 mm，间距 2.50 mm，疏水干沟宽 2.26 mm）
  3. Zone 3 — Biphilic Hex-Dots（沙漠甲虫式六边形亲水点阵 + 超疏水护城河，x ∈ [12.5, 20.0] mm，1.5 cm²）：
     半径 0.25 mm 亲水圆点按 2.80 mm 正六边形点阵排布，四周为 ~2.30 mm 宽超疏水无核干区

物理口径（与全文统一，纯亚冰点干结霜）：
  T_w = -15 °C, T_amb = +5 °C, RH = 75%, h_conv = 25 W/(m²·K), t = 900 s (dt = 0.50 s, 1800 steps)
  grid_type = "hex_prism", thermal_conductivity_mode = "vrh", diffusion_model = "bruggeman",
  boundary_resistance_mode = "compensated", threshold_mode = "hermes", pcg_tol = 1e-6

输出固定写入：
  - paper/figures/phase3_06_100M_biphilic_evolution.png
  - paper/figures/phase3_06_100M_biphilic_panorama_and_metrics.png
  - paper/results/phase3_06_summary.json
  - paper/results/phase3_06_history.csv
  - output/phase3_06_100M_snapshots.npz（重型 2D 快照与截面存档，便于后期重绘）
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


def build_biphilic_bottom_layer(nx: int, ny: int, d_cc: float, dy_row: float, seed: int = 2026):
    """在 CPU 上仅构造底层 z=0 的 2D 初始相场 (ny, nx)（~8 MB），避免分配 2.4 GB 三维坐标数组。"""
    xs_base = (np.arange(nx, dtype=np.float64) + 0.5) * d_cc * 1000.0
    ys = (np.arange(ny, dtype=np.float64) + 0.5) * dy_row * 1000.0
    row_shift = (np.arange(ny, dtype=np.float64) % 2) * (0.5 * d_cc * 1000.0)
    X2d = xs_base[None, :] + row_shift[:, None]
    Y2d = np.broadcast_to(ys[:, None], (ny, nx))

    phi0 = np.zeros((ny, nx), dtype=np.float64)
    rng = np.random.default_rng(seed)

    # Zone 1: x in [0.15, 4.85], y in [0.15, 19.85], 400 random Poisson nuclei (N0 = 4.0 /mm^2 over 100 mm^2)
    n_ctrl = 400
    r_seed = 0.045  # mm (~2 cells)
    r_seed2 = r_seed ** 2
    cx_list = rng.uniform(0.15, 4.85, size=n_ctrl)
    cy_list = rng.uniform(0.15, 19.85, size=n_ctrl)
    for xc, yc in zip(cx_list, cy_list):
        i0 = max(0, int((xc - r_seed) / (d_cc * 1000.0)) - 2)
        i1 = min(nx, int((xc + r_seed) / (d_cc * 1000.0)) + 3)
        j0 = max(0, int((yc - r_seed) / (dy_row * 1000.0)) - 2)
        j1 = min(ny, int((yc + r_seed) / (dy_row * 1000.0)) + 3)
        sub_d2 = (X2d[j0:j1, i0:i1] - xc) ** 2 + (Y2d[j0:j1, i0:i1] - yc) ** 2
        phi0[j0:j1, i0:i1] = np.where(sub_d2 <= r_seed2, 0.25, phi0[j0:j1, i0:i1])

    # Zone 2: Biphilic vertical hydrophilic sacrificial stripes at x = 6.25, 8.75, 11.25 mm (width = 0.24 mm)
    for xs_center in (6.25, 8.75, 11.25):
        mask_stripe = np.abs(X2d - xs_center) <= 0.12
        phi0[mask_stripe] = 0.25

    # Zone 3: Bio-inspired hexagonal array of hydrophilic sacrificial dots (x in [13.2, 19.3], pitch = 2.80 mm, R = 0.25 mm)
    pitch = 2.80
    dy_hex = 0.5 * np.sqrt(3.0) * pitch
    r_dot = 0.25
    r_dot2 = r_dot ** 2
    dot_centers = []
    row_idx = 0
    yc = 1.20
    while yc <= 18.90:
        x_off = 0.5 * pitch if (row_idx % 2 == 1) else 0.0
        xc = 13.50 + x_off
        while xc <= 19.40:
            dot_centers.append((xc, yc))
            xc += pitch
        yc += dy_hex
        row_idx += 1

    for xc, yc in dot_centers:
        i0 = max(0, int((xc - r_dot) / (d_cc * 1000.0)) - 2)
        i1 = min(nx, int((xc + r_dot) / (d_cc * 1000.0)) + 3)
        j0 = max(0, int((yc - r_dot) / (dy_row * 1000.0)) - 2)
        j1 = min(ny, int((yc + r_dot) / (dy_row * 1000.0)) + 3)
        sub_d2 = (X2d[j0:j1, i0:i1] - xc) ** 2 + (Y2d[j0:j1, i0:i1] - yc) ** 2
        phi0[j0:j1, i0:i1] = np.where(sub_d2 <= r_dot2, 0.25, phi0[j0:j1, i0:i1])

    # 分区掩码（避开区界 ±0.15 mm 过渡边缘以便纯净统计）
    zones = {
        "control": (X2d >= 0.15) & (X2d <= 4.85),
        "stripes": (X2d >= 5.15) & (X2d <= 12.35),
        "hex_dots": (X2d >= 12.65) & (X2d <= 19.85),
    }
    return phi0, X2d, Y2d, zones, len(dot_centers)


def extract_2d_fields_gpu(solver: GPUBoxFrostSolver):
    """低显存峰值提取 2D 霜厚(mm)、质量(g/m²)、壁面热流(W/m²) 与最高霜尖温度(°C)。"""
    mask = solver.phi >= 0.02
    any_f = cp.any(mask, axis=0)
    rev_idx = cp.argmax(mask[::-1, :, :], axis=0)
    top_iz = cp.where(any_f, solver.nz - 1 - rev_idx, 0)
    del mask, rev_idx

    h_map_mm = cp.asnumpy(cp.where(any_f, (top_iz + 1) * solver.dz * 1000.0, 0.0)).astype(np.float32)
    T_top = cp.take_along_axis(solver.T, top_iz[None, :, :], axis=0)[0]
    tip_max_C = float(cp.max(T_top[any_f]).item()) - 273.15 if bool(cp.any(any_f).item()) else (solver.T_wall - 273.15)
    del any_f, top_iz, T_top

    m_map_g_m2 = cp.asnumpy(cp.sum(solver.phi, axis=0) * (solver.dz * solver.rho_frost * 1000.0)).astype(np.float32)
    k_bot = solver._last_k_bot if solver._last_k_bot is not None else solver._compute_k_eff_gpu(solver.phi[0, :, :])
    q_map_W_m2 = cp.asnumpy(k_bot * (solver.T[0, :, :] - solver.T_wall) / (0.5 * solver.dz)).astype(np.float32)
    return h_map_mm, m_map_g_m2, q_map_W_m2, tip_max_C


def compute_zone_stats(h_map, m_map, q_map, mask):
    h_z = h_map[mask]
    m_z = m_map[mask]
    q_z = q_map[mask]
    cov = float(np.mean(h_z > 0.0) * 100.0)
    h_avg = float(np.mean(h_z))
    h_max = float(np.max(h_z))
    rq = float(np.std(h_z))
    m_avg = float(np.mean(m_z))
    rho_eff = float((m_avg * 1e-3) / (h_avg * 1e-3)) if h_avg > 1e-6 else 0.0
    q_avg = float(np.mean(q_z))
    return {
        "cov_pct": round(cov, 2),
        "h_avg_mm": round(h_avg, 4),
        "h_max_mm": round(h_max, 3),
        "Rq_mm": round(rq, 4),
        "m_g_m2": round(m_avg, 2),
        "rho_eff_kg_m3": round(rho_eff, 2),
        "q_w_W_m2": round(q_avg, 1),
    }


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

    print(f"=== Phase 3.6: 1 亿单元单卡 RTX 4090 双亲仿生防霜板 ({lx_mm}x{ly_mm}x{lz_mm} mm, {dx_um} μm) ===", flush=True)
    print(f"  Grid: {nx} x {ny} x {nz} = {n_cells:,} hex_prism cells", flush=True)

    phi0_2d, X2d, Y2d, zones, n_dots = build_biphilic_bottom_layer(nx, ny, d_cc, dy_row, seed=2026)
    print(f"  Zones: Control (400 Poisson seeds, 1.0 cm²) | Stripes (3 stripes, 1.5 cm²) | Hex-Dots ({n_dots} dots, 1.5 cm²)", flush=True)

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
    snap_times = {30, 60, 120, 240, 450, 600, 900}
    snapshots_h = {}
    snapshots_q = {}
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

            st_ctrl = compute_zone_stats(h_map, m_map, q_map, zones["control"])
            st_strp = compute_zone_stats(h_map, m_map, q_map, zones["stripes"])
            st_dots = compute_zone_stats(h_map, m_map, q_map, zones["hex_dots"])

            rec = {
                "t_s": t_sim,
                "elapsed_s": round(elapsed, 1),
                "T_tip_max_C": round(tip_C, 2),
                "ctrl_cov": st_ctrl["cov_pct"], "ctrl_h": st_ctrl["h_avg_mm"], "ctrl_m": st_ctrl["m_g_m2"], "ctrl_q": st_ctrl["q_w_W_m2"],
                "strp_cov": st_strp["cov_pct"], "strp_h": st_strp["h_avg_mm"], "strp_m": st_strp["m_g_m2"], "strp_q": st_strp["q_w_W_m2"],
                "dots_cov": st_dots["cov_pct"], "dots_h": st_dots["h_avg_mm"], "dots_m": st_dots["m_g_m2"], "dots_q": st_dots["q_w_W_m2"],
            }
            history.append(rec)
            if t_sim in snap_times:
                snapshots_h[t_sim] = h_map.copy()
                snapshots_q[t_sim] = q_map.copy()

            vram_gb = cp.get_default_memory_pool().total_bytes() / (1024 ** 3)
            eta_min = (elapsed / step) * (n_steps - step) / 60.0
            print(
                f"  [t={t_sim:3d}s | {elapsed/60:5.1f}m | ETA {eta_min:4.1f}m | VRAM {vram_gb:.2f}GB | Ttip {tip_C:+.1f}°C] "
                f"cov(C/S/D)={st_ctrl['cov_pct']:5.1f}/{st_strp['cov_pct']:5.1f}/{st_dots['cov_pct']:5.1f}% | "
                f"m(C/S/D)={st_ctrl['m_g_m2']:5.2f}/{st_strp['m_g_m2']:5.2f}/{st_dots['m_g_m2']:5.2f} g/m²",
                flush=True,
            )

    cp.cuda.Stream.null.synchronize()
    total_wall_s = time.perf_counter() - t_start
    peak_vram_gb = cp.get_default_memory_pool().total_bytes() / (1024 ** 3)

    # 提取终态 y ≈ 10.0 mm 处 20 mm 全宽 x-z 截面 (仅 ~1 MB)
    j_mid = ny // 2
    phi_xz = cp.asnumpy(solver.phi[:, j_mid, :]).astype(np.float32)
    T_xz_C = (cp.asnumpy(solver.T[:, j_mid, :]) - 273.15).astype(np.float32)

    final_ctrl = compute_zone_stats(snapshots_h[900], m_map, snapshots_q[900], zones["control"])
    final_strp = compute_zone_stats(snapshots_h[900], m_map, snapshots_q[900], zones["stripes"])
    final_dots = compute_zone_stats(snapshots_h[900], m_map, snapshots_q[900], zones["hex_dots"])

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
        "final_900s": {
            "control": final_ctrl,
            "stripes": final_strp,
            "hex_dots": final_dots,
            "stripes_dm_vs_ctrl_pct": round((final_strp["m_g_m2"] - final_ctrl["m_g_m2"]) / final_ctrl["m_g_m2"] * 100.0, 2),
            "dots_dm_vs_ctrl_pct": round((final_dots["m_g_m2"] - final_ctrl["m_g_m2"]) / final_ctrl["m_g_m2"] * 100.0, 2),
        },
    }
    with (res_dir / "phase3_06_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    with (res_dir / "phase3_06_history.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    np.savez_compressed(
        OUT_DIR / "phase3_06_100M_snapshots.npz",
        phi_xz=phi_xz, T_xz_C=T_xz_C,
        **{f"h_{t}": snapshots_h[t] for t in sorted(snapshots_h)},
        **{f"q_{t}": snapshots_q[t] for t in sorted(snapshots_q)},
    )

    # --- 图 1：6 帧时间演化全景 (t = 30, 60, 120, 240, 450, 900 s) ---
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 9.6), constrained_layout=True)
    plot_ts = [30, 60, 120, 240, 450, 900]
    for ax, ts in zip(axes.flat, plot_ts):
        im = ax.imshow(
            snapshots_h[ts], origin="lower", extent=[0, lx_mm, 0, ly_mm],
            cmap="viridis", vmin=0.0, vmax=1.25, aspect="equal",
        )
        ax.axvline(5.0, color="white", ls="--", lw=1.0, alpha=0.8)
        ax.axvline(12.5, color="white", ls="--", lw=1.0, alpha=0.8)
        ax.set_title(f"t = {ts} s  (h_max = {snapshots_h[ts].max():.2f} mm)", fontsize=10.5)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        if ts == 30:
            ax.text(2.5, 19.0, "Control", color="w", ha="center", fontsize=8.5, fontweight="bold")
            ax.text(8.75, 19.0, "Stripes", color="w", ha="center", fontsize=8.5, fontweight="bold")
            ax.text(16.25, 19.0, "Hex-Dots", color="w", ha="center", fontsize=8.5, fontweight="bold")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.92, pad=0.015)
    cbar.set_label("Frost Thickness h (mm)")
    fig.suptitle(
        f"Phase 3.6 (100.08M Cells on Single RTX 4090, {peak_vram_gb:.2f} GB VRAM, {total_wall_s/60:.1f} min): "
        "Macroscale Biphilic Anti-Frosting Evolution (20×20 mm)",
        fontsize=12.2,
    )
    fig.savefig(fig_dir / "phase3_06_100M_biphilic_evolution.png", dpi=200)
    plt.close(fig)

    # --- 图 2：900 s 终态细节放大 + 20 mm 全宽 x-z 截面 + 分区传热传质定量曲线 ---
    fig = plt.figure(figsize=(15.2, 10.2), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.25, 0.85, 1.0])

    # Top-left: 900s full panorama
    ax0 = fig.add_subplot(gs[0, 0])
    im0 = ax0.imshow(snapshots_h[900], origin="lower", extent=[0, lx_mm, 0, ly_mm], cmap="viridis", vmin=0.0, vmax=1.25)
    ax0.axvline(5.0, color="w", ls="--", lw=1.0)
    ax0.axvline(12.5, color="w", ls="--", lw=1.0)
    ax0.set_title("(a) Full 20×20 mm Plate (t = 900 s, 100.08M cells)")
    ax0.set_xlabel("x (mm)"); ax0.set_ylabel("y (mm)")
    fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03, label="h (mm)")

    # Top-mid: Zoom on Biphilic Stripes at t = 120 s (dry-zone & MS fingers!)
    ax1 = fig.add_subplot(gs[0, 1])
    ix1a, ix1b = int(5.2 / lx_mm * nx), int(12.2 / lx_mm * nx)
    iy1a, iy1b = int(6.5 / ly_mm * ny), int(13.5 / ly_mm * ny)
    im1 = ax1.imshow(snapshots_h[120][iy1a:iy1b, ix1a:ix1b], origin="lower", extent=[5.2, 12.2, 6.5, 13.5], cmap="viridis", vmin=0.0, vmax=0.45)
    ax1.set_title("(b) Zoom: Biphilic Stripes Dry Channels (t = 120 s)")
    ax1.set_xlabel("x (mm)"); ax1.set_ylabel("y (mm)")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03, label="h (mm)")

    # Top-right: Zoom on Hex-Dots at t = 120 s (desert-beetle frost flowers!)
    ax2 = fig.add_subplot(gs[0, 2])
    ix2a, ix2b = int(12.8 / lx_mm * nx), int(19.8 / lx_mm * nx)
    im2 = ax2.imshow(snapshots_h[120][iy1a:iy1b, ix2a:ix2b], origin="lower", extent=[12.8, 19.8, 6.5, 13.5], cmap="viridis", vmin=0.0, vmax=0.45)
    ax2.set_title("(c) Zoom: Bio-Inspired Hex-Dots Moats (t = 120 s)")
    ax2.set_xlabel("x (mm)"); ax2.set_ylabel("y (mm)")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03, label="h (mm)")

    # Middle row: Full 20 mm x-z cross-section of ice fraction phi
    ax3 = fig.add_subplot(gs[1, :])
    im3 = ax3.imshow(phi_xz * 917.0, origin="lower", extent=[0, lx_mm, 0, lz_mm], cmap="YlGnBu", vmin=0.0, vmax=260.0, aspect="auto")
    ax3.axvline(5.0, color="r", ls="--", lw=1.2)
    ax3.axvline(12.5, color="r", ls="--", lw=1.2)
    ax3.set_title("(d) Full-Width 20 mm Cross-Section (y = 10 mm, t = 900 s): Local Frost Density ρ(x, z) [kg/m³]")
    ax3.set_xlabel("x (mm)"); ax3.set_ylabel("z (mm)")
    fig.colorbar(im3, ax=ax3, fraction=0.015, pad=0.01, label="kg/m³")

    # Bottom row: quantitative zone time-series
    t_arr = [r["t_s"] for r in history]
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.plot(t_arr, [r["ctrl_cov"] for r in history], "k-", lw=2.2, label="Control (N0=4 /mm²)")
    ax4.plot(t_arr, [r["strp_cov"] for r in history], "tab:blue", lw=2.2, label="Biphilic Stripes")
    ax4.plot(t_arr, [r["dots_cov"] for r in history], "tab:orange", lw=2.2, label="Biphilic Hex-Dots")
    ax4.set_title("(e) Cold-Wall Frost Coverage (%)")
    ax4.set_xlabel("Time (s)"); ax4.set_ylabel("Coverage (%)")
    ax4.grid(True, alpha=0.3); ax4.legend(fontsize=8.2)

    ax5 = fig.add_subplot(gs[2, 1])
    ax5.plot(t_arr, [r["ctrl_m"] for r in history], "k-", lw=2.2, label=f"Control ({final_ctrl['m_g_m2']:.1f} g/m²)")
    ax5.plot(t_arr, [r["strp_m"] for r in history], "tab:blue", lw=2.2, label=f"Stripes ({final_strp['m_g_m2']:.1f}, {summary['final_900s']['stripes_dm_vs_ctrl_pct']:+.1f}%)")
    ax5.plot(t_arr, [r["dots_m"] for r in history], "tab:orange", lw=2.2, label=f"Hex-Dots ({final_dots['m_g_m2']:.1f}, {summary['final_900s']['dots_dm_vs_ctrl_pct']:+.1f}%)")
    ax5.set_title("(f) Accumulated Frost Mass per Area m(t)")
    ax5.set_xlabel("Time (s)"); ax5.set_ylabel("Mass (g/m²)")
    ax5.grid(True, alpha=0.3); ax5.legend(fontsize=8.0)

    ax6 = fig.add_subplot(gs[2, 2])
    ax6.plot(t_arr, [r["ctrl_q"] for r in history], "k-", lw=2.2, label=f"Control ({final_ctrl['q_w_W_m2']:.0f} W/m²)")
    ax6.plot(t_arr, [r["strp_q"] for r in history], "tab:blue", lw=2.2, label=f"Stripes ({final_strp['q_w_W_m2']:.0f} W/m²)")
    ax6.plot(t_arr, [r["dots_q"] for r in history], "tab:orange", lw=2.2, label=f"Hex-Dots ({final_dots['q_w_W_m2']:.0f} W/m²)")
    ax6.set_title("(g) Regional Cold-Wall Heat Flux q_w(t)")
    ax6.set_xlabel("Time (s)"); ax6.set_ylabel("q_w (W/m²)")
    ax6.grid(True, alpha=0.3); ax6.legend(fontsize=8.2)

    fig.suptitle("Phase 3.6: 100.08-Million-Cell Biphilic Patterned Cold Plate — Morphology, Cross-Section & Zone Metrics", fontsize=12.2)
    fig.savefig(fig_dir / "phase3_06_100M_biphilic_panorama_and_metrics.png", dpi=200)
    plt.close(fig)

    print(f"\n=== Phase 3.6 完成！总耗时 {total_wall_s/60:.2f} min ({summary['ms_per_step']} ms/step), 峰值显存 {peak_vram_gb:.2f} GB ===", flush=True)
    print(json.dumps(summary["final_900s"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
