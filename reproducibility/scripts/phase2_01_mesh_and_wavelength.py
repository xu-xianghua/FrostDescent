#!/usr/bin/env python3
"""
phase2_01_mesh_and_wavelength.py
论文 Phase 2.1 可重复验证脚本：
检验严格无融化干结霜（T_amb=+5°C, T_w=-15°C, RH=75%, h_conv=25, t=600 s）在单中心种子（仅 1 个核，
所有外围霜“树”均由失稳与竞争自发形成）条件下的：
1. 宏观性质网格无关性与拓扑一致性（40 / 30 / 20 / 15 μm hex_prism + 20 μm cartesian）；
2. 霜“树”特征截面积/间距 λ_tree 是否随网格加密（40 → 15 μm）收敛（局部极大值计数 & 2D 径向功率谱峰值）。

输出固定写入：
- paper/figures/phase2_01_mesh_and_wavelength.png
- paper/results/phase2_01_summary.json
- paper/results/phase2_01_summary.csv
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
from scipy.ndimage import gaussian_filter, maximum_filter

from frostdescent import GPUBoxFrostSolver


def build_single_center_seed(
    nx: int, ny: int, nz: int, d_cc: float, dy_row: float, dz: float,
    lx_mm: float, ly_mm: float, grid_type: str, seed_radius_mm: float = 0.055, seed_phi: float = 0.12
) -> np.ndarray:
    phi0 = np.zeros((nz, ny, nx), dtype=np.float64)
    xc, yc = 0.5 * lx_mm, 0.5 * ly_mm
    iz_max = min(nz, int(np.ceil((seed_radius_mm * 1e-3) / dz)) + 1)
    zs_mm = (np.arange(iz_max, dtype=np.float64) + 0.5) * dz * 1000.0
    xs_base = (np.arange(nx, dtype=np.float64) + 0.5) * (d_cc * 1000.0)
    ys = (np.arange(ny, dtype=np.float64) + 0.5) * (dy_row * 1000.0)
    if grid_type == "hex_prism":
        shift = (np.arange(ny, dtype=np.float64) % 2) * (0.5 * d_cc * 1000.0)
        X2 = xs_base[None, :] + shift[:, None]
    else:
        X2 = np.broadcast_to(xs_base[None, :], (ny, nx))
    Y2 = np.broadcast_to(ys[:, None], (ny, nx))
    dist2 = (X2[None, :, :] - xc) ** 2 + (Y2[None, :, :] - yc) ** 2 + zs_mm[:, None, None] ** 2
    phi0[:iz_max][dist2 <= seed_radius_mm ** 2] = seed_phi
    return phi0


def resample_to_uniform_grid(h_map: np.ndarray, dx_s_mm: float, dy_s_mm: float, lx_mm: float, ly_mm: float, grid_type: str, n_uni: int = 200):
    """重采样至统一 200x200 物理网格 (step=10 μm)，便于无偏测量功率谱与霜柱直径。"""
    from scipy.interpolate import griddata
    ny, nx = h_map.shape
    xs_base = (np.arange(nx) + 0.5) * dx_s_mm
    ys = (np.arange(ny) + 0.5) * dy_s_mm
    if grid_type == "hex_prism":
        shift = (np.arange(ny) % 2) * (0.5 * dx_s_mm)
        X = xs_base[None, :] + shift[:, None]
    else:
        X = np.broadcast_to(xs_base[None, :], (ny, nx))
    Y = np.broadcast_to(ys[:, None], (ny, nx))

    gx = np.linspace(0.05, lx_mm - 0.05, n_uni)
    gy = np.linspace(0.05, ly_mm - 0.05, n_uni)
    GX, GY = np.meshgrid(gx, gy)
    H_uni = griddata(np.column_stack([X.ravel(), Y.ravel()]), h_map.ravel(), (GX, GY), method="nearest")
    return H_uni, (gx[1] - gx[0])


def measure_pattern_scales(H_uni: np.ndarray, step_mm: float):
    """测量 2D 霜冠特征尺度：1) 局部极大值计数等价圆直径; 2) 2D FFT 径向功率谱主波长。"""
    H_sm = gaussian_filter(H_uni, sigma=2.5)  # 25 μm 平滑滤波，滤除单网格锯齿
    win = max(3, int(round(0.10 / step_mm)) | 1)  # ~100 μm 邻域极值窗口
    loc_max = (H_sm == maximum_filter(H_sm, size=win)) & (H_sm > 0.45 * np.mean(H_sm))
    # 排除外边缘 1 像素
    loc_max[0, :] = loc_max[-1, :] = loc_max[:, 0] = loc_max[:, -1] = False
    n_peaks = int(np.sum(loc_max))
    area_mm2 = (H_uni.shape[0] * step_mm) * (H_uni.shape[1] * step_mm)
    d_equiv_mm = float(np.sqrt(4.0 * area_mm2 / (np.pi * max(n_peaks, 1))))

    # 2D FFT 径向功率谱（扣除均值）
    H_fluc = H_sm - np.mean(H_sm)
    win2d = np.outer(np.hanning(H_uni.shape[0]), np.hanning(H_uni.shape[1]))
    F = np.abs(np.fft.fftshift(np.fft.fft2(H_fluc * win2d))) ** 2
    n = H_uni.shape[0]
    freqs = np.fft.fftshift(np.fft.fftfreq(n, d=step_mm))  # cycles / mm
    FX, FY = np.meshgrid(freqs, freqs)
    KR = np.hypot(FX, FY)
    # 在物理波段 lambda in [0.08, 0.70] mm 内求径向均值主峰
    k_bins = np.linspace(1.0 / 0.70, 1.0 / 0.08, 45)
    psd_rad = []
    k_centers = 0.5 * (k_bins[:-1] + k_bins[1:])
    for k0, k1 in zip(k_bins[:-1], k_bins[1:]):
        mk = (KR >= k0) & (KR < k1)
        psd_rad.append(float(np.mean(F[mk])) if np.any(mk) else 0.0)
    psd_rad = np.array(psd_rad)
    # 加权质心波长与峰值波长
    k_peak = float(k_centers[np.argmax(psd_rad)])
    lambda_peak_mm = 1.0 / k_peak
    lambda_centers = 1.0 / k_centers
    return n_peaks, d_equiv_mm, lambda_peak_mm, lambda_centers, psd_rad / max(np.max(psd_rad), 1e-30)


def run_one(dx_um: float, grid_type: str, total_time: float = 600.0, dt: float = 0.50):
    lx_mm, ly_mm, lz_mm = 2.0, 2.0, 2.0
    dz = dx_um * 1e-6
    if grid_type == "hex_prism":
        dx_s = dz * np.sqrt(2.0 / np.sqrt(3.0))
        dy_s = 0.5 * np.sqrt(3.0) * dx_s
    else:
        dx_s = dy_s = dz
    nx = int(round((lx_mm * 1e-3) / dx_s))
    ny = int(round((ly_mm * 1e-3) / dy_s))
    nz = int(round((lz_mm * 1e-3) / dz))

    solver = GPUBoxFrostSolver(
        nx=nx, ny=ny, nz=nz, dx=dx_s, dy=dy_s, dz=dz,
        T_wall=258.15, T_amb=278.15, rh_amb=0.75, h_conv=25.0,
        threshold_mode="hermes", grid_type=grid_type,
        thermal_conductivity_mode="vrh", diffusion_model="bruggeman",
        boundary_resistance_mode="compensated", pcg_tol=1e-6, pcg_check_every=10,
    )
    phi0 = build_single_center_seed(nx, ny, nz, dx_s, dy_s, dz, lx_mm, ly_mm, grid_type)
    solver.set_initial_phi(phi0)
    del phi0

    n_steps = int(round(total_time / dt))
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        solver.step(dt)
    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0

    m = solver.compute_metrics()
    mask = solver.phi >= 0.02
    any_f = cp.any(mask, axis=0)
    rev_idx = cp.argmax(mask[::-1, :, :], axis=0)
    h_map = cp.asnumpy(cp.where(any_f, (nz - 1 - rev_idx + 1) * dz * 1000.0, 0.0))
    cov_pct = float(cp.mean(any_f.astype(cp.float64)).item()) * 100.0
    rq_mm = float(np.std(h_map))

    H_uni, step_mm = resample_to_uniform_grid(h_map, dx_s * 1000.0, dy_s * 1000.0, lx_mm, ly_mm, grid_type)
    n_peaks, d_equiv, lam_peak, lam_axis, psd_norm = measure_pattern_scales(H_uni, step_mm)

    print(
        f"  [{grid_type:9s} dx={dx_um:4.0f}μm | {nx:3d}x{ny:3d}x{nz:3d}={nx*ny*nz:9,d} | {wall_s:5.1f}s] "
        f"h_avg={m['mean_thickness_mm']:.3f}mm, h_max={m['max_thickness_mm']:.3f}mm, ρ={m['mean_frost_density_kg_m3']:.1f}, "
        f"m={m['mass_per_area_kg_m2']*1000:.2f} g/m², q_w={m['q_wall_W_m2']:.1f}, "
        f"N_trees={n_peaks:3d}, d_tree={d_equiv:.3f}mm, λ_FFT={lam_peak:.3f}mm",
        flush=True,
    )
    return {
        "grid_type": grid_type,
        "dx_um": dx_um,
        "n_cells": nx * ny * nz,
        "wall_s": wall_s,
        "cov_pct": cov_pct,
        "h_avg": m["mean_thickness_mm"],
        "h_max": m["max_thickness_mm"],
        "Rq": rq_mm,
        "rho_eff": m["mean_frost_density_kg_m3"],
        "m_g_m2": m["mass_per_area_kg_m2"] * 1000.0,
        "q_w": m["q_wall_W_m2"],
        "n_peaks": n_peaks,
        "d_tree_mm": d_equiv,
        "lambda_fft_mm": lam_peak,
        "H_uni": H_uni,
        "lam_axis": lam_axis,
        "psd_norm": psd_norm,
    }


def main():
    fig_dir = PAPER_DIR / "figures"
    res_dir = PAPER_DIR / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    print("=== Phase 2.1: 单中心核自发枝晶分裂——网格无关性与特征树冠尺度检验 (2×2×2 mm, t=600 s) ===", flush=True)
    specs = [
        ("hex_prism", 40.0),
        ("hex_prism", 30.0),
        ("hex_prism", 20.0),
        ("hex_prism", 15.0),
        ("cartesian", 20.0),
    ]
    results = {}
    for gtype, dx in specs:
        results[(gtype, dx)] = run_one(dx, gtype)

    ref = results[("hex_prism", 15.0)]
    rows = []
    for gtype, dx in specs:
        r = results[(gtype, dx)]
        rows.append({
            "case_id": f"{gtype}_{int(dx)}um",
            "grid_type": gtype,
            "dx_um": dx,
            "n_cells": r["n_cells"],
            "wall_s": round(r["wall_s"], 1),
            "h_avg_mm": round(r["h_avg"], 4),
            "h_max_mm": round(r["h_max"], 4),
            "Rq_mm": round(r["Rq"], 4),
            "rho_eff_kg_m3": round(r["rho_eff"], 2),
            "m_g_m2": round(r["m_g_m2"], 2),
            "q_w_W_m2": round(r["q_w"], 1),
            "n_trees": r["n_peaks"],
            "d_tree_mm": round(r["d_tree_mm"], 3),
            "lambda_fft_mm": round(r["lambda_fft_mm"], 3),
            "dh_vs_15um_pct": round((r["h_avg"] - ref["h_avg"]) / ref["h_avg"] * 100.0, 2),
            "dm_vs_15um_pct": round((r["m_g_m2"] - ref["m_g_m2"]) / ref["m_g_m2"] * 100.0, 2),
            "dq_vs_15um_pct": round((r["q_w"] - ref["q_w"]) / ref["q_w"] * 100.0, 2),
        })

    with (res_dir / "phase2_01_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(rows, fp, indent=2, ensure_ascii=False)
    with (res_dir / "phase2_01_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # --- 绘图：上排 4 个精细形貌对比 (hex 40 / hex 20 / hex 15 / cart 20)，下排 收敛曲线 & FFT 功率谱 ---
    fig = plt.figure(figsize=(15.8, 8.2))
    gs = fig.add_gridspec(2, 12, wspace=0.52, hspace=0.35, left=0.05, right=0.97, top=0.90, bottom=0.08)
    show_list = [("hex_prism", 40.0), ("hex_prism", 20.0), ("hex_prism", 15.0), ("cartesian", 20.0)]
    vmax = max(float(np.max(results[k]["H_uni"])) for k in show_list)

    for idx, k in enumerate(show_list):
        r = results[k]
        ax = fig.add_subplot(gs[0, idx * 3 : (idx + 1) * 3])
        im = ax.imshow(r["H_uni"], origin="lower", extent=[0, 2.0, 0, 2.0], aspect="equal", cmap="viridis", vmin=0.0, vmax=vmax)
        ax.set_title(
            f"{k[0]} dx={int(k[1])}μm\nh={r['h_avg']:.3f}mm, d_tree={r['d_tree_mm']:.2f}mm (N={r['n_peaks']})",
            fontsize=9.2,
        )
        ax.set_xlabel("x (mm)")
        if idx == 0:
            ax.set_ylabel("y (mm)")
        fig.colorbar(im, ax=ax, shrink=0.76, label="h (mm)")

    # 左下: 宏观性质 & 特征树距 d_tree 随网格加密收敛曲线
    ax_conv = fig.add_subplot(gs[1, 0:6])
    dxs = [40.0, 30.0, 20.0, 15.0]
    ax_conv.plot(dxs, [results[("hex_prism", d)]["h_avg"] for d in dxs], "o-", lw=2.2, label="h_avg (mm)")
    ax_conv.plot(dxs, [results[("hex_prism", d)]["d_tree_mm"] for d in dxs], "s-", lw=2.2, label="Mean colony diameter d_tree (mm)")
    ax_conv.plot(dxs, [results[("hex_prism", d)]["lambda_fft_mm"] for d in dxs], "^--", lw=2.0, label="FFT dominant wavelength λ (mm)")
    ax_conv.scatter([20.0], [results[("cartesian", 20.0)]["h_avg"]], marker="D", s=80, color="tab:blue", zorder=6, label="Cartesian 20μm h_avg")
    ax_conv.scatter([20.0], [results[("cartesian", 20.0)]["d_tree_mm"]], marker="D", s=80, color="tab:orange", zorder=6, label="Cartesian 20μm d_tree")
    ax_conv.invert_xaxis()
    ax_conv.set_title("Mesh Convergence: Macroscopic h_avg & Pattern Scale d_tree (40 → 15 μm)")
    ax_conv.set_xlabel("Mesh Size dx (μm)  [Refining ->]")
    ax_conv.set_ylabel("Length Scale (mm)")
    ax_conv.grid(True, alpha=0.3)
    ax_conv.legend(fontsize=8.0, ncol=2)

    # 右下: 2D FFT 径向功率谱 (展示特征波长锁定)
    ax_psd = fig.add_subplot(gs[1, 6:12])
    styles = {
        ("hex_prism", 40.0): ("tab:gray", "--"),
        ("hex_prism", 30.0): ("tab:green", "-."),
        ("hex_prism", 20.0): ("tab:blue", "-"),
        ("hex_prism", 15.0): ("tab:red", "-"),
        ("cartesian", 20.0): ("black", ":"),
    }
    for k in specs:
        r = results[k]
        col, ls = styles[k]
        ax_psd.plot(r["lam_axis"], r["psd_norm"], ls=ls, color=col, lw=2.0, label=f"{k[0]} {int(k[1])}μm (λ={r['lambda_fft_mm']:.2f}mm)")
    ax_psd.set_title("Radial Spatial Power Spectrum: Diffusion-Selected Wavelength")
    ax_psd.set_xlabel("Spatial Wavelength λ (mm)")
    ax_psd.set_ylabel("Normalized PSD")
    ax_psd.grid(True, alpha=0.3)
    ax_psd.legend(fontsize=8.2)

    fig.suptitle("Phase 2.1: Mesh Independence & Characteristic Colony Scale (Single Seed, T_amb=+5°C, t=600 s)", fontsize=12)
    fig.savefig(fig_dir / "phase2_01_mesh_and_wavelength.png", dpi=180)
    plt.close(fig)
    print(f"\nPhase 2.1 图件与数据已归档至: {fig_dir} 与 {res_dir}", flush=True)


if __name__ == "__main__":
    main()
