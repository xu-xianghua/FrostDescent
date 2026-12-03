#!/usr/bin/env python3
"""
large_scale_10mm_hex_3d.py
大规模 3D 结霜基准算例：10 × 10 × 2.0 mm 冷板，20 μm 等面积正六棱柱网格（~2500 万单元），
400 个随机分布冰核，Hermes(2009) 零调参各向同性物理闭合，自动在 h_max >= 1.50 mm 时停止。
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cupy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from frostdescent import GPUBoxFrostSolver, save_history_csv


def build_fast_hex_seeds(
    nx: int,
    ny: int,
    nz: int,
    d_cc: float,
    dy_row: float,
    dz: float,
    lx_mm: float,
    ly_mm: float,
    nuclei_grid_n: int = 20,
    seed_radius_mm: float = 0.055,
    seed_phi: float = 0.12,
    random_seed: int = 42,
) -> np.ndarray:
    """在 2500 万单元的底层局部包围盒内高速播撒 400 个随机冰核（< 0.1 s）。"""
    rng = np.random.default_rng(random_seed)
    mx = 0.025 * lx_mm
    my = 0.025 * ly_mm
    gx = np.linspace(mx, lx_mm - mx, nuclei_grid_n)
    gy = np.linspace(my, ly_mm - my, nuclei_grid_n)
    jitter = 0.25 * (gx[1] - gx[0]) if nuclei_grid_n > 1 else 0.0

    phi0 = np.zeros((nz, ny, nx), dtype=np.float64)
    iz_max = min(nz, int(np.ceil((seed_radius_mm * 1e-3) / dz)) + 1)
    zs_mm = (np.arange(iz_max, dtype=np.float64) + 0.5) * dz * 1000.0
    d_cc_mm = d_cc * 1000.0
    dy_mm = dy_row * 1000.0
    rx_cells = int(np.ceil(seed_radius_mm / d_cc_mm)) + 2
    ry_cells = int(np.ceil(seed_radius_mm / dy_mm)) + 2

    for xc0 in gx:
        for yc0 in gy:
            xc = float(xc0 + rng.uniform(-jitter, jitter))
            yc = float(yc0 + rng.uniform(-jitter, jitter))
            pv = float(seed_phi * rng.uniform(0.85, 1.15))

            ix_c = int(round(xc / d_cc_mm))
            iy_c = int(round(yc / dy_mm))
            i0, i1 = max(0, ix_c - rx_cells), min(nx, ix_c + rx_cells + 1)
            j0, j1 = max(0, iy_c - ry_cells), min(ny, iy_c + ry_cells + 1)

            js = np.arange(j0, j1, dtype=np.float64)
            is_ = np.arange(i0, i1, dtype=np.float64)
            row_shift = (np.arange(j0, j1) % 2) * (0.5 * d_cc_mm)
            X_loc = (is_[None, :] + 0.5) * d_cc_mm + row_shift[:, None]
            Y_loc = np.broadcast_to(((js + 0.5) * dy_mm)[:, None], (j1 - j0, i1 - i0))

            dist2 = (X_loc[None, :, :] - xc) ** 2 + (Y_loc[None, :, :] - yc) ** 2 + zs_mm[:, None, None] ** 2
            mask = dist2 <= (seed_radius_mm ** 2)
            sub = phi0[:iz_max, j0:j1, i0:i1]
            sub[mask] = np.maximum(sub[mask], pv)
    return phi0


def compute_gpu_height_and_coverage(solver: GPUBoxFrostSolver, threshold: float = 0.02):
    mask = solver.phi >= threshold
    any_f = cp.any(mask, axis=0)
    rev_idx = cp.argmax(mask[::-1, :, :], axis=0)
    top_iz = solver.nz - 1 - rev_idx
    h_map_mm = cp.where(any_f, (top_iz + 1) * solver.dz * 1000.0, 0.0)
    coverage = float(cp.mean(any_f.astype(cp.float64)).item()) * 100.0
    return h_map_mm, coverage


def main():
    parser = argparse.ArgumentParser(description="10x10x2 mm, 20 μm 六棱柱大规模 3D 结霜测试")
    parser.add_argument("--lx-mm", type=float, default=10.0)
    parser.add_argument("--ly-mm", type=float, default=10.0)
    parser.add_argument("--lz-mm", type=float, default=2.0)
    parser.add_argument("--dx-um", type=float, default=20.0)
    parser.add_argument("--T-wall-C", type=float, default=-15.0)
    parser.add_argument("--T-amb-C", type=float, default=10.0)
    parser.add_argument("--rh-amb", type=float, default=0.80)
    parser.add_argument("--h-conv", type=float, default=25.0)
    parser.add_argument("--nuclei-grid-n", type=int, default=20)
    parser.add_argument("--dt", type=float, default=0.25)
    parser.add_argument("--pcg-tol", type=float, default=1e-8)
    parser.add_argument("--pcg-check-every", type=int, default=5)
    parser.add_argument("--max-time", type=float, default=900.0)
    parser.add_argument("--max-height-mm", type=float, default=1.50)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path(__file__).resolve().parent.parent / "output/large_scale_10mm_hex_20um"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    dz = args.dx_um * 1e-6
    d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
    dy_row = 0.5 * np.sqrt(3.0) * d_cc
    nx = int(round((args.lx_mm * 1e-3) / d_cc))
    ny = int(round((args.ly_mm * 1e-3) / dy_row))
    nz = int(round((args.lz_mm * 1e-3) / dz))
    n_cells = nx * ny * nz

    print(
        f"=== 大规模 GPU 3D 正六棱柱结霜算例 ===\n"
        f"  计算域: {args.lx_mm:.1f} × {args.ly_mm:.1f} × {args.lz_mm:.1f} mm\n"
        f"  网格  : {nx} × {ny} × {nz} = {n_cells:,} 单元 (等面积 dx={args.dx_um:.0f} μm, d_cc={d_cc*1e6:.2f} μm)\n"
        f"  工况  : T_wall={args.T_wall_C:.1f}°C, T_amb={args.T_amb_C:.1f}°C, RH={args.rh_amb*100:.0f}%, h_conv={args.h_conv}\n"
        f"  冰核  : {args.nuclei_grid_n}×{args.nuclei_grid_n} = {args.nuclei_grid_n**2} 核, 闭合=Hermes(2009) 零调参\n"
        f"  停止  : t >= {args.max_time:.0f} s 或 h_max >= {args.max_height_mm:.2f} mm (dt={args.dt} s)",
        flush=True,
    )

    solver = GPUBoxFrostSolver(
        nx=nx, ny=ny, nz=nz,
        dx=d_cc, dy=dy_row, dz=dz,
        T_wall=args.T_wall_C + 273.15,
        T_amb=args.T_amb_C + 273.15,
        rh_amb=args.rh_amb,
        h_conv=args.h_conv,
        threshold_mode="hermes",
        grid_type="hex_prism",
        pcg_tol=args.pcg_tol,
        pcg_check_every=args.pcg_check_every,
    )
    t_seed = time.perf_counter()
    phi0 = build_fast_hex_seeds(
        nx, ny, nz, d_cc, dy_row, dz, args.lx_mm, args.ly_mm,
        nuclei_grid_n=args.nuclei_grid_n,
    )
    solver.set_initial_phi(phi0)
    del phi0
    print(f"  初始化 400 冰核完成 ({time.perf_counter() - t_seed:.2f} s)", flush=True)

    n_steps_max = int(round(args.max_time / args.dt))
    rec_every = int(round(10.0 / args.dt))      # 每 10 s 记录曲线
    print_every = int(round(30.0 / args.dt))    # 每 30 s 打印日志
    profile_times = {60.0, 120.0, 240.0, 360.0, 480.0, 600.0, 750.0, 900.0}

    history = []
    profile_snaps = []
    m0 = solver.compute_metrics()
    _, cov0 = compute_gpu_height_and_coverage(solver)
    history.append({
        "step": 0, "t": 0.0, "coverage_pct": cov0,
        **{k: v for k, v in m0.items() if not isinstance(v, np.ndarray)},
    })

    mempool = cp.get_default_memory_pool()
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()

    final_m = m0
    final_cov = cov0
    final_t = 0.0
    final_step = 0
    peak_vram_gb = 0.0
    stop_reason = "max_time"

    for step in range(1, n_steps_max + 1):
        solver.step(args.dt)
        t_cur = step * args.dt

        if step == 5 or step % rec_every == 0 or step == n_steps_max:
            m = solver.compute_metrics()
            _, cov = compute_gpu_height_and_coverage(solver)
            vram_gb = mempool.total_bytes() / (1024 ** 3)
            peak_vram_gb = max(peak_vram_gb, vram_gb)

            if step % rec_every == 0 or m["max_thickness_mm"] >= args.max_height_mm or step == n_steps_max:
                history.append({
                    "step": step, "t": t_cur, "coverage_pct": cov,
                    **{k: v for k, v in m.items() if not isinstance(v, np.ndarray)},
                })

            if round(t_cur, 2) in profile_times:
                profile_snaps.append({"t": t_cur, "density_profile_z": m["density_profile_z"]})

            hit_hmax = m["max_thickness_mm"] >= args.max_height_mm
            if step == 5 or step % print_every == 0 or hit_hmax or step == n_steps_max:
                cp.cuda.Stream.null.synchronize()
                elapsed = time.perf_counter() - t0
                ms_per_step = elapsed / step * 1000.0
                print(
                    f"  [t={t_cur:5.1f}s | wall={elapsed:6.1f}s | {ms_per_step:5.1f} ms/step | VRAM={vram_gb:4.1f}GB] "
                    f"h_avg={m['mean_thickness_mm']:.3f}mm, h_max={m['max_thickness_mm']:.3f}mm, "
                    f"ρ_eff={m['mean_frost_density_kg_m3']:.1f} kg/m³, cov={cov:5.1f}%, "
                    f"m={m['mass_per_area_kg_m2']*1000:.2f} g/m², q_w={m['q_wall_W_m2']:.1f} W/m²",
                    flush=True,
                )

            final_m = m
            final_cov = cov
            final_t = t_cur
            final_step = step

            if hit_hmax:
                stop_reason = f"h_max >= {args.max_height_mm:.2f} mm"
                break

    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0
    if not profile_snaps or abs(profile_snaps[-1]["t"] - final_t) > 1.0:
        profile_snaps.append({"t": final_t, "density_profile_z": final_m["density_profile_z"]})

    # 计算生长指数 (t >= 60 s)
    ts_arr = np.array([h["t"] for h in history])
    hs_arr = np.array([h["mean_thickness_mm"] for h in history])
    fit_m = (ts_arr >= 60.0) & (hs_arr > 0.01)
    growth_exp = float(np.polyfit(np.log(ts_arr[fit_m]), np.log(hs_arr[fit_m]), 1)[0]) if np.sum(fit_m) >= 3 else float("nan")

    # 在 GPU 上提取 2D 高度图与峰值/中心截面，避免无谓拷贝全部 3D 场
    h_map_gpu, _ = compute_gpu_height_and_coverage(solver)
    h_map = cp.asnumpy(h_map_gpu)
    peak_iy, peak_ix = np.unravel_index(np.argmax(h_map), h_map.shape)

    phi_xz = cp.asnumpy(solver.phi[:, peak_iy, :])
    T_xz = cp.asnumpy(solver.T[:, peak_iy, :]) - 273.15
    rho_v_xz = cp.asnumpy(solver.rho_v[:, peak_iy, :]) * 1000.0

    # 保存历史与摘要
    save_history_csv(history, out_dir / "frost_history.csv")
    np.savez_compressed(
        out_dir / "summary_slices.npz",
        h_map_mm=h_map.astype(np.float32),
        phi_xz=phi_xz.astype(np.float32),
        T_xz_C=T_xz.astype(np.float32),
        rho_v_xz_g_m3=rho_v_xz.astype(np.float32),
        density_profile_z=final_m["density_profile_z"].astype(np.float32),
    )

    summary = {
        "domain_mm": [args.lx_mm, args.ly_mm, args.lz_mm],
        "grid_shape": [nx, ny, nz],
        "n_cells": n_cells,
        "dx_um_equiv": args.dx_um,
        "d_cc_um": d_cc * 1e6,
        "n_nuclei": args.nuclei_grid_n ** 2,
        "stop_reason": stop_reason,
        "final_time_s": final_t,
        "total_steps": final_step,
        "wall_s": wall_s,
        "ms_per_step": wall_s / max(final_step, 1) * 1000.0,
        "peak_vram_gb": peak_vram_gb,
        "growth_exponent": growth_exp,
        "h_avg_mm": final_m["mean_thickness_mm"],
        "h_max_mm": final_m["max_thickness_mm"],
        "h_std_mm": float(np.std(h_map)),
        "rho_eff_kg_m3": final_m["mean_frost_density_kg_m3"],
        "coverage_pct": final_cov,
        "mass_g_m2": final_m["mass_per_area_kg_m2"] * 1000.0,
        "q_wall_W_m2": final_m["q_wall_W_m2"],
        "avg_diff_iters": solver.total_diff_iters / max(final_step, 1),
        "avg_heat_iters": solver.total_heat_iters / max(final_step, 1),
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)

    print(
        f"\n=== 大规模测试完成 ({stop_reason}) ===\n"
        f"  t_final={final_t:.1f} s ({final_step} 步), 总耗时={wall_s:.1f} s ({summary['ms_per_step']:.1f} ms/step), 峰值显存={peak_vram_gb:.2f} GB\n"
        f"  h_avg={summary['h_avg_mm']:.3f} mm (std={summary['h_std_mm']:.3f} mm, t^{growth_exp:.2f}), h_max={summary['h_max_mm']:.3f} mm\n"
        f"  ρ_eff={summary['rho_eff_kg_m3']:.1f} kg/m³, 覆盖率={final_cov:.1f}%, m={summary['mass_g_m2']:.2f} g/m², q_w={summary['q_wall_W_m2']:.1f} W/m²\n"
        f"  平均 PCG 迭代: 扩散 {summary['avg_diff_iters']:.1f} 次/步, 导热 {summary['avg_heat_iters']:.1f} 次/步",
        flush=True,
    )

    # --- 图 1：10×10 mm 全局俯视高度图 + 中心 2.5×2.5 mm 放大图 + 高度分布直方图 ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)
    im0 = axes[0].imshow(
        h_map, origin="lower", extent=[0, args.lx_mm, 0, args.ly_mm],
        aspect="equal", cmap="viridis", vmin=0.0, vmax=args.max_height_mm,
    )
    axes[0].add_patch(plt.Rectangle((3.75, 3.75), 2.5, 2.5, fill=False, edgecolor="white", lw=1.4, ls="--"))
    axes[0].axhline((peak_iy + 0.5) * dy_row * 1000.0, color="red", lw=0.8, ls=":")
    axes[0].set_title(
        f"Full 10×10 mm Plate (25M Hex-Prism, t={final_t:.0f}s)\n"
        f"h_avg={summary['h_avg_mm']:.3f} mm, h_max={summary['h_max_mm']:.3f} mm, cov={final_cov:.1f}%"
    )
    axes[0].set_xlabel("x (mm)")
    axes[0].set_ylabel("y (mm)")
    fig.colorbar(im0, ax=axes[0], shrink=0.82, label="h (mm)")

    # 中心 2.5×2.5 mm 局部放大（用真实蜂窝坐标散点绘制以保留六角细节）
    x_min, x_max = 3.75, 6.25
    y_min, y_max = 3.75, 6.25
    i0 = max(0, int(x_min / (d_cc * 1000.0)) - 1)
    i1 = min(nx, int(x_max / (d_cc * 1000.0)) + 2)
    j0 = max(0, int(y_min / (dy_row * 1000.0)) - 1)
    j1 = min(ny, int(y_max / (dy_row * 1000.0)) + 2)
    js_z = np.arange(j0, j1, dtype=np.float64)
    is_z = np.arange(i0, i1, dtype=np.float64)
    shift_z = (np.arange(j0, j1) % 2) * (0.5 * d_cc * 1000.0)
    Xz = (is_z[None, :] + 0.5) * (d_cc * 1000.0) + shift_z[:, None]
    Yz = np.broadcast_to(((js_z + 0.5) * (dy_row * 1000.0))[:, None], (j1 - j0, i1 - i0))
    sc1 = axes[1].scatter(
        Xz.ravel(), Yz.ravel(), c=h_map[j0:j1, i0:i1].ravel(),
        s=5.5, marker="h", cmap="viridis", vmin=0.0, vmax=args.max_height_mm, edgecolors="none",
    )
    axes[1].set_xlim(x_min, x_max)
    axes[1].set_ylim(y_min, y_max)
    axes[1].set_aspect("equal")
    axes[1].set_title("Zoomed 2.5×2.5 mm Center\n(6-Fold Hexagonal Colonies Coalescing)")
    axes[1].set_xlabel("x (mm)")
    axes[1].set_ylabel("y (mm)")
    fig.colorbar(sc1, ax=axes[1], shrink=0.82, label="h (mm)")

    axes[2].hist(h_map.ravel(), bins=45, color="steelblue", edgecolor="white", alpha=0.88, density=True)
    axes[2].axvline(summary["h_avg_mm"], color="tab:orange", lw=2.0, ls="--", label=f"Mean = {summary['h_avg_mm']:.3f} mm")
    axes[2].axvline(summary["h_max_mm"], color="tab:red", lw=1.6, ls=":", label=f"Max = {summary['h_max_mm']:.3f} mm")
    axes[2].set_title(f"Frost Height Distribution\n(std = {summary['h_std_mm']:.3f} mm, CV = {summary['h_std_mm']/max(summary['h_avg_mm'],1e-9):.2f})")
    axes[2].set_xlabel("Local Frost Height h (mm)")
    axes[2].set_ylabel("Probability Density")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    fig.suptitle("Large-Scale 3D Hex-Prism Frost Morphology (10×10×2 mm, 20 μm, 25M Cells, Hermes 2009)", fontsize=12)
    fig.savefig(out_dir / "morphology_topdown_10mm.png", dpi=180)
    plt.close(fig)

    # --- 图 2：10×2 mm 全宽 x-z 多物理场截面 ---
    fig, axes = plt.subplots(3, 1, figsize=(13.0, 7.6), sharex=True, constrained_layout=True)
    ext_xz = [0.0, args.lx_mm, 0.0, args.lz_mm]
    im_p = axes[0].imshow(phi_xz, origin="lower", extent=ext_xz, aspect="auto", cmap="Blues", vmin=0.0, vmax=0.45)
    axes[0].set_title(f"Frost Volume Fraction φ (x-z Slice at y={(peak_iy+0.5)*dy_row*1000:.2f} mm, t={final_t:.0f}s)")
    axes[0].set_ylabel("z (mm)")
    fig.colorbar(im_p, ax=axes[0], shrink=0.88, label="φ")

    im_t = axes[1].imshow(T_xz, origin="lower", extent=ext_xz, aspect="auto", cmap="coolwarm")
    axes[1].set_title("Temperature Field T (°C)")
    axes[1].set_ylabel("z (mm)")
    fig.colorbar(im_t, ax=axes[1], shrink=0.88, label="°C")

    im_r = axes[2].imshow(rho_v_xz, origin="lower", extent=ext_xz, aspect="auto", cmap="viridis")
    axes[2].set_title("Water Vapor Density ρ_v (g/m³)")
    axes[2].set_xlabel("x (mm)")
    axes[2].set_ylabel("z (mm)")
    fig.colorbar(im_r, ax=axes[2], shrink=0.88, label="g/m³")

    fig.savefig(out_dir / "multiphysics_slices_10mm.png", dpi=180)
    plt.close(fig)

    # --- 图 3：宏观工程演化曲线与垂直密度剖面 ---
    t_h = np.array([h["t"] for h in history])
    h_avg_h = np.array([h["mean_thickness_mm"] for h in history])
    h_max_h = np.array([h["max_thickness_mm"] for h in history])
    rho_h = np.array([h["mean_frost_density_kg_m3"] for h in history])
    cov_h = np.array([h["coverage_pct"] for h in history])
    mass_h = np.array([h["mass_per_area_kg_m2"] * 1000.0 for h in history])
    qw_h = np.array([h["q_wall_W_m2"] for h in history])
    zs_mm = (np.arange(nz) + 0.5) * dz * 1000.0

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8), constrained_layout=True)

    axes[0, 0].plot(t_h, h_avg_h, lw=2.2, label=f"Mean h_avg (t^{growth_exp:.2f})")
    axes[0, 0].plot(t_h, h_max_h, "--", lw=1.8, label="Max tip h_max")
    axes[0, 0].axhline(args.max_height_mm, color="gray", ls=":", lw=1.1, label=f"Stop limit {args.max_height_mm:.1f} mm")
    axes[0, 0].set_title("Frost Thickness Evolution")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Thickness (mm)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8.5)

    ax_r = axes[0, 1]
    ax_r.plot(t_h, rho_h, lw=2.2, color="tab:orange", label="Effective density ρ_eff")
    ax_r.set_xlabel("Time (s)")
    ax_r.set_ylabel("ρ_eff (kg/m³)", color="tab:orange")
    ax_r.tick_params(axis="y", labelcolor="tab:orange")
    ax_r.grid(True, alpha=0.3)
    ax_r2 = ax_r.twinx()
    ax_r2.plot(t_h, cov_h, "--", lw=1.8, color="tab:green", label="Coverage (%)")
    ax_r2.set_ylabel("Cold-wall coverage (%)", color="tab:green")
    ax_r2.tick_params(axis="y", labelcolor="tab:green")
    ax_r2.set_ylim(0, 105)
    ax_r.set_title("Effective Density & Surface Coverage")

    ax_m = axes[1, 0]
    ax_m.plot(t_h, mass_h, lw=2.2, color="tab:blue")
    ax_m.set_xlabel("Time (s)")
    ax_m.set_ylabel("Mass per area (g/m²)", color="tab:blue")
    ax_m.tick_params(axis="y", labelcolor="tab:blue")
    ax_m.grid(True, alpha=0.3)
    ax_m2 = ax_m.twinx()
    ax_m2.plot(t_h, qw_h, "--", lw=1.8, color="tab:red")
    ax_m2.set_ylabel("Wall heat flux (W/m²)", color="tab:red")
    ax_m2.tick_params(axis="y", labelcolor="tab:red")
    ax_m.set_title("Accumulated Frost Mass & Cold-Wall Heat Flux")

    for snap in profile_snaps:
        axes[1, 1].plot(snap["density_profile_z"], zs_mm, lw=1.8, label=f"t = {snap['t']:.0f} s")
    axes[1, 1].set_title("Vertical Density Profile ρ_f(z, t)")
    axes[1, 1].set_xlabel("Horizontal-average density (kg/m³)")
    axes[1, 1].set_ylabel("Height z (mm)")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=8.5)

    fig.suptitle(f"10×10×2 mm 25M-Cell Hex-Prism Engineering Curves (RTX 4090, {wall_s:.0f}s)", fontsize=12)
    fig.savefig(out_dir / "engineering_curves_10mm.png", dpi=180)
    plt.close(fig)

    print(f"所有结果与图件已保存至: {out_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
