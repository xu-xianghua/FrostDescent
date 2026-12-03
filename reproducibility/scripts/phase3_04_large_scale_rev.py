#!/usr/bin/env python3
"""
phase3_04_large_scale_rev.py
论文 Phase 3C（压轴千万级大尺度干结霜与代表性体积单元 REV 分析）：
10.0 × 10.0 × 2.0 mm、20 μm 正六棱柱网格（465 × 537 × 100 = 24,970,500 单元），
400 颗随机分布冰核 (N_0 = 4.0 /mm²)，采用 Phase 1 定型零调参干结霜模型
（hex_prism + VRH 导热 + Bruggeman 扩散 + z>h_max 自洽补偿边界层 + Hermes 局部闭合），
严格控制干结霜条件 (T_w=-15°C, T_amb=+5°C, RH=75%, h_conv=25, t=900 s, dt=0.50 s, pcg_tol=1e-6)。

输出固定写入：
- paper/figures/phase3_04_10mm_morphology.png
- paper/figures/phase3_04_10mm_multiphysics.png
- paper/figures/phase3_04_10mm_rev_and_curves.png
- paper/results/phase3_04_summary.json
- paper/results/phase3_04_rev_stats.csv
- paper/results/phase3_04_history.csv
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
from paper.scripts.phase3_01_nucleation_density import build_nuclei_field


def compute_rev_statistics(h_map: np.ndarray, mass_map: np.ndarray, qw_map: np.ndarray, d_cc_mm: float, dy_mm: float):
    """在 10×10 mm 全场上按不同子窗口尺度 L_win 统计均方差收敛性与代表性体积单元 (REV) 最小尺度。"""
    win_sizes_mm = [0.25, 0.50, 1.00, 1.50, 2.00, 2.50, 3.33, 5.00]
    ny, nx = h_map.shape
    h_glob = float(np.mean(h_map))
    m_glob = float(np.mean(mass_map))
    rho_glob = m_glob / max(h_glob * 1e-3, 1e-9)
    q_glob = float(np.mean(qw_map))

    rev_rows = []
    for L in win_sizes_mm:
        wx = max(2, int(round(L / d_cc_mm)))
        wy = max(2, int(round(L / dy_mm)))
        if wx > nx or wy > ny:
            continue
        # 互不重叠分块 + 半步长滑动增加统计样本（若不足 4 块则半步重叠）
        sx = max(1, wx // 2) if (nx // wx) < 4 else wx
        sy = max(1, wy // 2) if (ny // wy) < 4 else wy
        hs, rhos, ms, qs = [], [], [], []
        for j0 in range(0, ny - wy + 1, sy):
            for i0 in range(0, nx - wx + 1, sx):
                h_sub = float(np.mean(h_map[j0 : j0 + wy, i0 : i0 + wx]))
                m_sub = float(np.mean(mass_map[j0 : j0 + wy, i0 : i0 + wx]))
                q_sub = float(np.mean(qw_map[j0 : j0 + wy, i0 : i0 + wx]))
                rho_sub = m_sub / max(h_sub * 1e-3, 1e-9)
                hs.append(h_sub)
                ms.append(m_sub)
                qs.append(q_sub)
                rhos.append(rho_sub)
        hs, ms, qs, rhos = map(np.array, (hs, ms, qs, rhos))
        rev_rows.append({
            "window_mm": L,
            "n_samples": int(hs.size),
            "cv_h_pct": round(float(np.std(hs) / max(h_glob, 1e-9) * 100.0), 2),
            "cv_rho_pct": round(float(np.std(rhos) / max(rho_glob, 1e-9) * 100.0), 2),
            "cv_m_pct": round(float(np.std(ms) / max(m_glob, 1e-9) * 100.0), 2),
            "cv_q_pct": round(float(np.std(qs) / max(q_glob, 1e-9) * 100.0), 2),
            "max_err_h_pct": round(float(np.max(np.abs(hs - h_glob)) / max(h_glob, 1e-9) * 100.0), 2),
            "max_err_q_pct": round(float(np.max(np.abs(qs - q_glob)) / max(q_glob, 1e-9) * 100.0), 2),
        })
    return rev_rows


def main():
    fig_dir = PAPER_DIR / "figures"
    res_dir = PAPER_DIR / "results"
    out_heavy = REPO_ROOT / "output/phase3_04_large_scale_rev"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    out_heavy.mkdir(parents=True, exist_ok=True)

    lx_mm, ly_mm, lz_mm = 10.0, 10.0, 2.0
    dx_um = 20.0
    dz = dx_um * 1e-6
    d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
    dy_row = 0.5 * np.sqrt(3.0) * d_cc
    nx = int(round((lx_mm * 1e-3) / d_cc))
    ny = int(round((ly_mm * 1e-3) / dy_row))
    nz = int(round((lz_mm * 1e-3) / dz))
    n_cells = nx * ny * nz

    T_wall_C, T_amb_C, rh_amb, h_conv = -15.0, 5.0, 0.75, 25.0
    total_time, dt = 900.0, 0.50
    grid_n = 20  # 20x20 = 400 nuclei -> N_0 = 4.0 /mm²

    print(
        f"=== Phase 3C: 2500万单元干结霜与 REV 尺度分析 ===\n"
        f"  域={lx_mm}×{ly_mm}×{lz_mm} mm | 网格={nx}×{ny}×{nz}={n_cells:,} (20 μm hex_prism)\n"
        f"  工况: T_w={T_wall_C}°C, T_amb={T_amb_C}°C, RH={rh_amb*100:.0f}%, h_conv={h_conv}, 400核 (N0=4.0/mm²)\n"
        f"  推进: t={total_time}s, dt={dt}s, pcg_tol=1e-6, check_every=10",
        flush=True,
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
    t_seed = time.perf_counter()
    phi0 = build_nuclei_field(nx, ny, nz, d_cc, dy_row, dz, lx_mm, ly_mm, grid_n)
    solver.set_initial_phi(phi0)
    del phi0
    print(f"  400 冰核初始化完成 ({time.perf_counter() - t_seed:.2f} s)", flush=True)

    n_steps = int(round(total_time / dt))
    rec_every = int(round(15.0 / dt))
    print_every = int(round(60.0 / dt))
    mempool = cp.get_default_memory_pool()

    history = []
    profile_snaps = []
    profile_times = {60.0, 180.0, 300.0, 600.0, 900.0}
    max_tip_T_ever = -999.0
    peak_vram_gb = 0.0

    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()

    for step in range(1, n_steps + 1):
        solver.step(dt)
        t_cur = step * dt
        if step == 4 or step % rec_every == 0 or step == n_steps:
            m = solver.compute_metrics()
            mask = solver.phi >= 0.02
            any_f = cp.any(mask, axis=0)
            rev_idx = cp.argmax(mask[::-1, :, :], axis=0)
            top_iz = cp.where(any_f, nz - 1 - rev_idx, 0)
            h_map_gpu = cp.where(any_f, (top_iz + 1) * dz * 1000.0, 0.0)
            cov_pct = float(cp.mean(any_f.astype(cp.float64)).item()) * 100.0
            rq_mm = float(cp.std(h_map_gpu).item())

            T_top = cp.take_along_axis(solver.T, top_iz[None, :, :], axis=0)[0]
            if bool(cp.any(any_f).item()):
                Ts_C = float(cp.mean(T_top[any_f]).item()) - 273.15
                T_tip_max = float(cp.max(T_top[any_f]).item()) - 273.15
            else:
                Ts_C, T_tip_max = T_wall_C, T_wall_C
            max_tip_T_ever = max(max_tip_T_ever, T_tip_max)

            dT_frost = max(Ts_C - T_wall_C, 0.2)
            k_macro = m["q_wall_W_m2"] * (m["mean_thickness_mm"] * 1e-3) / dT_frost if m["mean_thickness_mm"] > 0.05 else 0.0

            vram_gb = mempool.total_bytes() / (1024 ** 3)
            peak_vram_gb = max(peak_vram_gb, vram_gb)

            if step % rec_every == 0 or step == n_steps:
                history.append({
                    "step": step,
                    "t": t_cur,
                    "h_avg_mm": round(m["mean_thickness_mm"], 4),
                    "h_max_mm": round(m["max_thickness_mm"], 4),
                    "Rq_mm": round(rq_mm, 4),
                    "cov_pct": round(cov_pct, 2),
                    "rho_eff_kg_m3": round(m["mean_frost_density_kg_m3"], 2),
                    "m_g_m2": round(m["mass_per_area_kg_m2"] * 1000.0, 2),
                    "q_w_W_m2": round(m["q_wall_W_m2"], 1),
                    "Ts_C": round(Ts_C, 2),
                    "T_tip_max_C": round(T_tip_max, 2),
                    "k_macro_W_mK": round(k_macro, 4),
                })

            if round(t_cur, 2) in profile_times:
                profile_snaps.append({"t": t_cur, "density_profile_z": m["density_profile_z"]})

            if step == 4 or step % print_every == 0 or step == n_steps:
                cp.cuda.Stream.null.synchronize()
                elapsed = time.perf_counter() - t0
                print(
                    f"  [t={t_cur:5.1f}s | wall={elapsed:6.1f}s | {elapsed/step*1000:6.1f} ms/step | VRAM={vram_gb:.2f}GB] "
                    f"h_avg={m['mean_thickness_mm']:.3f}mm (max={m['max_thickness_mm']:.2f}), Rq={rq_mm:.3f}, "
                    f"cov={cov_pct:5.1f}%, ρ={m['mean_frost_density_kg_m3']:.1f}, m={m['mass_per_area_kg_m2']*1000:.1f} g/m², "
                    f"q_w={m['q_wall_W_m2']:.0f}, T_tip={T_tip_max:+.1f}°C",
                    flush=True,
                )

    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0

    # 提取 2D 场做 REV 分析与高精度可视化
    mask = solver.phi >= 0.02
    any_f = cp.any(mask, axis=0)
    rev_idx = cp.argmax(mask[::-1, :, :], axis=0)
    top_iz = cp.where(any_f, nz - 1 - rev_idx, 0)
    h_map = cp.asnumpy(cp.where(any_f, (top_iz + 1) * dz * 1000.0, 0.0))
    mass_map = cp.asnumpy(cp.sum(solver.phi, axis=0) * dz * solver.rho_frost)
    k_bot = solver._last_k_bot if solver._last_k_bot is not None else solver._compute_k_eff_gpu(solver.phi[0, :, :])
    qw_map = cp.asnumpy(k_bot * (solver.T[0, :, :] - solver.T_wall) / (0.5 * dz))

    peak_iy = int(np.unravel_index(np.argmax(h_map), h_map.shape)[0])
    phi_xz = cp.asnumpy(solver.phi[:, peak_iy, :])
    T_xz = cp.asnumpy(solver.T[:, peak_iy, :]) - 273.15
    rho_v_xz = cp.asnumpy(solver.rho_v[:, peak_iy, :]) * 1000.0

    # 仅保留 2D/1D 切片到 output/
    np.savez_compressed(
        out_heavy / "slices_2d.npz",
        h_map=h_map.astype(np.float32),
        mass_map=mass_map.astype(np.float32),
        qw_map=qw_map.astype(np.float32),
        phi_xz=phi_xz.astype(np.float32),
        T_xz=T_xz.astype(np.float32),
        rho_v_xz=rho_v_xz.astype(np.float32),
    )

    # REV 统计分析
    rev_rows = compute_rev_statistics(h_map, mass_map, qw_map, d_cc * 1000.0, dy_row * 1000.0)
    print("\n--- REV 子窗口统计方差收敛性 (CV vs. Window Size L_win) ---")
    for rr in rev_rows:
        print(
            f"  L={rr['window_mm']:4.2f}mm (N={rr['n_samples']:3d}): "
            f"CV(h)={rr['cv_h_pct']:5.2f}%, CV(ρ)={rr['cv_rho_pct']:5.2f}%, "
            f"CV(m)={rr['cv_m_pct']:5.2f}%, CV(q_w)={rr['cv_q_pct']:5.2f}% | max|Δq|={rr['max_err_q_pct']:5.2f}%"
        )

    with (res_dir / "phase3_04_history.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    with (res_dir / "phase3_04_rev_stats.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rev_rows[0].keys()))
        writer.writeheader()
        writer.writerows(rev_rows)

    f = history[-1]
    summary = {
        "domain_mm": [lx_mm, ly_mm, lz_mm],
        "grid_shape": [nx, ny, nz],
        "n_cells": n_cells,
        "dx_um_equiv": dx_um,
        "n_nuclei": grid_n * grid_n,
        "N0_per_mm2": 4.0,
        "T_wall_C": T_wall_C,
        "T_amb_C": T_amb_C,
        "rh_amb": rh_amb,
        "h_conv": h_conv,
        "total_time_s": total_time,
        "dt_s": dt,
        "wall_s": round(wall_s, 1),
        "ms_per_step": round(wall_s / n_steps * 1000.0, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "avg_diff_iters": round(solver.total_diff_iters / n_steps, 1),
        "avg_heat_iters": round(solver.total_heat_iters / n_steps, 1),
        "max_tip_T_ever_C": round(max_tip_T_ever, 2),
        "final": f,
        "rev_stats": rev_rows,
    }
    with (res_dir / "phase3_04_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)

    # --- 图 1：10×10 mm 形貌 + 中心 2.5×2.5 mm 蜂窝放大 + 高度概率分布 ---
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.8), constrained_layout=True)
    vmax = max(1.2, float(np.max(h_map)))
    im0 = axes[0].imshow(h_map, origin="lower", extent=[0, lx_mm, 0, ly_mm], aspect="equal", cmap="viridis", vmin=0.0, vmax=vmax)
    axes[0].add_patch(plt.Rectangle((3.75, 3.75), 2.5, 2.5, fill=False, edgecolor="white", lw=1.4, ls="--"))
    axes[0].axhline((peak_iy + 0.5) * dy_row * 1000.0, color="red", lw=0.8, ls=":")
    axes[0].set_title(f"Full 10×10 mm Plate (25M Hex-Prism, t=900s)\nh_avg={f['h_avg_mm']:.3f}mm, h_max={f['h_max_mm']:.2f}mm, Rq={f['Rq_mm']:.3f}mm")
    axes[0].set_xlabel("x (mm)")
    axes[0].set_ylabel("y (mm)")
    fig.colorbar(im0, ax=axes[0], shrink=0.82, label="h (mm)")

    x0, x1, y0, y1 = 3.75, 6.25, 3.75, 6.25
    i0, i1 = max(0, int(x0 / (d_cc * 1000.0)) - 1), min(nx, int(x1 / (d_cc * 1000.0)) + 2)
    j0, j1 = max(0, int(y0 / (dy_row * 1000.0)) - 1), min(ny, int(y1 / (dy_row * 1000.0)) + 2)
    js_z, is_z = np.arange(j0, j1, dtype=np.float64), np.arange(i0, i1, dtype=np.float64)
    Xz = (is_z[None, :] + 0.5) * (d_cc * 1000.0) + ((np.arange(j0, j1) % 2) * (0.5 * d_cc * 1000.0))[:, None]
    Yz = np.broadcast_to(((js_z + 0.5) * (dy_row * 1000.0))[:, None], (j1 - j0, i1 - i0))
    sc1 = axes[1].scatter(Xz.ravel(), Yz.ravel(), c=h_map[j0:j1, i0:i1].ravel(), s=5.5, marker="h", cmap="viridis", vmin=0.0, vmax=vmax, edgecolors="none")
    axes[1].set_xlim(x0, x1)
    axes[1].set_ylim(y0, y1)
    axes[1].set_aspect("equal")
    axes[1].set_title("Zoomed 2.5×2.5 mm Center\n(Hexagonal Colonies & Diffusion Valleys)")
    axes[1].set_xlabel("x (mm)")
    axes[1].set_ylabel("y (mm)")
    fig.colorbar(sc1, ax=axes[1], shrink=0.82, label="h (mm)")

    axes[2].hist(h_map.ravel(), bins=45, color="steelblue", edgecolor="white", alpha=0.88, density=True)
    axes[2].axvline(f["h_avg_mm"], color="tab:orange", lw=2.0, ls="--", label=f"Mean = {f['h_avg_mm']:.3f} mm")
    axes[2].axvline(f["h_max_mm"], color="tab:red", lw=1.6, ls=":", label=f"Max = {f['h_max_mm']:.2f} mm")
    axes[2].set_title(f"Frost Height Distribution\n(Rq = {f['Rq_mm']:.3f} mm, CV = {f['Rq_mm']/f['h_avg_mm']:.2f})")
    axes[2].set_xlabel("Local Frost Height h (mm)")
    axes[2].set_ylabel("Probability Density")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    fig.suptitle("Phase 3C: Large-Scale Pure Dry-Growth Frost Morphology (10×10×2 mm, 25M Hex-Prism, T_amb=+5°C)", fontsize=12)
    fig.savefig(fig_dir / "phase3_04_10mm_morphology.png", dpi=180)
    plt.close(fig)

    # --- 图 2：10×2 mm 全宽干结霜多物理场截面 ---
    fig, axes = plt.subplots(3, 1, figsize=(13.2, 7.6), sharex=True, constrained_layout=True)
    ext_xz = [0.0, lx_mm, 0.0, lz_mm]
    im_p = axes[0].imshow(phi_xz * 917.0, origin="lower", extent=ext_xz, aspect="auto", cmap="Blues", vmin=0.0, vmax=260.0)
    axes[0].set_title(f"Local Frost Density ρ_f (x-z Slice at y={(peak_iy+0.5)*dy_row*1000:.2f} mm, t=900 s, T_tip_max={max_tip_T_ever:.1f}°C)")
    axes[0].set_ylabel("z (mm)")
    fig.colorbar(im_p, ax=axes[0], shrink=0.88, label="kg/m³")

    im_t = axes[1].imshow(T_xz, origin="lower", extent=ext_xz, aspect="auto", cmap="coolwarm")
    axes[1].set_title("Temperature Field T (°C) [Fully Sub-Freezing Dry Growth]")
    axes[1].set_ylabel("z (mm)")
    fig.colorbar(im_t, ax=axes[1], shrink=0.88, label="°C")

    im_r = axes[2].imshow(rho_v_xz, origin="lower", extent=ext_xz, aspect="auto", cmap="viridis")
    axes[2].set_title("Water Vapor Density ρ_v (g/m³)")
    axes[2].set_xlabel("x (mm)")
    axes[2].set_ylabel("z (mm)")
    fig.colorbar(im_r, ax=axes[2], shrink=0.88, label="g/m³")

    fig.savefig(fig_dir / "phase3_04_10mm_multiphysics.png", dpi=180)
    plt.close(fig)

    # --- 图 3：宏观演化曲线 + REV 尺度收敛四联图 ---
    ts = np.array([h["t"] for h in history])
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), constrained_layout=True)

    axes[0, 0].plot(ts, [h["h_avg_mm"] for h in history], lw=2.2, label="Mean h_avg(t)")
    axes[0, 0].plot(ts, [h["h_max_mm"] for h in history], "--", lw=1.8, label="Max tip h_max(t)")
    axes[0, 0].plot(ts, [h["Rq_mm"] for h in history], ":", lw=1.8, label="RMS roughness R_q(t)")
    axes[0, 0].set_title("Frost Thickness & Roughness Evolution")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Length (mm)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8.5)

    ax_r = axes[0, 1]
    ax_r.plot(ts, [h["rho_eff_kg_m3"] for h in history], lw=2.2, color="tab:orange", label="Effective density ρ_eff")
    ax_r.set_xlabel("Time (s)")
    ax_r.set_ylabel("ρ_eff (kg/m³)", color="tab:orange")
    ax_r.tick_params(axis="y", labelcolor="tab:orange")
    ax_r.grid(True, alpha=0.3)
    ax_r2 = ax_r.twinx()
    ax_r2.plot(ts, [h["cov_pct"] for h in history], "--", lw=1.8, color="tab:green")
    ax_r2.set_ylabel("Surface coverage (%)", color="tab:green")
    ax_r2.tick_params(axis="y", labelcolor="tab:green")
    ax_r2.set_ylim(0, 105)
    ax_r.set_title("Effective Density & Cold-Wall Coverage")

    ax_q = axes[1, 0]
    ax_q.plot(ts, [h["q_w_W_m2"] for h in history], lw=2.2, color="tab:red")
    ax_q.set_xlabel("Time (s)")
    ax_q.set_ylabel("Wall heat flux q_w (W/m²)", color="tab:red")
    ax_q.tick_params(axis="y", labelcolor="tab:red")
    ax_q.grid(True, alpha=0.3)
    ax_q2 = ax_q.twinx()
    ax_q2.plot(ts, [h["m_g_m2"] for h in history], "--", lw=1.8, color="tab:blue")
    ax_q2.set_ylabel("Accumulated mass (g/m²)", color="tab:blue")
    ax_q2.tick_params(axis="y", labelcolor="tab:blue")
    ax_q.set_title("Heat-Transfer Degradation q_w(t) & Frost Mass")

    # (d) REV 统计收敛曲线
    L_wins = [r["window_mm"] for r in rev_rows]
    axes[1, 1].loglog(L_wins, [r["cv_h_pct"] for r in rev_rows], "o-", lw=2.1, label="CV(h_avg)")
    axes[1, 1].loglog(L_wins, [r["cv_rho_pct"] for r in rev_rows], "s-", lw=2.1, label="CV(ρ_eff)")
    axes[1, 1].loglog(L_wins, [r["cv_m_pct"] for r in rev_rows], "^-", lw=2.1, label="CV(mass)")
    axes[1, 1].loglog(L_wins, [r["cv_q_pct"] for r in rev_rows], "d--", lw=2.0, label="CV(q_w)")
    axes[1, 1].axhline(2.0, color="gray", ls=":", lw=1.2, label="2% Engineering REV Threshold")
    axes[1, 1].set_title("Representative Volume Element (REV) Size Convergence")
    axes[1, 1].set_xlabel("Sub-domain Window Size L_win (mm)")
    axes[1, 1].set_ylabel("Spatial Coefficient of Variation CV (%)")
    axes[1, 1].grid(True, which="both", alpha=0.3)
    axes[1, 1].legend(fontsize=8.0)

    fig.suptitle(f"Phase 3C: 25M-Cell 10×10×2 mm Dry-Growth Curves & REV Convergence (RTX 4090, {wall_s:.0f}s)", fontsize=12)
    fig.savefig(fig_dir / "phase3_04_10mm_rev_and_curves.png", dpi=180)
    plt.close(fig)

    print(f"\nPhase 3C 全部图件与数据已归档至: {fig_dir} 与 {res_dir}", flush=True)


if __name__ == "__main__":
    main()
