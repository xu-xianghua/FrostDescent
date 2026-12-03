#!/usr/bin/env python3
"""
phase3_01_nucleation_density.py
论文 Phase 3 矩阵 B（核心传热机理亮点）：
表面成核密度 N_0 效应（超疏水稀疏成核 -> 疏水 -> 常规金属 -> 亲水密集成核 -> 1D 均质连续极限）
在 3.0 × 3.0 × 2.0 mm、20 μm 正六棱柱（225 万单元）与 Phase 1 定型零调参物理模型
（hex_prism + VRH 导热 + Bruggeman 扩散 + 自洽补偿边界层 + Hermes 局部闭合）下的定量对比。

输出固定写入：
- paper/figures/phase3_01_nucleation_morphology.png
- paper/figures/phase3_01_nucleation_heat_transfer.png
- paper/results/phase3_01_summary.json
- paper/results/phase3_01_summary.csv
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


def build_nuclei_field(
    nx: int,
    ny: int,
    nz: int,
    d_cc: float,
    dy_row: float,
    dz: float,
    lx_mm: float,
    ly_mm: float,
    grid_n: int,
    seed_radius_mm: float = 0.055,
    seed_phi: float = 0.12,
    random_seed: int = 42,
) -> np.ndarray:
    """在底层局部包围盒内高速播撒 grid_n × grid_n 个随机冰核；grid_n == 0 表示 1D 全板均匀底膜。"""
    phi0 = np.zeros((nz, ny, nx), dtype=np.float64)
    if grid_n == 0:
        # 1D 均质连续极限：冷壁面底层全覆盖薄冰膜（N_0 -> inf）
        phi0[0, :, :] = seed_phi
        return phi0

    rng = np.random.default_rng(random_seed)
    spacing_x = lx_mm / grid_n
    spacing_y = ly_mm / grid_n
    gx = (np.arange(grid_n) + 0.5) * spacing_x
    gy = (np.arange(grid_n) + 0.5) * spacing_y
    jitter_x = 0.25 * spacing_x
    jitter_y = 0.25 * spacing_y

    iz_max = min(nz, int(np.ceil((seed_radius_mm * 1e-3) / dz)) + 1)
    zs_mm = (np.arange(iz_max, dtype=np.float64) + 0.5) * dz * 1000.0
    d_cc_mm = d_cc * 1000.0
    dy_mm = dy_row * 1000.0
    rx_cells = int(np.ceil(seed_radius_mm / d_cc_mm)) + 2
    ry_cells = int(np.ceil(seed_radius_mm / dy_mm)) + 2

    for xc0 in gx:
        for yc0 in gy:
            xc = float(np.clip(xc0 + rng.uniform(-jitter_x, jitter_x), 0.08, lx_mm - 0.08))
            yc = float(np.clip(yc0 + rng.uniform(-jitter_y, jitter_y), 0.08, ly_mm - 0.08))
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


def run_nucleation_case(case_id: str, label: str, grid_n: int, total_time: float = 600.0, dt: float = 0.50):
    lx_mm, ly_mm, lz_mm = 3.0, 3.0, 2.0
    dx_um = 20.0
    dz = dx_um * 1e-6
    d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
    dy_row = 0.5 * np.sqrt(3.0) * d_cc
    nx = int(round((lx_mm * 1e-3) / d_cc))
    ny = int(round((ly_mm * 1e-3) / dy_row))
    nz = int(round((lz_mm * 1e-3) / dz))
    n_cells = nx * ny * nz

    T_wall_C = -15.0
    T_amb_C = 16.0
    rh_amb = 0.80
    h_conv = 20.0

    solver = GPUBoxFrostSolver(
        nx=nx, ny=ny, nz=nz,
        dx=d_cc, dy=dy_row, dz=dz,
        T_wall=T_wall_C + 273.15,
        T_amb=T_amb_C + 273.15,
        rh_amb=rh_amb,
        h_conv=h_conv,
        threshold_mode="hermes",
        grid_type="hex_prism",
        thermal_conductivity_mode="vrh",
        diffusion_model="bruggeman",
        boundary_resistance_mode="compensated",
        pcg_tol=1e-6,
        pcg_check_every=10,
    )
    phi0 = build_nuclei_field(nx, ny, nz, d_cc, dy_row, dz, lx_mm, ly_mm, grid_n)
    solver.set_initial_phi(phi0)
    del phi0

    n_steps = int(round(total_time / dt))
    rec_every = max(1, int(round(10.0 / dt)))
    hist = []
    t_cov95 = None

    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()

    for step in range(1, n_steps + 1):
        solver.step(dt)
        t_cur = step * dt
        if step % rec_every == 0 or step == n_steps:
            m = solver.compute_metrics()
            mask = solver.phi >= 0.02
            any_f = cp.any(mask, axis=0)
            rev_idx = cp.argmax(mask[::-1, :, :], axis=0)
            top_iz = cp.where(any_f, nz - 1 - rev_idx, 0)
            h_map_mm = cp.where(any_f, (top_iz + 1) * dz * 1000.0, 0.0)

            cov_pct = float(cp.mean(any_f.astype(cp.float64)).item()) * 100.0
            if t_cov95 is None and cov_pct >= 95.0:
                t_cov95 = t_cur
            rq_mm = float(cp.std(h_map_mm).item())

            T_top = cp.take_along_axis(solver.T, top_iz[None, :, :], axis=0)[0]
            Ts_C = float(cp.mean(T_top[any_f]).item()) - 273.15 if bool(cp.any(any_f).item()) else T_wall_C
            dT_frost = max(Ts_C - T_wall_C, 0.2)
            R_frost = dT_frost / max(m["q_wall_W_m2"], 1.0)
            k_macro = m["q_wall_W_m2"] * (m["mean_thickness_mm"] * 1e-3) / dT_frost if m["mean_thickness_mm"] > 0.05 else 0.0

            hist.append({
                "t": t_cur,
                "h_avg": m["mean_thickness_mm"],
                "h_max": m["max_thickness_mm"],
                "Rq_mm": rq_mm,
                "cov_pct": cov_pct,
                "rho_eff": m["mean_frost_density_kg_m3"],
                "m_g_m2": m["mass_per_area_kg_m2"] * 1000.0,
                "q_w": m["q_wall_W_m2"],
                "Ts_C": Ts_C,
                "R_frost": R_frost,
                "k_macro": k_macro,
            })

    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0

    # 提取终态 2D 高度图与中心 x-z 截面
    mask = solver.phi >= 0.02
    any_f = cp.any(mask, axis=0)
    rev_idx = cp.argmax(mask[::-1, :, :], axis=0)
    h_map = cp.asnumpy(cp.where(any_f, (nz - 1 - rev_idx + 1) * dz * 1000.0, 0.0))
    peak_iy = int(np.unravel_index(np.argmax(h_map), h_map.shape)[0])
    phi_xz = cp.asnumpy(solver.phi[:, peak_iy, :])

    f = hist[-1]
    n_nuclei = grid_n * grid_n if grid_n > 0 else 0
    n0_density = n_nuclei / (lx_mm * ly_mm) if grid_n > 0 else float("inf")
    print(
        f"  [{case_id:10s} | N0={n0_density:5.2f}/mm² | {n_cells:,} cells | {wall_s:5.1f}s] "
        f"h_avg={f['h_avg']:.3f}mm, h_max={f['h_max']:.3f}mm, Rq={f['Rq_mm']:.3f}mm, "
        f"cov={f['cov_pct']:5.1f}% (t95={t_cov95 if t_cov95 else -1:.0f}s), "
        f"ρ={f['rho_eff']:.1f} kg/m³, m={f['m_g_m2']:.1f} g/m², q_w={f['q_w']:.0f} W/m²",
        flush=True,
    )
    return {
        "case_id": case_id,
        "label": label,
        "grid_n": grid_n,
        "n_nuclei": n_nuclei,
        "N0_per_mm2": n0_density,
        "n_cells": n_cells,
        "wall_s": wall_s,
        "t_cov95_s": t_cov95,
        "hist": hist,
        "final": f,
        "h_map": h_map,
        "phi_xz": phi_xz,
    }


def main():
    fig_dir = PAPER_DIR / "figures"
    res_dir = PAPER_DIR / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    print("=== Phase 3B: 表面成核密度 N_0 效应 (3.0×3.0×2.0 mm, 20 μm Hex-Prism, 225万单元, t=600 s) ===", flush=True)
    specs = [
        ("N0_0.44", "Ultra-sparse (0.44 /mm²)", 2),
        ("N0_1.78", "Sparse (1.78 /mm²)", 4),
        ("N0_4.00", "Moderate (4.00 /mm²)", 6),
        ("N0_16.0", "Dense (16.0 /mm²)", 12),
        ("1D_limit", "1D Homogeneous (N0→∞)", 0),
    ]

    results = {}
    for cid, lbl, gn in specs:
        results[cid] = run_nucleation_case(cid, lbl, gn, total_time=600.0, dt=0.50)

    ref1d = results["1D_limit"]["final"]
    rows = []
    print("\n--- 3D 相对 1D 均质极限偏差汇总 (t = 600 s) ---")
    for cid, lbl, gn in specs:
        r = results[cid]
        f = r["final"]
        dh_pct = (f["h_avg"] - ref1d["h_avg"]) / ref1d["h_avg"] * 100.0
        drho_pct = (f["rho_eff"] - ref1d["rho_eff"]) / ref1d["rho_eff"] * 100.0
        dm_pct = (f["m_g_m2"] - ref1d["m_g_m2"]) / ref1d["m_g_m2"] * 100.0
        dq_pct = (f["q_w"] - ref1d["q_w"]) / ref1d["q_w"] * 100.0
        row = {
            "case_id": cid,
            "N0_per_mm2": "inf" if gn == 0 else round(r["N0_per_mm2"], 2),
            "n_nuclei": r["n_nuclei"],
            "wall_s": round(r["wall_s"], 1),
            "t_cov95_s": r["t_cov95_s"] if r["t_cov95_s"] is not None else -1.0,
            "cov_final_pct": round(f["cov_pct"], 2),
            "h_avg_mm": round(f["h_avg"], 4),
            "h_max_mm": round(f["h_max"], 4),
            "Rq_mm": round(f["Rq_mm"], 4),
            "Rq_over_h": round(f["Rq_mm"] / max(f["h_avg"], 1e-6), 3),
            "rho_eff_kg_m3": round(f["rho_eff"], 2),
            "m_g_m2": round(f["m_g_m2"], 2),
            "q_w_W_m2": round(f["q_w"], 1),
            "R_frost_m2K_W": round(f["R_frost"], 5),
            "k_macro_W_mK": round(f["k_macro"], 4),
            "dh_vs_1d_pct": round(dh_pct, 2),
            "drho_vs_1d_pct": round(drho_pct, 2),
            "dm_vs_1d_pct": round(dm_pct, 2),
            "dq_vs_1d_pct": round(dq_pct, 2),
        }
        rows.append(row)
        print(
            f"  {cid:10s}: dh={dh_pct:+6.1f}%, drho={drho_pct:+6.1f}%, dm={dm_pct:+6.1f}%, "
            f"dq={dq_pct:+5.1f}%, Rq/h={row['Rq_over_h']:.2f}, t95={row['t_cov95_s']:.0f}s"
        )

    with (res_dir / "phase3_01_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(rows, fp, indent=2, ensure_ascii=False)
    with (res_dir / "phase3_01_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # --- 图 1：形貌对比 (上排 4 个离散 N0 俯视高度图，下排 3 个典型 x-z 截面) ---
    fig = plt.figure(figsize=(16.5, 8.0))
    gs = fig.add_gridspec(2, 12, wspace=0.55, hspace=0.32, left=0.05, right=0.97, top=0.90, bottom=0.08)
    vmax = max(float(np.max(results[cid]["h_map"])) for cid, _, _ in specs)

    for idx, cid in enumerate(("N0_0.44", "N0_1.78", "N0_4.00", "N0_16.0")):
        ax = fig.add_subplot(gs[0, idx * 3 : (idx + 1) * 3])
        r = results[cid]
        im = ax.imshow(r["h_map"], origin="lower", extent=[0, 3.0, 0, 3.0], aspect="equal", cmap="viridis", vmin=0.0, vmax=vmax)
        ax.set_title(
            f"{r['label']}\nh_avg={r['final']['h_avg']:.2f}mm, Rq={r['final']['Rq_mm']:.2f}mm, cov={r['final']['cov_pct']:.0f}%",
            fontsize=9.5,
        )
        ax.set_xlabel("x (mm)")
        if idx == 0:
            ax.set_ylabel("y (mm)")
        fig.colorbar(im, ax=ax, shrink=0.78, label="h (mm)")

    for idx, (cid, ttl) in enumerate([
        ("N0_0.44", "x-z Slice: Ultra-sparse (0.44 /mm²)"),
        ("N0_16.0", "x-z Slice: Dense Hydrophilic (16.0 /mm²)"),
        ("1D_limit", "x-z Slice: 1D Homogeneous Limit"),
    ]):
        ax = fig.add_subplot(gs[1, idx * 4 : (idx + 1) * 4])
        im = ax.imshow(results[cid]["phi_xz"], origin="lower", extent=[0, 3.0, 0, 2.0], aspect="equal", cmap="Blues", vmin=0.0, vmax=0.45)
        ax.set_title(ttl, fontsize=9.8)
        ax.set_xlabel("x (mm)")
        if idx == 0:
            ax.set_ylabel("z (mm)")
        fig.colorbar(im, ax=ax, shrink=0.76, label="φ")

    fig.suptitle("Phase 3B: 3D Frost Morphology Across Surface Nucleation Densities (3×3×2 mm, 20 μm Hex-Prism, t=600 s)", fontsize=12)
    fig.savefig(fig_dir / "phase3_01_nucleation_morphology.png", dpi=180)
    plt.close(fig)

    # --- 图 2：传热传质工程曲线与 3D-vs-1D 偏差分析 ---
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.4), constrained_layout=True)
    palette = {
        "N0_0.44": ("tab:red", "-"),
        "N0_1.78": ("tab:orange", "-"),
        "N0_4.00": ("tab:green", "-"),
        "N0_16.0": ("tab:blue", "-"),
        "1D_limit": ("black", "--"),
    }

    # (a) 冷壁覆盖率与粗糙度 Rq(t)
    ax_cov = axes[0, 0]
    ax_rq = ax_cov.twinx()
    for cid, lbl, _ in specs:
        r = results[cid]
        col, ls = palette[cid]
        ts = [h["t"] for h in r["hist"]]
        ax_cov.plot(ts, [h["cov_pct"] for h in r["hist"]], ls=ls, color=col, lw=2.0, label=lbl)
        if cid != "1D_limit":
            ax_rq.plot(ts, [h["Rq_mm"] for h in r["hist"]], ls=":", color=col, lw=1.6)
    ax_cov.set_title("Cold-Wall Coverage (solid) & Surface Roughness R_q (dotted)")
    ax_cov.set_xlabel("Time (s)")
    ax_cov.set_ylabel("Coverage (%)")
    ax_rq.set_ylabel("RMS Roughness R_q (mm)")
    ax_cov.set_ylim(0, 105)
    ax_cov.grid(True, alpha=0.3)
    ax_cov.legend(fontsize=8.0, loc="lower right")

    # (b) 平均霜厚 h_avg(t) 与等效密度 ρ_eff(t)
    for cid, lbl, _ in specs:
        r = results[cid]
        col, ls = palette[cid]
        ts = [h["t"] for h in r["hist"]]
        axes[0, 1].plot(ts, [h["h_avg"] for h in r["hist"]], ls=ls, color=col, lw=2.1, label=lbl)
    axes[0, 1].set_title("Mean Frost Thickness h_avg(t): 3D vs. 1D Homogeneous Limit")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("h_avg (mm)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=8.0)

    # (c) 壁面热流 q_w(t)
    for cid, lbl, _ in specs:
        r = results[cid]
        col, ls = palette[cid]
        ts = [h["t"] for h in r["hist"]]
        axes[1, 0].plot(ts, [h["q_w"] for h in r["hist"]], ls=ls, color=col, lw=2.1, label=lbl)
    axes[1, 0].set_title("Cold-Wall Heat Flux q_w(t) Degradation")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("q_w (W/m²)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=8.0)

    # (d) 3D 相对 1D 均质模型偏差 vs. 成核密度 N_0 (对数坐标)
    n0_vals = [results[cid]["N0_per_mm2"] for cid, _, gn in specs if gn > 0]
    dh_vals = [row["dh_vs_1d_pct"] for row in rows if row["case_id"] != "1D_limit"]
    drho_vals = [row["drho_vs_1d_pct"] for row in rows if row["case_id"] != "1D_limit"]
    dm_vals = [row["dm_vs_1d_pct"] for row in rows if row["case_id"] != "1D_limit"]
    dq_vals = [row["dq_vs_1d_pct"] for row in rows if row["case_id"] != "1D_limit"]

    axes[1, 1].semilogx(n0_vals, dh_vals, "o-", lw=2.2, ms=7, label="Δh_avg vs 1D (%)")
    axes[1, 1].semilogx(n0_vals, drho_vals, "s-", lw=2.2, ms=7, label="Δρ_eff vs 1D (%)")
    axes[1, 1].semilogx(n0_vals, dm_vals, "^-", lw=2.2, ms=7, label="Δm vs 1D (%)")
    axes[1, 1].semilogx(n0_vals, dq_vals, "d--", lw=2.0, ms=6, label="Δq_w vs 1D (%)")
    axes[1, 1].axhline(0.0, color="black", lw=1.0, ls=":")
    axes[1, 1].axhspan(-10.0, 10.0, color="lightgreen", alpha=0.25, label="±10% 1D-Valid Zone")
    axes[1, 1].set_title("3D Deviation from 1D Homogeneous Model vs. Nucleation Density N_0")
    axes[1, 1].set_xlabel("Nucleation Site Density N_0 (nuclei / mm²)")
    axes[1, 1].set_ylabel("Relative Deviation vs. 1D Limit (%)")
    axes[1, 1].grid(True, which="both", alpha=0.3)
    axes[1, 1].legend(fontsize=8.0)

    fig.suptitle("Phase 3B: Heat & Mass Transfer Impact of Surface Nucleation Density N_0 (t = 600 s)", fontsize=12)
    fig.savefig(fig_dir / "phase3_01_nucleation_heat_transfer.png", dpi=180)
    plt.close(fig)
    print(f"\nPhase 3B 全部图件与数据已归档至: {fig_dir} 与 {res_dir}", flush=True)


if __name__ == "__main__":
    main()
