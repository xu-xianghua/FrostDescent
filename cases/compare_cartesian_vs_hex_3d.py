#!/usr/bin/env python3
"""
compare_cartesian_vs_hex_3d.py
GPU 3D 三种正多边形棱柱网格同场对照验证（Hermes 2009 零调参闭合）：
- 正四棱柱 / 笛卡尔网格 (cartesian, 水平 4 邻域)
- 正六棱柱 / 蜂窝网格   (hex_prism, 水平 6 邻域)
- 正三棱柱 / 三角网格   (tri_prism, 水平 3 邻域)

在 50 μm (~2.2万单元) 与 20 μm (~34万单元) 等截面积条件下全面对比宏观霜厚、密度、质量、热流与形貌对称性。
"""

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

from frostdescent import GPUBoxFrostSolver, export_hex_prism_vtk, export_tri_prism_vtk
from cases.cold_wall_3d import ColdWall3DConfig, build_initial_phi


def run_one(dx_um: float, grid_type: str, threshold_mode: str = "hermes", total_time: float = 300.0, dt: float = 0.25):
    cfg = ColdWall3DConfig(
        grid_type=grid_type,
        lx_mm=1.50,
        ly_mm=1.50,
        lz_mm=1.20,
        dx_um=dx_um,
        T_wall_C=-15.0,
        T_amb_C=10.0,
        rh_amb=0.80,
        h_conv=25.0,
        threshold_mode=threshold_mode,
        dt=dt,
        total_time=total_time,
    )
    dz = dx_um * 1e-6
    if grid_type == "hex_prism":
        d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
        dy_row = 0.5 * np.sqrt(3.0) * d_cc
        nx = int(round((cfg.lx_mm * 1e-3) / d_cc))
        ny = int(round((cfg.ly_mm * 1e-3) / dy_row))
        nz = int(round((cfg.lz_mm * 1e-3) / dz))
        dx_s, dy_s = d_cc, dy_row
    elif grid_type == "tri_prism":
        a_tri = dz * (2.0 / (3.0 ** 0.25))
        dy_row = 0.5 * np.sqrt(3.0) * a_tri
        nx = int(round((cfg.lx_mm * 1e-3) / (0.5 * a_tri)))
        ny = int(round((cfg.ly_mm * 1e-3) / dy_row))
        nz = int(round((cfg.lz_mm * 1e-3) / dz))
        dx_s, dy_s = a_tri, dy_row
    else:
        nx = int(round((cfg.lx_mm * 1e-3) / dz))
        ny = int(round((cfg.ly_mm * 1e-3) / dz))
        nz = int(round((cfg.lz_mm * 1e-3) / dz))
        dx_s, dy_s = dz, dz

    solver = GPUBoxFrostSolver(
        nx=nx, ny=ny, nz=nz, dx=dx_s, dy=dy_s, dz=dz,
        T_wall=cfg.T_wall_C + 273.15, T_amb=cfg.T_amb_C + 273.15,
        rh_amb=cfg.rh_amb, h_conv=cfg.h_conv,
        threshold_mode=threshold_mode,
        grid_type=grid_type,
    )
    X, Y, Z = solver.get_cell_centers()
    phi0 = build_initial_phi(cfg, nx, ny, nz, dx_s, centers_xyz_m=(X, Y, Z))
    solver.set_initial_phi(phi0)

    n_steps = int(round(total_time / dt))
    rec_every = max(1, n_steps // 60)
    hist = []
    m0 = solver.compute_metrics()
    hist.append({"t": 0.0, **{k: v for k, v in m0.items() if not isinstance(v, np.ndarray)}})

    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        solver.step(dt)
        if step % rec_every == 0 or step == n_steps:
            m = solver.compute_metrics()
            hist.append({"t": step * dt, **{k: v for k, v in m.items() if not isinstance(v, np.ndarray)}})
    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0

    phi_h, T_h, rho_h = solver.get_fields_host()
    mask = phi_h >= 0.02
    any_f = np.any(mask, axis=0)
    rev_idx = np.argmax(mask[::-1, :, :], axis=0)
    h_map_mm = np.where(any_f, (nz - 1 - rev_idx + 1) * dz * 1000.0, 0.0)

    return {
        "grid_type": grid_type,
        "dx_um": dx_um,
        "shape": (nz, ny, nx),
        "n_cells": nx * ny * nz,
        "dx_s": dx_s,
        "dy_s": dy_s,
        "dz": dz,
        "wall_s": wall_s,
        "hist": hist,
        "final": hist[-1],
        "h_map_mm": h_map_mm,
        "X_mm": X[0] * 1000.0,
        "Y_mm": Y[0] * 1000.0,
        "phi": phi_h,
        "T": T_h,
        "rho_v": rho_h,
    }


def main():
    out_dir = Path(__file__).resolve().parent.parent / "output/compare_cartesian_vs_hex_3d"
    out_dir.mkdir(parents=True, exist_ok=True)

    grids = ("cartesian", "hex_prism", "tri_prism")
    results = {}
    for dx_um in (50.0, 20.0):
        print(f"\n=== GPU 3D 三网格对照: dx = {dx_um:.0f} μm (Hermes 2009 零调参闭合, t = 300 s) ===")
        for gtype in grids:
            r = run_one(dx_um, gtype)
            results[(dx_um, gtype)] = r
            f = r["final"]
            nz, ny, nx = r["shape"]
            print(
                f"  [{gtype:9s} | {nx}x{ny}x{nz}={r['n_cells']:7,d} | {r['wall_s']:5.2f}s] "
                f"h_avg={f['mean_thickness_mm']:.3f}mm, h_max={f['max_thickness_mm']:.3f}mm, "
                f"ρ_eff={f['mean_frost_density_kg_m3']:.1f} kg/m³, "
                f"m={f['mass_per_area_kg_m2']*1000:.2f} g/m², q_w={f['q_wall_W_m2']:.1f} W/m²"
            )

        rh = results[(dx_um, "hex_prism")]["final"]
        for gtype in ("cartesian", "tri_prism"):
            rg = results[(dx_um, gtype)]["final"]
            print(f"  -> 相对偏差 ({gtype} vs hex_prism):")
            for k, label in (
                ("mean_thickness_mm", "h_avg"),
                ("mean_frost_density_kg_m3", "ρ_eff"),
                ("mass_per_area_kg_m2", "m"),
                ("q_wall_W_m2", "q_w"),
            ):
                diff_pct = (rg[k] - rh[k]) / rh[k] * 100.0
                print(f"     {label:6s}: {diff_pct:+.2f}%")

    # 导出 50 μm 六棱柱与三棱柱真实 VTK 供 ParaView 验证
    r50_hex = results[(50.0, "hex_prism")]
    export_hex_prism_vtk(
        out_dir / "frost_50um_hex_prism.vtk",
        r50_hex["phi"], r50_hex["T"], r50_hex["rho_v"],
        r50_hex["dx_s"], r50_hex["dz"], phi_cutoff=0.01,
    )
    r50_tri = results[(50.0, "tri_prism")]
    export_tri_prism_vtk(
        out_dir / "frost_50um_tri_prism.vtk",
        r50_tri["phi"], r50_tri["T"], r50_tri["rho_v"],
        r50_tri["dx_s"], r50_tri["dz"], phi_cutoff=0.01,
    )

    # 绘图：上排 3 种网格 20 μm 俯视高度图，下排 50/20 μm 宏观曲线
    fig = plt.figure(figsize=(14.5, 8.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 6)
    ax_c = fig.add_subplot(gs[0, 0:2])
    ax_h = fig.add_subplot(gs[0, 2:4])
    ax_t = fig.add_subplot(gs[0, 4:6])
    ax_thick = fig.add_subplot(gs[1, 0:3])
    ax_rho = fig.add_subplot(gs[1, 3:6])

    r20_c = results[(20.0, "cartesian")]
    r20_h = results[(20.0, "hex_prism")]
    r20_t = results[(20.0, "tri_prism")]
    vmax = max(float(np.max(r20_c["h_map_mm"])), float(np.max(r20_h["h_map_mm"])), float(np.max(r20_t["h_map_mm"])))

    im0 = ax_c.imshow(
        r20_c["h_map_mm"], origin="lower", extent=[0, 1.50, 0, 1.50],
        aspect="equal", cmap="viridis", vmin=0.0, vmax=vmax,
    )
    ax_c.set_title(
        f"20 μm Cartesian (4-nbr, {r20_c['wall_s']:.1f}s)\n"
        f"h_avg={r20_c['final']['mean_thickness_mm']:.3f}mm, ρ={r20_c['final']['mean_frost_density_kg_m3']:.1f}"
    )
    ax_c.set_xlabel("x (mm)")
    ax_c.set_ylabel("y (mm)")
    fig.colorbar(im0, ax=ax_c, shrink=0.78, label="h (mm)")

    sc1 = ax_h.scatter(
        r20_h["X_mm"].ravel(), r20_h["Y_mm"].ravel(), c=r20_h["h_map_mm"].ravel(),
        s=11, marker="h", cmap="viridis", vmin=0.0, vmax=vmax, edgecolors="none",
    )
    ax_h.set_xlim(0, 1.50)
    ax_h.set_ylim(0, 1.50)
    ax_h.set_aspect("equal")
    ax_h.set_title(
        f"20 μm Hex-Prism (6-nbr, {r20_h['wall_s']:.1f}s)\n"
        f"h_avg={r20_h['final']['mean_thickness_mm']:.3f}mm, ρ={r20_h['final']['mean_frost_density_kg_m3']:.1f}"
    )
    ax_h.set_xlabel("x (mm)")
    ax_h.set_ylabel("y (mm)")
    fig.colorbar(sc1, ax=ax_h, shrink=0.78, label="h (mm)")

    sc2 = ax_t.scatter(
        r20_t["X_mm"].ravel(), r20_t["Y_mm"].ravel(), c=r20_t["h_map_mm"].ravel(),
        s=10, marker="s", cmap="viridis", vmin=0.0, vmax=vmax, edgecolors="none",
    )
    ax_t.set_xlim(0, 1.50)
    ax_t.set_ylim(0, 1.50)
    ax_t.set_aspect("equal")
    ax_t.set_title(
        f"20 μm Tri-Prism (3-nbr, {r20_t['wall_s']:.1f}s)\n"
        f"h_avg={r20_t['final']['mean_thickness_mm']:.3f}mm, ρ={r20_t['final']['mean_frost_density_kg_m3']:.1f}"
    )
    ax_t.set_xlabel("x (mm)")
    ax_t.set_ylabel("y (mm)")
    fig.colorbar(sc2, ax=ax_t, shrink=0.78, label="h (mm)")

    colors = {"cartesian": "tab:blue", "hex_prism": "tab:orange", "tri_prism": "tab:green"}
    for dx_um, ls in ((50.0, "--"), (20.0, "-")):
        for gtype in grids:
            r = results[(dx_um, gtype)]
            ts = [h["t"] for h in r["hist"]]
            ax_thick.plot(
                ts, [h["mean_thickness_mm"] for h in r["hist"]],
                ls=ls, color=colors[gtype], lw=2.0, label=f"{dx_um:.0f}μm {gtype}",
            )
            ax_rho.plot(
                ts, [h["mean_frost_density_kg_m3"] for h in r["hist"]],
                ls=ls, color=colors[gtype], lw=2.0, label=f"{dx_um:.0f}μm {gtype}",
            )

    ax_thick.set_title("Mean Frost Thickness h_avg(t)")
    ax_thick.set_xlabel("Time (s)")
    ax_thick.set_ylabel("h_avg (mm)")
    ax_thick.grid(True, alpha=0.3)
    ax_thick.legend(fontsize=8.5, ncol=2)

    ax_rho.set_title("Effective Frost Density ρ_eff(t)")
    ax_rho.set_xlabel("Time (s)")
    ax_rho.set_ylabel("ρ_eff (kg/m³)")
    ax_rho.grid(True, alpha=0.3)
    ax_rho.legend(fontsize=8.5, ncol=2)

    fig.suptitle("frostdescent 3D: Cartesian (4-nbr) vs. Hex-Prism (6-nbr) vs. Tri-Prism (3-nbr) [Hermes 2009]", fontsize=12)
    out_png = out_dir / "gpu_cartesian_vs_hex_3d.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"\n三网格对照图已保存至: {out_png.resolve()}")


if __name__ == "__main__":
    main()
