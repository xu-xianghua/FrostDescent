#!/usr/bin/env python3
"""
mesh_independence_2d.py
基于 frostdescent (ny=1) 的 2D 竖直截面冷壁面网格无关性验证（50 / 30 / 20 / 10 μm）
"""

import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cases.cold_wall_2d import ColdWall2DConfig, run_2d_case


SEED_CENTERS_MM = [0.28, 0.78, 1.22]
SEED_RADIUS_MM = 0.055
SEED_PHI = 0.12
MESH_SIZES_UM = [50, 30, 20, 10]


def make_fixed_2d_seeds(nx: int, nz: int, dx_um: float) -> np.ndarray:
    dx_mm = dx_um * 1e-3
    xs = (np.arange(nx) + 0.5) * dx_mm
    zs = (np.arange(nz) + 0.5) * dx_mm
    Z, X = np.meshgrid(zs, xs, indexing="ij")
    phi0 = np.zeros((nz, 1, nx), dtype=np.float64)
    for xc in SEED_CENTERS_MM:
        mask = np.hypot(X - xc, Z) <= SEED_RADIUS_MM
        phi0[:, 0, :][mask] = SEED_PHI
    return phi0


def main():
    base_out = Path("./output/mesh_independence_2d")
    base_out.mkdir(parents=True, exist_ok=True)
    results = []

    print("=== frostdescent 2D 网格无关性验证 (50 / 30 / 20 / 10 μm, 1.50×1.20 mm, 300 s) ===")
    for dx_um in MESH_SIZES_UM:
        dx = dx_um * 1e-6
        nx = int(round(1.5e-3 / dx))
        nz = int(round(1.2e-3 / dx))
        cfg = ColdWall2DConfig(
            output_dir=str(base_out / f"mesh_{dx_um:02d}um"),
            lx_mm=1.50, lz_mm=1.20, dx_um=float(dx_um),
            T_wall_C=-15.0, T_amb_C=10.0, rh_amb=0.80, h_conv=25.0,
            threshold_mode="constant",
            interface_xy_threshold=0.04, interface_z_threshold=0.06,
            dt=0.25, total_time=300.0,
            snapshot_times=[60.0, 150.0, 300.0],
        )
        phi0 = make_fixed_2d_seeds(nx, nz, dx_um)
        res = run_2d_case(cfg, custom_phi0=phi0)
        res["dx_um"] = dx_um
        res["n_cells"] = nx * nz
        results.append(res)

    ref = results[-1]["snapshots"][-1]
    rows = []
    print("\n=== 2D 网格无关性汇总 (t=300s, 基准=10μm) ===")
    for res in results:
        fin = res["snapshots"][-1]
        dh = (fin["mean_thickness_mm"] - ref["mean_thickness_mm"]) / ref["mean_thickness_mm"] * 100.0
        dr = (fin["mean_frost_density_kg_m3"] - ref["mean_frost_density_kg_m3"]) / ref["mean_frost_density_kg_m3"] * 100.0
        dm = (fin["mass_per_area_kg_m2"] - ref["mass_per_area_kg_m2"]) / ref["mass_per_area_kg_m2"] * 100.0
        rows.append({
            "dx_um": res["dx_um"], "n_cells": res["n_cells"],
            "h_avg_mm": round(fin["mean_thickness_mm"], 4), "h_avg_err_pct": round(dh, 2),
            "h_max_mm": round(fin["max_thickness_mm"], 4),
            "rho_eff_kg_m3": round(fin["mean_frost_density_kg_m3"], 2), "rho_eff_err_pct": round(dr, 2),
            "mass_g_m2": round(fin["mass_per_area_kg_m2"] * 1000.0, 3), "mass_err_pct": round(dm, 2),
            "wall_s": round(res["wall_s"], 2),
        })
        print(
            f"  dx={res['dx_um']:2d}μm ({res['n_cells']:5d} cells) | "
            f"h_avg={fin['mean_thickness_mm']:.3f}mm ({dh:+5.2f}%) | h_max={fin['max_thickness_mm']:.3f}mm | "
            f"ρ_eff={fin['mean_frost_density_kg_m3']:5.1f} ({dr:+5.2f}%) | "
            f"m={fin['mass_per_area_kg_m2']*1000:5.2f} g/m² ({dm:+5.2f}%) | {res['wall_s']:5.2f}s"
        )

    with (base_out / "mesh_independence_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 绘制对比曲线
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.4), constrained_layout=True)
    for res in results:
        lbl = f"{res['dx_um']} μm ({res['n_cells']} cells)"
        t = [h["t"] for h in res["history"]]
        axes[0, 0].plot(t, [h["mean_thickness_mm"] for h in res["history"]], lw=2.0, label=lbl)
        axes[0, 1].plot(t, [h["mean_frost_density_kg_m3"] for h in res["history"]], lw=2.0, label=lbl)
        axes[1, 0].plot(t, [h["mass_per_area_kg_m2"] * 1000.0 for h in res["history"]], lw=2.0, label=lbl)
        axes[1, 1].plot(res["snapshots"][-1]["density_profile_z"], res["zs_mm"], lw=2.0, label=lbl)
    for ax, title, xl, yl in [
        (axes[0, 0], "Mean Frost Thickness", "Time (s)", "mm"),
        (axes[0, 1], "Effective Frost Density", "Time (s)", "kg/m³"),
        (axes[1, 0], "Accumulated Mass", "Time (s)", "g/m²"),
        (axes[1, 1], "Final Density Profile ρ_f(z)", "kg/m³", "z (mm)"),
    ]:
        ax.set_title(title)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)
    axes[1, 1].set_ylim(0.0, 0.6)
    fig.suptitle("frostdescent 2D Mesh Independence Verification (50 / 30 / 20 / 10 μm)", fontsize=12)
    fig.savefig(base_out / "mesh_independence_curves.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
