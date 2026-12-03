#!/usr/bin/env python3
"""
study_2d_regimes.py
基于 frostdescent (ny=1) 的 2D 竖直截面冷壁面 5 组工况对比研究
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


def main():
    base_out = Path("./output/study_2d_regimes")
    base_out.mkdir(parents=True, exist_ok=True)

    cases = [
        ("C1_baseline_m15C", ColdWall2DConfig(output_dir=str(base_out / "C1_baseline_m15C"), T_wall_C=-15.0, n_nuclei=12)),
        ("C2_cold_m25C", ColdWall2DConfig(output_dir=str(base_out / "C2_cold_m25C"), T_wall_C=-25.0, n_nuclei=12)),
        ("C3_warm_m5C", ColdWall2DConfig(output_dir=str(base_out / "C3_warm_m5C"), T_wall_C=-5.0, n_nuclei=12)),
        ("C4_dense_nuclei", ColdWall2DConfig(output_dir=str(base_out / "C4_dense_nuclei"), T_wall_C=-15.0, n_nuclei=24)),
        ("C5_fine_30um", ColdWall2DConfig(
            output_dir=str(base_out / "C5_fine_30um"),
            lx_mm=4.5, lz_mm=2.1, dx_um=30.0, T_wall_C=-15.0, n_nuclei=8,
            interface_xy_threshold=0.025, interface_z_threshold=0.05, dt=0.20, total_time=480.0,
        )),
    ]

    results = []
    rows = []
    for cid, cfg in cases:
        print(f"\n=== 运行 2D 工况: {cid} ===")
        res = run_2d_case(cfg)
        results.append((cid, res))
        fin = res["snapshots"][-1]
        t_arr = np.array([h["t"] for h in res["history"] if h["t"] >= 0.2 * cfg.total_time and h["mean_thickness_mm"] > 1e-4])
        h_arr = np.array([h["mean_thickness_mm"] for h in res["history"] if h["t"] >= 0.2 * cfg.total_time and h["mean_thickness_mm"] > 1e-4])
        alpha = float(np.polyfit(np.log(t_arr), np.log(h_arr), 1)[0]) if len(t_arr) >= 5 else float("nan")
        rows.append({
            "case_id": cid, "T_wall_C": cfg.T_wall_C, "dx_um": cfg.dx_um, "n_nuclei": cfg.n_nuclei,
            "h_avg_mm": round(fin["mean_thickness_mm"], 3), "h_max_mm": round(fin["max_thickness_mm"], 3),
            "growth_alpha": round(alpha, 3),
            "rho_eff_kg_m3": round(fin["mean_frost_density_kg_m3"], 1),
            "mass_g_m2": round(fin["mass_per_area_kg_m2"] * 1000.0, 2),
            "q_wall_W_m2": round(fin["q_wall_W_m2"], 1),
            "wall_s": round(res["wall_s"], 2),
        })

    with (base_out / "study_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), constrained_layout=True)
    for cid, res in results:
        t = [h["t"] for h in res["history"]]
        axes[0, 0].plot(t, [h["mean_thickness_mm"] for h in res["history"]], lw=2.0, label=cid)
        axes[0, 1].plot(t, [h["mean_frost_density_kg_m3"] for h in res["history"]], lw=2.0, label=cid)
        axes[1, 0].plot(t, [h["q_wall_W_m2"] for h in res["history"]], lw=2.0, label=cid)
        axes[1, 1].plot(res["snapshots"][-1]["density_profile_z"], res["zs_mm"], lw=2.0, label=cid)
    for ax, title, xl, yl in [
        (axes[0, 0], "Mean Frost Thickness", "Time (s)", "mm"),
        (axes[0, 1], "Effective Frost Density", "Time (s)", "kg/m³"),
        (axes[1, 0], "Cold-Wall Heat Flux", "Time (s)", "W/m²"),
        (axes[1, 1], "Final Vertical Density Profile ρ_f(z)", "kg/m³", "z (mm)"),
    ]:
        ax.set_title(title)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)
    fig.suptitle("frostdescent 2D Cold-Wall 5-Regime Comparison", fontsize=12)
    fig.savefig(base_out / "study_curves_comparison.png", dpi=180)
    plt.close(fig)
    print(f"\n5 组 2D 工况对比已保存至: {base_out.resolve()}")


if __name__ == "__main__":
    main()
