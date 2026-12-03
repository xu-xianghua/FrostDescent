#!/usr/bin/env python3
"""
validate_physical_closure.py
无人工超参数（Hermes 2009 各向同性温度闭合）3D 冷壁面宽温区与网格无关性验证

1. 宽温区对比（30 μm, 50×50×40 = 100,000 cells, t = 300 s, 零人工调参）：
   - T_wall = -5 °C / -15 °C / -25 °C
   - 对比模拟等效密度、霜厚与 Hermes (2009) 经典实验经验值
2. 网格无关性复核（T_wall = -15 °C, t = 300 s）：
   - dx = 50 μm (21,600 cells) vs 30 μm (100,000 cells) vs 20 μm (337,500 cells)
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

from frostdescent import GPUBoxFrostSolver
from cases.cold_wall_3d import ColdWall3DConfig, build_initial_phi


def run_one(label: str, dx_um: float, T_wall_C: float, threshold_mode: str = "hermes", total_time: float = 300.0, dt: float = 0.25):
    cfg = ColdWall3DConfig(
        lx_mm=1.50, ly_mm=1.50, lz_mm=1.20,
        dx_um=dx_um, T_wall_C=T_wall_C, T_amb_C=10.0, rh_amb=0.80, h_conv=25.0,
        threshold_mode=threshold_mode, dt=dt, total_time=total_time,
    )
    dx = dx_um * 1e-6
    nx = int(round(1.5e-3 / dx))
    ny = int(round(1.5e-3 / dx))
    nz = int(round(1.2e-3 / dx))

    solver = GPUBoxFrostSolver(
        nx=nx, ny=ny, nz=nz, dx=dx, dy=dx, dz=dx,
        T_wall=T_wall_C + 273.15, T_amb=283.15, rh_amb=0.80, h_conv=25.0,
        thermal_conductivity_mode="emt",
        threshold_mode=threshold_mode,
        max_deposition_temperature=273.15,
    )
    solver.set_initial_phi(build_initial_phi(cfg, nx, ny, nz, dx))
    n_steps = int(round(total_time / dt))
    rec_interval = max(1, n_steps // 60)

    hist = []
    m0 = solver.compute_metrics()
    hist.append({"t": 0.0, **{k: v for k, v in m0.items() if not isinstance(v, np.ndarray)}})

    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    final_m = m0
    for step in range(1, n_steps + 1):
        solver.step(dt)
        if step % rec_interval == 0 or step == n_steps:
            m = solver.compute_metrics()
            hist.append({"t": step * dt, **{k: v for k, v in m.items() if not isinstance(v, np.ndarray)}})
            if step == n_steps:
                final_m = m
    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0

    # 计算后 80% 霜厚幂律增长指数 alpha
    t_arr = np.array([h["t"] for h in hist if h["t"] >= 0.2 * total_time and h["mean_thickness_mm"] > 1e-4])
    h_arr = np.array([h["mean_thickness_mm"] for h in hist if h["t"] >= 0.2 * total_time and h["mean_thickness_mm"] > 1e-4])
    alpha = float(np.polyfit(np.log(t_arr), np.log(h_arr), 1)[0]) if len(t_arr) >= 5 else float("nan")

    # 统计霜尖温度 T_tip (最高结霜层平均温度)
    phi_h, T_h, _ = solver.get_fields_host()
    mask = phi_h >= 0.02
    any_f = np.any(mask, axis=0)
    rev_idx = np.argmax(mask[::-1, :, :], axis=0)
    top_iz = nz - 1 - rev_idx
    iy_idx, ix_idx = np.where(any_f)
    T_surf_C = float(np.mean(T_h[top_iz[iy_idx, ix_idx], iy_idx, ix_idx]) - 273.15) if iy_idx.size > 0 else T_wall_C
    # Hermes (2009) 宏观经验公式参考值 rho_exp = 207 * exp(0.266 * T_s - 0.0615 * T_w)
    rho_hermes_ref = float(207.0 * np.exp(0.266 * min(T_surf_C, 0.0) - 0.0615 * T_wall_C))

    print(
        f"  [{label:22s}] {nx}x{ny}x{nz} ({nx*ny*nz:6,d}) | "
        f"h_avg={final_m['mean_thickness_mm']:.3f}mm (max={final_m['max_thickness_mm']:.3f}mm, t^{alpha:.2f}) | "
        f"ρ_eff={final_m['mean_frost_density_kg_m3']:5.1f} kg/m³ (T_s={T_surf_C:5.1f}°C, Hermes参考={rho_hermes_ref:5.1f}) | "
        f"m={final_m['mass_per_area_kg_m2']*1000:5.2f} g/m² | {wall_s:5.2f}s"
    )
    return {
        "label": label, "dx_um": dx_um, "T_wall_C": T_wall_C,
        "metrics": final_m, "history": hist, "alpha": alpha,
        "T_surf_C": T_surf_C, "rho_hermes_ref": rho_hermes_ref, "wall_s": wall_s,
    }


def main():
    out_dir = Path("./output/physical_closure_validation")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. 宽温区无调参 3D 验证 (Hermes 2009 各向同性闭合, 30 μm = 100,000 cells, 300 s) ===")
    temp_results = [
        run_one("Hermes_-5C_30um", 30.0, -5.0, "hermes"),
        run_one("Hermes_-15C_30um", 30.0, -15.0, "hermes"),
        run_one("Hermes_-25C_30um", 30.0, -25.0, "hermes"),
    ]

    print("\n=== 2. Hermes 闭合 3D 网格无关性复核 (-15 °C, 50 / 30 / 20 μm, 300 s) ===")
    r50 = run_one("Hermes_-15C_50um", 50.0, -15.0, "hermes")
    r30 = temp_results[1]
    r20 = run_one("Hermes_-15C_20um", 20.0, -15.0, "hermes")

    ref = r20["metrics"]
    print("\n=== Hermes 闭合 3D 网格相对误差 (基准 = 20 μm / 337,500 cells) ===")
    for r in (r50, r30, r20):
        m = r["metrics"]
        dh = (m["mean_thickness_mm"] - ref["mean_thickness_mm"]) / ref["mean_thickness_mm"] * 100.0
        dr = (m["mean_frost_density_kg_m3"] - ref["mean_frost_density_kg_m3"]) / ref["mean_frost_density_kg_m3"] * 100.0
        dm = (m["mass_per_area_kg_m2"] - ref["mass_per_area_kg_m2"]) / ref["mass_per_area_kg_m2"] * 100.0
        print(f"  dx={r['dx_um']:2.0f}μm | h_avg err={dh:+5.2f}% | ρ_eff err={dr:+5.2f}% | m err={dm:+5.2f}%")

    # 绘图
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), constrained_layout=True)
    for r in temp_results:
        t = [h["t"] for h in r["history"]]
        lbl = f"T_wall={r['T_wall_C']:.0f}°C (t^{r['alpha']:.2f})"
        axes[0, 0].plot(t, [h["mean_thickness_mm"] for h in r["history"]], lw=2.2, label=lbl)
        axes[0, 1].plot(t, [h["mean_frost_density_kg_m3"] for h in r["history"]], lw=2.2, label=f"T_wall={r['T_wall_C']:.0f}°C")
    axes[0, 0].set_title("Hermes Closure 3D: Mean Thickness vs Wall Temp")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Mean thickness (mm)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    axes[0, 1].set_title("Hermes Closure 3D: Effective Density vs Wall Temp")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Effective density (kg/m³)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    for r in (r50, r30, r20):
        t = [h["t"] for h in r["history"]]
        lbl = f"dx={r['dx_um']:.0f} μm"
        axes[1, 0].plot(t, [h["mean_thickness_mm"] for h in r["history"]], lw=2.0, label=lbl)
        axes[1, 1].plot(t, [h["mean_frost_density_kg_m3"] for h in r["history"]], lw=2.0, label=lbl)
    axes[1, 0].set_title("Hermes Closure 3D Mesh Check (-15°C): h_avg(t)")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("Mean thickness (mm)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    axes[1, 1].set_title("Hermes Closure 3D Mesh Check (-15°C): ρ_eff(t)")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_ylabel("Effective density (kg/m³)")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()

    fig.suptitle("Zero-Tuned-Parameter Hermes(2009) Isotropic Closure: 3D Validation", fontsize=12)
    fig.savefig(out_dir / "hermes_closure_3d_validation.png", dpi=180)
    plt.close(fig)
    print(f"\n验证图已保存至: {(out_dir / 'hermes_closure_3d_validation.png').resolve()}")


if __name__ == "__main__":
    main()
