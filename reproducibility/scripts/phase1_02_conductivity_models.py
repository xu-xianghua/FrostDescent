#!/usr/bin/env python3
"""
phase1_02_conductivity_models.py
论文 Phase 1.2 可重复验证脚本：
系统对比三种多孔霜层有效导热模型（Bruggeman EMT / Voigt-Reuss-Hill 连通骨架 VRH / Lee 1994 实验关联式）
在 Hermes et al. (2009) 实验工况区间 (T_amb=16°C, RH=80%, h_conv=20 W/(m²·K), T_w=-5/-10/-15°C, t=900 s) 下
对宏观有效导热系数 k_macro、霜表温度 T_s、等效密度 ρ_eff 与霜厚 h_avg 的影响。

输出固定写入：
- paper/figures/phase1_02_conductivity_models.png
- paper/results/phase1_02_summary.json
- paper/results/phase1_02_summary.csv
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
from cases.cold_wall_3d import ColdWall3DConfig, build_initial_phi


def lee1994_k_frost(rho_f: float) -> float:
    return 0.132 + 3.13e-4 * rho_f + 1.6e-7 * (rho_f ** 2)


def hermes2009_rho(Ts_C: float, Tw_C: float) -> float:
    return float(207.0 * np.exp(0.266 * Ts_C - 0.0615 * Tw_C))


def run_one(T_wall_C: float, k_mode: str, total_time: float = 900.0, dt: float = 0.50):
    dx_um = 30.0
    lz_mm = 2.0
    dz = dx_um * 1e-6
    d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
    dy = 0.5 * np.sqrt(3.0) * d_cc
    lx_mm, ly_mm = 1.50, 1.50
    nx = int(round((lx_mm * 1e-3) / d_cc))
    ny = int(round((ly_mm * 1e-3) / dy))
    nz = int(round((lz_mm * 1e-3) / dz))

    cfg = ColdWall3DConfig(
        grid_type="hex_prism", lx_mm=lx_mm, ly_mm=ly_mm, lz_mm=lz_mm, dx_um=dx_um,
        T_wall_C=T_wall_C, T_amb_C=16.0, rh_amb=0.80, h_conv=20.0,
        threshold_mode="hermes", thermal_conductivity_mode=k_mode,
    )
    solver = GPUBoxFrostSolver(
        nx=nx, ny=ny, nz=nz, dx=d_cc, dy=dy, dz=dz,
        T_wall=T_wall_C + 273.15, T_amb=16.0 + 273.15,
        rh_amb=0.80, h_conv=20.0,
        threshold_mode="hermes", grid_type="hex_prism",
        thermal_conductivity_mode=k_mode,
        diffusion_model="bruggeman",
        boundary_resistance_mode="compensated",
        pcg_tol=1e-6, pcg_check_every=10,
    )
    solver.set_initial_phi(build_initial_phi(cfg, nx, ny, nz, d_cc, centers_xyz_m=solver.get_cell_centers()))

    n_steps = int(round(total_time / dt))
    rec_every = max(1, int(round(15.0 / dt)))
    hist = []
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()

    for step in range(1, n_steps + 1):
        solver.step(dt)
        if step % rec_every == 0 or step == n_steps:
            m = solver.compute_metrics()
            mask = solver.phi >= 0.02
            any_f = cp.any(mask, axis=0)
            rev_idx = cp.argmax(mask[::-1, :, :], axis=0)
            top_iz = cp.where(any_f, nz - 1 - rev_idx, 0)
            T_top = cp.take_along_axis(solver.T, top_iz[None, :, :], axis=0)[0]
            Ts_C = float(cp.mean(T_top[any_f]).item()) - 273.15 if bool(cp.any(any_f).item()) else T_wall_C
            dT_frost = max(Ts_C - T_wall_C, 0.2)
            k_macro = m["q_wall_W_m2"] * (m["mean_thickness_mm"] * 1e-3) / dT_frost if m["mean_thickness_mm"] > 0.05 else 0.0
            hist.append({
                "t": step * dt,
                "h_avg": m["mean_thickness_mm"],
                "h_max": m["max_thickness_mm"],
                "rho_eff": m["mean_frost_density_kg_m3"],
                "m_g_m2": m["mass_per_area_kg_m2"] * 1000.0,
                "q_w": m["q_wall_W_m2"],
                "Ts_C": Ts_C,
                "k_macro": k_macro,
            })

    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0
    return {"hist": hist, "final": hist[-1], "wall_s": wall_s}


def main():
    fig_dir = PAPER_DIR / "figures"
    res_dir = PAPER_DIR / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    k_modes = ("emt", "vrh", "lee1994")
    temps = (-5.0, -10.0, -15.0)
    results = {}
    rows = []

    print("=== Phase 1.2: 多孔霜层有效导热模型对比 (EMT vs. VRH vs. Lee1994, t=900 s) ===")
    for k_mode in k_modes:
        print(f"\n--- k_mode = {k_mode} ---")
        for Tw in temps:
            r = run_one(Tw, k_mode)
            results[(k_mode, Tw)] = r
            f = r["final"]
            rho_h = hermes2009_rho(f["Ts_C"], Tw)
            k_lee = lee1994_k_frost(f["rho_eff"])
            err_rho = (f["rho_eff"] - rho_h) / rho_h * 100.0
            err_k = (f["k_macro"] - k_lee) / k_lee * 100.0
            row = {
                "k_mode": k_mode,
                "T_wall_C": Tw,
                "wall_s": round(r["wall_s"], 2),
                "h_avg_mm": round(f["h_avg"], 4),
                "h_max_mm": round(f["h_max"], 4),
                "rho_eff_kg_m3": round(f["rho_eff"], 2),
                "rho_hermes_kg_m3": round(rho_h, 2),
                "rho_err_pct": round(err_rho, 2),
                "Ts_C": round(f["Ts_C"], 2),
                "m_g_m2": round(f["m_g_m2"], 2),
                "q_w_init_W_m2": round(r["hist"][0]["q_w"], 1),
                "q_w_final_W_m2": round(f["q_w"], 1),
                "k_macro_W_mK": round(f["k_macro"], 4),
                "k_lee94_W_mK": round(k_lee, 4),
                "k_err_pct": round(err_k, 2),
            }
            rows.append(row)
            print(
                f"  T_w={Tw:5.1f}°C [{r['wall_s']:5.2f}s] h_avg={f['h_avg']:.3f}mm, "
                f"ρ={f['rho_eff']:5.1f} vs Hermes={rho_h:5.1f} ({err_rho:+5.1f}%), "
                f"Ts={f['Ts_C']:5.1f}°C, q_w={r['hist'][0]['q_w']:.0f}->{f['q_w']:.0f}, "
                f"k_macro={f['k_macro']:.3f} vs Lee94={k_lee:.3f} ({err_k:+5.1f}%)"
            )

    with (res_dir / "phase1_02_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(rows, fp, indent=2, ensure_ascii=False)
    with (res_dir / "phase1_02_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 绘图：2×2 对比图
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.4), constrained_layout=True)
    x_pos = np.arange(len(temps))
    w = 0.24
    colors = {"emt": "tab:gray", "vrh": "tab:blue", "lee1994": "tab:orange"}
    labels = {"emt": "Bruggeman EMT", "vrh": "VRH Connected (0-param)", "lee1994": "Lee (1994) Corr."}

    # (a) 宏观导热系数 k_macro vs Lee(1994) 参考线
    for idx, km in enumerate(k_modes):
        vals = [results[(km, Tw)]["final"]["k_macro"] for Tw in temps]
        axes[0, 0].bar(x_pos + (idx - 1) * w, vals, width=w, color=colors[km], label=labels[km])
    k_refs = [lee1994_k_frost(results[("vrh", Tw)]["final"]["rho_eff"]) for Tw in temps]
    axes[0, 0].plot(x_pos, k_refs, "k*--", ms=10, lw=1.6, label="Lee(1994) Target k_f(ρ)")
    axes[0, 0].set_xticks(x_pos)
    axes[0, 0].set_xticklabels([f"{int(t)}°C" for t in temps])
    axes[0, 0].set_title("Macroscopic Frost Conductivity k_macro (t = 900 s)")
    axes[0, 0].set_ylabel("k_eff (W/(m·K))")
    axes[0, 0].grid(True, axis="y", alpha=0.3)
    axes[0, 0].legend(fontsize=8.5)

    # (b) 终态等效密度 ρ_eff vs Hermes(2009)
    for idx, km in enumerate(k_modes):
        vals = [results[(km, Tw)]["final"]["rho_eff"] for Tw in temps]
        axes[0, 1].bar(x_pos + (idx - 1) * w, vals, width=w, color=colors[km], label=labels[km])
    rho_refs = [hermes2009_rho(results[("vrh", Tw)]["final"]["Ts_C"], Tw) for Tw in temps]
    axes[0, 1].plot(x_pos, rho_refs, "k*--", ms=10, lw=1.6, label="Hermes(2009) Target ρ_f")
    axes[0, 1].set_xticks(x_pos)
    axes[0, 1].set_xticklabels([f"{int(t)}°C" for t in temps])
    axes[0, 1].set_title("Effective Frost Density ρ_eff (t = 900 s)")
    axes[0, 1].set_ylabel("Density (kg/m³)")
    axes[0, 1].grid(True, axis="y", alpha=0.3)
    axes[0, 1].legend(fontsize=8.5)

    # (c) T_w = -15°C 厚度演化 h_avg(t)
    for km in k_modes:
        r = results[(km, -15.0)]
        axes[1, 0].plot([h["t"] for h in r["hist"]], [h["h_avg"] for h in r["hist"]], lw=2.2, color=colors[km], label=labels[km])
    axes[1, 0].set_title("Mean Thickness Evolution h_avg(t) at T_w = -15°C")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("h_avg (mm)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=8.5)

    # (d) T_w = -15°C 壁面热流演化 q_w(t)
    for km in k_modes:
        r = results[(km, -15.0)]
        axes[1, 1].plot([h["t"] for h in r["hist"]], [h["q_w"] for h in r["hist"]], lw=2.2, color=colors[km], label=labels[km])
    axes[1, 1].set_title("Cold-Wall Heat Flux q_w(t) at T_w = -15°C")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_ylabel("q_w (W/m²)")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=8.5)

    fig.suptitle("Phase 1.2: Porous Frost Effective Thermal Conductivity Model Comparison", fontsize=12)
    out_png = fig_dir / "phase1_02_conductivity_models.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"\nPhase 1.2 图件与摘要已保存至: {out_png} 与 {res_dir}")


if __name__ == "__main__":
    main()
