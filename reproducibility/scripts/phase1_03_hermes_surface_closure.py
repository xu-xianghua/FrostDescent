#!/usr/bin/env python3
"""
phase1_03_hermes_surface_closure.py
论文 Phase 1.3 可重复验证脚本：
检验严格按霜表面温度 T_s 评估的零调参闭合 (threshold_mode="hermes_surface")
配合零调参连通骨架导热 (thermal_conductivity_mode="vrh")、Bruggeman 曲折度扩散
与边界层自洽补偿，在 Hermes et al. (2009, ETFS 33: 371-379) 全工况包络
(T_w = -5/-10/-15°C, RH = 50%/80%, T_amb = 16°C, h_conv = 20 W/(m²·K), t = 900 s) 下的定量表现。

输出固定写入：
- paper/figures/phase1_03_hermes_surface_validation.png
- paper/results/phase1_03_summary.json
- paper/results/phase1_03_summary.csv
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


def run_one(
    T_wall_C: float,
    rh_amb: float = 0.80,
    threshold_mode: str = "hermes_surface",
    k_mode: str = "vrh",
    total_time: float = 900.0,
    dt: float = 0.50,
):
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
        T_wall_C=T_wall_C, T_amb_C=16.0, rh_amb=rh_amb, h_conv=20.0,
        threshold_mode=threshold_mode, thermal_conductivity_mode=k_mode,
    )
    solver = GPUBoxFrostSolver(
        nx=nx, ny=ny, nz=nz, dx=d_cc, dy=dy, dz=dz,
        T_wall=T_wall_C + 273.15, T_amb=16.0 + 273.15,
        rh_amb=rh_amb, h_conv=20.0,
        threshold_mode=threshold_mode, grid_type="hex_prism",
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

    cases = [
        ("surf_Tw-5_RH80", -5.0, 0.80, "hermes_surface"),
        ("surf_Tw-10_RH80", -10.0, 0.80, "hermes_surface"),
        ("surf_Tw-15_RH80", -15.0, 0.80, "hermes_surface"),
        ("surf_Tw-10_RH50", -10.0, 0.50, "hermes_surface"),
        ("local_Tw-15_RH80", -15.0, 0.80, "hermes"),
    ]

    results = {}
    rows = []
    print("=== Phase 1.3: Hermes(T_s) 表面温度闭合 + VRH 零调参全工况验证 (t = 900 s) ===")
    for cid, Tw, rh, th_mode in cases:
        r = run_one(Tw, rh_amb=rh, threshold_mode=th_mode, k_mode="vrh")
        results[cid] = r
        f = r["final"]
        rho_h = hermes2009_rho(f["Ts_C"], Tw)
        k_lee = lee1994_k_frost(f["rho_eff"])
        err_rho = (f["rho_eff"] - rho_h) / rho_h * 100.0
        err_k = (f["k_macro"] - k_lee) / k_lee * 100.0
        row = {
            "case_id": cid,
            "threshold_mode": th_mode,
            "T_wall_C": Tw,
            "rh_amb": rh,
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
            f"  {cid:17s} [{r['wall_s']:5.2f}s] h_avg={f['h_avg']:.3f}mm, "
            f"ρ={f['rho_eff']:5.1f} vs Hermes={rho_h:5.1f} ({err_rho:+5.1f}%), "
            f"Ts={f['Ts_C']:5.1f}°C, q_w={r['hist'][0]['q_w']:.0f}->{f['q_w']:.0f}, "
            f"k_macro={f['k_macro']:.3f} vs Lee94={k_lee:.3f} ({err_k:+5.1f}%)"
        )

    with (res_dir / "phase1_03_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(rows, fp, indent=2, ensure_ascii=False)
    with (res_dir / "phase1_03_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 绘图：四联图
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), constrained_layout=True)

    surf_ids = [
        ("surf_Tw-5_RH80", "T_w=-5°C, RH=80%", "tab:blue", "-"),
        ("surf_Tw-10_RH80", "T_w=-10°C, RH=80%", "tab:green", "-"),
        ("surf_Tw-15_RH80", "T_w=-15°C, RH=80%", "tab:red", "-"),
        ("surf_Tw-10_RH50", "T_w=-10°C, RH=50%", "tab:purple", "--"),
    ]

    for cid, lbl, col, ls in surf_ids:
        r = results[cid]
        ts = [h["t"] for h in r["hist"]]
        axes[0, 0].plot(ts, [h["h_avg"] for h in r["hist"]], ls=ls, color=col, lw=2.2, label=lbl)
        axes[0, 1].plot(ts, [h["rho_eff"] for h in r["hist"]], ls=ls, color=col, lw=2.2, label=lbl)
        axes[1, 0].plot(ts, [h["q_w"] for h in r["hist"]], ls=ls, color=col, lw=2.2, label=lbl)

    # 叠加 Hermes(2009) 终态目标星标
    for cid, _, col, _ in surf_ids:
        r = results[cid]
        Tw = [c[1] for c in cases if c[0] == cid][0]
        rho_ref = hermes2009_rho(r["final"]["Ts_C"], Tw)
        axes[0, 1].scatter([900.0], [rho_ref], color=col, marker="*", s=120, zorder=5)
    axes[0, 1].scatter([], [], color="black", marker="*", s=95, label="Hermes(2009) ρ_f(Ts, Tw)")

    axes[0, 0].set_title("Mean Frost Thickness h_avg(t) [VRH + Hermes(T_s)]")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("h_avg (mm)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8.5)

    axes[0, 1].set_title("Effective Density ρ_eff(t) vs. Hermes(2009)")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Density (kg/m³)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=8.5)

    axes[1, 0].set_title("Cold-Wall Heat Flux Decay q_w(t)")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("q_w (W/m²)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=8.5)

    # (d) Parity plot: 模拟 ρ_eff & k_macro vs 实验关联式 (±15% 误差带)
    rho_sim = [r["rho_eff_kg_m3"] for r in rows[:4]]
    rho_exp = [r["rho_hermes_kg_m3"] for r in rows[:4]]
    k_sim = [r["k_macro_W_mK"] * 1000.0 for r in rows[:4]]  # mW/(m·K)
    k_exp = [r["k_lee94_W_mK"] * 1000.0 for r in rows[:4]]
    lim_max = max(max(rho_sim), max(rho_exp), max(k_sim), max(k_exp)) * 1.15
    xs = np.linspace(0, lim_max, 100)
    axes[1, 1].fill_between(xs, 0.85 * xs, 1.15 * xs, color="lightgreen", alpha=0.35, label="±15% Band")
    axes[1, 1].plot(xs, xs, "k--", lw=1.2)
    axes[1, 1].scatter(rho_exp, rho_sim, s=85, color="tab:blue", marker="o", label="ρ_eff vs. Hermes(2009) [kg/m³]", zorder=5)
    axes[1, 1].scatter(k_exp, k_sim, s=95, color="tab:orange", marker="^", label="k_macro vs. Lee(1994) [mW/(m·K)]", zorder=5)
    axes[1, 1].set_xlim(80, lim_max)
    axes[1, 1].set_ylim(80, lim_max)
    axes[1, 1].set_title("Parity Check: Zero-Tuned 3D Model vs. Correlations")
    axes[1, 1].set_xlabel("Correlation Value (Hermes 2009 / Lee 1994)")
    axes[1, 1].set_ylabel("3D Hex-Prism Simulation")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=8.0)

    fig.suptitle("Phase 1.3: Zero-Tuned Physical Model [VRH + Bruggeman D + Compensated BL + Hermes(T_s)]", fontsize=11.5)
    out_png = fig_dir / "phase1_03_hermes_surface_validation.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"\nPhase 1.3 图件与摘要已保存至: {out_png} 与 {res_dir}")


if __name__ == "__main__":
    main()
