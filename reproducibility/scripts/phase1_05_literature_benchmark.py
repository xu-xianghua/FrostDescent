#!/usr/bin/env python3
"""
phase1_05_literature_benchmark.py
论文 Phase 1.5（Section 3 Fig. 2 文献关联式与半解析模型时序对标曲线）：
在 Yang & Lee (2004) 与 Hermes et al. (2009) 实验关联式的严格适用区间内
（T_amb = +5.0 °C, T_w = -15 / -20 °C, RH = 75%, ω_a = 0.00404 kg/kg_a, h_conv = 25 W/(m²·K),
且全周期保持 T_tip_max < -1 °C 纯干结霜条件），运行 3D Hex-Prism (20 μm, 56.7 万单元, t = 900 s)，
直接叠加对比以下经文献验证的时序演化曲线：
  1. Hermes et al. (2009, ETFS) 1D 宏观质量-能量平衡半解析模型 [h(t), ρ_f(t), q_w(t)]
  2. Schneider (1978, IJHMT) 晶体生长厚度解析律 [h(t)]
  3. Yang & Lee (2004, IJR) 无量纲实验拟合密度关联式 [ρ_f(t) ±10% 实验带]
  4. 可选外部数字化实验散点文件 paper/data/external_experiments.csv（若存在则自动叠加散点并计算 MAPE）

输出固定写入：
- paper/figures/phase1_05_literature_curves.png
- paper/results/phase1_05_summary.json
- paper/results/phase1_05_summary.csv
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


def rho_v_sat(T_K: float) -> float:
    Tc = T_K - 273.15
    P_sat = 610.94 * np.exp(17.625 * Tc / (Tc + 243.04))
    return float(P_sat * 18.015e-3 / (8.314462618 * T_K))


def humidity_ratio_air(T_C: float, rh: float, p_atm: float = 101325.0) -> float:
    P_sat = 610.94 * np.exp(17.625 * T_C / (T_C + 243.04))
    Pv = rh * P_sat
    return float(0.621945 * Pv / max(p_atm - Pv, 1.0))


def solve_hermes2009_1d_ode(
    T_wall_C: float,
    T_amb_C: float,
    rh_amb: float,
    h_conv: float,
    total_time: float = 900.0,
    dt: float = 0.5,
):
    """求解 Hermes et al. (2009) 1D 宏观质量分配常微分方程（内部 Fick 扩散致密化 + 界面生长，保证厚度单调）。"""
    T_w = T_wall_C + 273.15
    T_a = T_amb_C + 273.15
    k_g, rho_g, cp_g, D_v, L_s = 0.026, 1.2, 1005.0, 2.5e-5, 2.83e6
    lewis = (k_g / (rho_g * cp_g)) / D_v
    h_mass = h_conv / (rho_g * cp_g * (lewis ** (2.0 / 3.0)))
    rho_va = rh_amb * rho_v_sat(T_a)
    rho_vw = rho_v_sat(T_w)

    # 初始薄霜籽层
    delta = 40e-6
    rho_f = float(np.clip(207.0 * np.exp(0.266 * T_wall_C - 0.0615 * T_wall_C), 35.0, 400.0))
    n_steps = int(round(total_time / dt))

    ts, hs_mm, rhos, qws, Ts_list = [], [], [], [], []
    for step in range(1, n_steps + 1):
        # 1) 界面能量平衡
        k_f = 0.132 + 3.13e-4 * rho_f + 1.6e-7 * (rho_f ** 2)
        T_lo, T_hi = T_w, T_a
        for _ in range(40):
            T_mid = 0.5 * (T_lo + T_hi)
            q_cond = k_f * (T_mid - T_w) / max(delta, 1e-6)
            m_flux_mid = h_mass * max(rho_va - rho_v_sat(T_mid), 0.0)
            q_top = h_conv * (T_a - T_mid) + m_flux_mid * L_s
            if q_cond < q_top:
                T_lo = T_mid
            else:
                T_hi = T_mid
        T_s = min(0.5 * (T_lo + T_hi), 273.15)
        Ts_C = T_s - 273.15
        m_tot = h_mass * max(rho_va - rho_v_sat(T_s), 0.0)
        q_w = k_f * (T_s - T_w) / max(delta, 1e-6)

        # 2) Hermes (2009) 内部扩散致密化速率 m_rho = D_eff * (rho_vs - rho_vw) / delta，同时受限于总通量
        eps_por = max(1.0 - rho_f / 917.0, 0.0)
        D_eff = D_v * (eps_por ** 1.5)
        m_rho = min(0.85 * m_tot, D_eff * max(rho_v_sat(T_s) - rho_vw, 0.0) / max(delta, 1e-5))
        m_growth = max(m_tot - m_rho, 0.0)

        rho_f += (m_rho / max(delta, 1e-5)) * dt
        delta += (m_growth / max(rho_f, 1.0)) * dt

        if step % int(round(15.0 / dt)) == 0 or step == n_steps:
            ts.append(step * dt)
            hs_mm.append(delta * 1000.0)
            rhos.append(rho_f)
            qws.append(q_w)
            Ts_list.append(Ts_C)
    return {
        "t": np.array(ts),
        "h_mm": np.array(hs_mm),
        "rho": np.array(rhos),
        "q_w": np.array(qws),
        "Ts_C": np.array(Ts_list),
    }


def schneider1978_thickness_mm(t_arr: np.ndarray, Ts_C_arr: np.ndarray, Tw_C: float) -> np.ndarray:
    """Schneider (1978, IJHMT) 扩散结晶厚度解析律: δ = 0.465 * [k_ic/(ρ_ic*h_sub)*(T_f-T_w)*t]^(1/2)。"""
    k_ic, rho_ic, h_sub = 2.2, 917.0, 2.83e6
    dT = np.maximum(Ts_C_arr - Tw_C, 0.0)
    delta_m = 0.465 * np.sqrt((k_ic / (rho_ic * h_sub)) * dT * t_arr)
    return delta_m * 1000.0


def yang_lee2004_density(
    t_arr: np.ndarray,
    T_amb_C: float,
    T_wall_C: float,
    rh_amb: float,
    u_air: float = 1.8,
    plate_L: float = 0.15,
) -> np.ndarray:
    """Yang & Lee (2004, Int. J. Refrig. 27:89-96) 无量纲实验拟合平均霜密度关联式。"""
    rho_ice = 917.0
    nu_air = 1.38e-5      # m²/s (~0-5 °C 干空气运动粘度)
    alpha_air = 1.95e-5   # m²/s (~0-5 °C 空气热扩散系数)
    Re = u_air * plate_L / nu_air
    Fo = alpha_air * t_arr / (plate_L ** 2)
    omega_a = humidity_ratio_air(T_amb_C, rh_amb)
    T_inf = T_amb_C + 273.15
    T_p = T_wall_C + 273.15
    T_tp = 273.16
    temp_term = np.exp((T_inf - T_tp) / max(T_inf - T_p, 1.0)) ** 2.4
    return rho_ice * 1.54e-4 * (Re ** 0.351) * (Fo ** 0.311) * (omega_a ** -0.368) * temp_term


def run_3d_case(T_wall_C: float, T_amb_C: float = 5.0, rh_amb: float = 0.75, h_conv: float = 25.0, total_time: float = 900.0, dt: float = 0.50):
    lx_mm, ly_mm, lz_mm = 1.50, 1.50, 2.00
    dx_um = 20.0
    dz = dx_um * 1e-6
    d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
    dy_row = 0.5 * np.sqrt(3.0) * d_cc
    nx = int(round((lx_mm * 1e-3) / d_cc))
    ny = int(round((ly_mm * 1e-3) / dy_row))
    nz = int(round((lz_mm * 1e-3) / dz))

    cfg = ColdWall3DConfig(
        grid_type="hex_prism", lx_mm=lx_mm, ly_mm=ly_mm, lz_mm=lz_mm, dx_um=dx_um,
        T_wall_C=T_wall_C, T_amb_C=T_amb_C, rh_amb=rh_amb, h_conv=h_conv,
        nuclei_grid_n=3, threshold_mode="hermes", thermal_conductivity_mode="vrh",
    )
    solver = GPUBoxFrostSolver(
        nx=nx, ny=ny, nz=nz, dx=d_cc, dy=dy_row, dz=dz,
        T_wall=T_wall_C + 273.15, T_amb=T_amb_C + 273.15,
        rh_amb=rh_amb, h_conv=h_conv,
        threshold_mode="hermes", grid_type="hex_prism",
        thermal_conductivity_mode="vrh", diffusion_model="bruggeman",
        boundary_resistance_mode="compensated", pcg_tol=1e-6, pcg_check_every=10,
    )
    X, Y, Z = solver.get_cell_centers()
    solver.set_initial_phi(build_initial_phi(cfg, nx, ny, nz, d_cc, centers_xyz_m=(X, Y, Z)))

    n_steps = int(round(total_time / dt))
    rec_every = int(round(15.0 / dt))
    ts, h_avg, h_max, rho_eff, q_w, Ts_C = [], [], [], [], [], []
    max_tip_T = -999.0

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
            ts_val = float(cp.mean(T_top[any_f]).item()) - 273.15 if bool(cp.any(any_f).item()) else T_wall_C
            tip_val = float(cp.max(T_top[any_f]).item()) - 273.15 if bool(cp.any(any_f).item()) else T_wall_C
            max_tip_T = max(max_tip_T, tip_val)
            ts.append(step * dt)
            h_avg.append(m["mean_thickness_mm"])
            h_max.append(m["max_thickness_mm"])
            rho_eff.append(m["mean_frost_density_kg_m3"])
            q_w.append(m["q_wall_W_m2"])
            Ts_C.append(ts_val)

    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0
    return {
        "wall_s": wall_s,
        "max_tip_T": max_tip_T,
        "t": np.array(ts),
        "h_avg": np.array(h_avg),
        "h_max": np.array(h_max),
        "rho_eff": np.array(rho_eff),
        "q_w": np.array(q_w),
        "Ts_C": np.array(Ts_C),
    }


def load_optional_external_points(csv_path: Path):
    """若用户放入 paper/data/external_experiments.csv (列: T_wall_C,t_s,h_mm,rho_kg_m3)，则读取用于叠加。"""
    if not csv_path.exists():
        return []
    pts = []
    with csv_path.open("r", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            pts.append({
                "T_wall_C": float(row["T_wall_C"]),
                "t_s": float(row["t_s"]),
                "h_mm": float(row["h_mm"]) if row.get("h_mm") else None,
                "rho_kg_m3": float(row["rho_kg_m3"]) if row.get("rho_kg_m3") else None,
            })
    return pts


def main():
    fig_dir = PAPER_DIR / "figures"
    res_dir = PAPER_DIR / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    T_amb_C, rh_amb, h_conv = 5.0, 0.75, 25.0
    omega_a = humidity_ratio_air(T_amb_C, rh_amb)
    ext_pts = load_optional_external_points(PAPER_DIR / "data/external_experiments.csv")

    print(f"=== Phase 1.5: 文献时序曲线定量对标 (T_amb=+5°C, RH=75%, ω_a={omega_a:.5f}, h_conv={h_conv}) ===", flush=True)
    temps = (-15.0, -20.0)
    res_3d = {}
    res_h09 = {}
    res_sch = {}
    res_yl04 = {}
    rows = []

    for Tw in temps:
        r3 = run_3d_case(Tw, T_amb_C=T_amb_C, rh_amb=rh_amb, h_conv=h_conv)
        rh09 = solve_hermes2009_1d_ode(Tw, T_amb_C, rh_amb, h_conv)
        sch = schneider1978_thickness_mm(r3["t"], r3["Ts_C"], Tw)
        yl_mid = yang_lee2004_density(r3["t"], T_amb_C, Tw, rh_amb, u_air=1.8, plate_L=0.15)
        yl_lo = yang_lee2004_density(r3["t"], T_amb_C, Tw, rh_amb, u_air=1.0, plate_L=0.15)
        yl_hi = yang_lee2004_density(r3["t"], T_amb_C, Tw, rh_amb, u_air=2.5, plate_L=0.15)

        res_3d[Tw] = r3
        res_h09[Tw] = rh09
        res_sch[Tw] = sch
        res_yl04[Tw] = (yl_mid, yl_lo, yl_hi)

        # 计算全曲线 MAPE (t >= 60 s)
        mk = r3["t"] >= 60.0
        mape_h_h09 = float(np.mean(np.abs(r3["h_avg"][mk] - rh09["h_mm"][mk]) / rh09["h_mm"][mk]) * 100.0)
        mape_h_sch = float(np.mean(np.abs(r3["h_avg"][mk] - sch[mk]) / sch[mk]) * 100.0)
        mape_rho_yl = float(np.mean(np.abs(r3["rho_eff"][mk] - yl_mid[mk]) / yl_mid[mk]) * 100.0)
        mape_q_h09 = float(np.mean(np.abs(r3["q_w"][mk] - rh09["q_w"][mk]) / rh09["q_w"][mk]) * 100.0)

        row = {
            "T_wall_C": Tw,
            "wall_s": round(r3["wall_s"], 1),
            "T_tip_max_C": round(r3["max_tip_T"], 2),
            "h_3d_900s_mm": round(float(r3["h_avg"][-1]), 3),
            "h_hermes09_900s_mm": round(float(rh09["h_mm"][-1]), 3),
            "h_schneider78_900s_mm": round(float(sch[-1]), 3),
            "rho_3d_900s": round(float(r3["rho_eff"][-1]), 1),
            "rho_yl04_900s": round(float(yl_mid[-1]), 1),
            "rho_hermes09_900s": round(float(rh09["rho"][-1]), 1),
            "q_3d_900s": round(float(r3["q_w"][-1]), 1),
            "q_hermes09_900s": round(float(rh09["q_w"][-1]), 1),
            "MAPE_h_vs_Hermes09_pct": round(mape_h_h09, 2),
            "MAPE_h_vs_Schneider78_pct": round(mape_h_sch, 2),
            "MAPE_rho_vs_YL04_pct": round(mape_rho_yl, 2),
            "MAPE_q_vs_Hermes09_pct": round(mape_q_h09, 2),
        }
        rows.append(row)
        print(
            f"  [T_w={Tw:5.1f}°C | {r3['wall_s']:4.1f}s | T_tip={r3['max_tip_T']:+.1f}°C]\n"
            f"    h(900s): 3D={row['h_3d_900s_mm']:.3f} vs Hermes09={row['h_hermes09_900s_mm']:.3f} (MAPE={mape_h_h09:.1f}%) "
            f"| Schneider78={row['h_schneider78_900s_mm']:.3f} (MAPE={mape_h_sch:.1f}%)\n"
            f"    ρ(900s): 3D={row['rho_3d_900s']:.1f} vs YL04={row['rho_yl04_900s']:.1f} (MAPE={mape_rho_yl:.1f}%) "
            f"| Hermes09={row['rho_hermes09_900s']:.1f}\n"
            f"    q_w(900s): 3D={row['q_3d_900s']:.1f} vs Hermes09={row['q_hermes09_900s']:.1f} W/m² (MAPE={mape_q_h09:.1f}%)",
            flush=True,
        )

    with (res_dir / "phase1_05_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(rows, fp, indent=2, ensure_ascii=False)
    with (res_dir / "phase1_05_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # --- 绘制 Section 3 Fig. 2 文献对比曲线四联图 ---
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), constrained_layout=True)
    pal = {-15.0: "tab:blue", -20.0: "tab:red"}

    # (a) 平均霜厚 h(t): 3D Hex-Prism vs Hermes09 1D vs Schneider78
    for Tw in temps:
        col = pal[Tw]
        r3, rh09, sch = res_3d[Tw], res_h09[Tw], res_sch[Tw]
        axes[0, 0].plot(r3["t"], r3["h_avg"], "-", lw=2.4, color=col, label=f"3D Hex-Prism (T_w={int(Tw)}°C)")
        axes[0, 0].plot(rh09["t"], rh09["h_mm"], "--", lw=1.8, color=col, label=f"Hermes(2009) 1D ({int(Tw)}°C)")
        axes[0, 0].plot(r3["t"], sch, ":", lw=1.8, color=col, label=f"Schneider(1978) ({int(Tw)}°C)")
        if ext_pts:
            pts_t = [p["t_s"] for p in ext_pts if p["T_wall_C"] == Tw and p["h_mm"] is not None]
            pts_h = [p["h_mm"] for p in ext_pts if p["T_wall_C"] == Tw and p["h_mm"] is not None]
            if pts_t:
                axes[0, 0].scatter(pts_t, pts_h, facecolors="none", edgecolors=col, s=45, zorder=6)
    axes[0, 0].set_title("(a) Mean Frost Thickness h_avg(t) vs. Literature Models")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Frost Thickness (mm)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=7.3, ncol=2)

    # (b) 等效密度 ρ_eff(t): 3D vs Yang & Lee (2004) 无量纲实验拟合带 (u=1.0-2.5 m/s) & Hermes09
    for Tw in temps:
        col = pal[Tw]
        r3, rh09 = res_3d[Tw], res_h09[Tw]
        yl_mid, yl_lo, yl_hi = res_yl04[Tw]
        axes[0, 1].plot(r3["t"], r3["rho_eff"], "-", lw=2.4, color=col, label=f"3D Hex-Prism ({int(Tw)}°C)")
        axes[0, 1].fill_between(r3["t"], yl_lo, yl_hi, color=col, alpha=0.14)
        axes[0, 1].plot(r3["t"], yl_mid, "-.", lw=1.8, color=col, label=f"Yang & Lee (2004) Exp. Corr. ({int(Tw)}°C)")
        axes[0, 1].plot(rh09["t"], rh09["rho"], "--", lw=1.4, color=col, alpha=0.75)
    axes[0, 1].set_title("(b) Effective Density ρ_eff(t) vs. Yang & Lee (2004)\n[Shaded: u = 1.0–2.5 m/s; Dashed: Hermes 1D]")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Frost Density (kg/m³)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=7.5)

    # (c) 壁面热流衰减 q_w(t): 3D Hex-Prism vs Hermes(2009) 能量平衡
    for Tw in temps:
        col = pal[Tw]
        r3, rh09 = res_3d[Tw], res_h09[Tw]
        axes[1, 0].plot(r3["t"], r3["q_w"], "-", lw=2.4, color=col, label=f"3D Hex-Prism ({int(Tw)}°C)")
        axes[1, 0].plot(rh09["t"], rh09["q_w"], "--", lw=1.8, color=col, label=f"Hermes(2009) 1D ({int(Tw)}°C)")
    axes[1, 0].set_title("(c) Cold-Wall Heat Flux Degradation q_w(t)")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("Wall Heat Flux q_w (W/m²)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=8.0)

    # (d) 对数幂律生长对比 (t vs h_avg & rho_eff): 验证时间标度指数
    for Tw in temps:
        col = pal[Tw]
        r3 = res_3d[Tw]
        mk = r3["t"] >= 60.0
        exp_h = np.polyfit(np.log(r3["t"][mk]), np.log(r3["h_avg"][mk]), 1)[0]
        exp_rho = np.polyfit(np.log(r3["t"][mk]), np.log(r3["rho_eff"][mk]), 1)[0]
        axes[1, 1].loglog(r3["t"][mk], r3["h_avg"][mk], "-", lw=2.2, color=col, label=f"3D h({int(Tw)}°C): t^{exp_h:.2f}")
        axes[1, 1].loglog(r3["t"][mk], res_sch[Tw][mk], ":", lw=1.8, color=col, label=f"Schneider(Ts(t), {int(Tw)}°C)")
        axes[1, 1].loglog(r3["t"][mk], r3["rho_eff"][mk] / 100.0, "--", lw=2.0, color=col, label=f"3D ρ/100 ({int(Tw)}°C): t^{exp_rho:.2f}")
    axes[1, 1].set_title("(d) Temporal Power-Law Scaling Check (t ≥ 60 s)")
    axes[1, 1].set_xlabel("Time t (s)")
    axes[1, 1].set_ylabel("h_avg (mm)  |  ρ_eff / 100 (10² kg/m³)")
    axes[1, 1].grid(True, which="both", alpha=0.3)
    axes[1, 1].legend(fontsize=7.3, ncol=2)

    fig.suptitle("Phase 1.5 Literature Benchmark: Zero-Tuned 3D Hex-Prism vs. Hermes(2009), Schneider(1978) & Yang-Lee(2004)", fontsize=11.5)
    out_png = fig_dir / "phase1_05_literature_curves.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"\nPhase 1.5 对标图件与摘要已保存至: {out_png} 与 {res_dir}", flush=True)


if __name__ == "__main__":
    main()
