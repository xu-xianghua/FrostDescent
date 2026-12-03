#!/usr/bin/env python3
"""
phase1_04_top_crusting_diagnosis.py
论文 Phase 1.4 专项物理诊断脚本：
剖析霜层顶部深蓝致密柱（top-crusting / inverted clubs）究竟是真实物理还是模型/数值效应，
并绘制真实 3D 霜层体分布 + 多高度水平切片 + 四组对照剖面与纵向 ρ_f(z)/T(z) 曲线。

四组对照 (1.5 × 1.5 × 2.0 mm, 20 μm hex_prism, T_w=-15°C, RH=80%, h_conv=20, t=600 s):
  1. Hermes_Tamb16_cap400 : 基准 (T_amb=+16°C, hermes_rho_max=400)
  2. Hermes_Tamb5_cap400  : 低温环境对照 (T_amb=+5°C, 霜尖远离 0°C)
  3. Hermes_Tamb16_cap150 : 收窄上界对照 (T_amb=+16°C, hermes_rho_max=150)
  4. Hayashi_Tamb16       : Hayashi(1977) 闭合对照 (T_amb=+16°C)

输出固定写入：
- paper/figures/phase1_04_3d_frost_structure.png
- paper/figures/phase1_04_crusting_comparison.png
- paper/results/phase1_04_summary.json
- paper/results/phase1_04_summary.csv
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

from frostdescent import GPUBoxFrostSolver, export_hex_prism_vtk
from cases.cold_wall_3d import ColdWall3DConfig, build_initial_phi


def run_diag_case(
    case_id: str,
    title: str,
    T_amb_C: float = 16.0,
    threshold_mode: str = "hermes",
    hermes_rho_max: float = 400.0,
    total_time: float = 600.0,
    dt: float = 0.50,
):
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
        T_wall_C=-15.0, T_amb_C=T_amb_C, rh_amb=0.80, h_conv=20.0,
        nuclei_grid_n=3, threshold_mode=threshold_mode, thermal_conductivity_mode="vrh",
    )
    solver = GPUBoxFrostSolver(
        nx=nx, ny=ny, nz=nz, dx=d_cc, dy=dy_row, dz=dz,
        T_wall=-15.0 + 273.15, T_amb=T_amb_C + 273.15,
        rh_amb=0.80, h_conv=20.0,
        threshold_mode=threshold_mode,
        hermes_rho_max=hermes_rho_max,
        grid_type="hex_prism",
        thermal_conductivity_mode="vrh",
        diffusion_model="bruggeman",
        boundary_resistance_mode="compensated",
        pcg_tol=1e-6, pcg_check_every=10,
    )
    X, Y, Z = solver.get_cell_centers()
    solver.set_initial_phi(build_initial_phi(cfg, nx, ny, nz, d_cc, centers_xyz_m=(X, Y, Z)))

    n_steps = int(round(total_time / dt))
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        solver.step(dt)
    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0

    m = solver.compute_metrics()
    phi_h, T_h, rho_h = solver.get_fields_host()
    T_prof_C = np.mean(T_h, axis=(1, 2)) - 273.15
    rho_prof = m["density_profile_z"]
    # 霜相内部条件平均密度 (仅统计 phi >= 0.02 单元，反映霜柱本体真实密度)
    frost_cond_rho = np.zeros(nz, dtype=np.float64)
    for k in range(nz):
        sl = phi_h[k]
        mk = sl >= 0.02
        if np.any(mk):
            frost_cond_rho[k] = float(np.mean(sl[mk]) * 917.0)

    mask = phi_h >= 0.02
    any_f = np.any(mask, axis=0)
    rev_idx = np.argmax(mask[::-1, :, :], axis=0)
    h_map = np.where(any_f, (nz - 1 - rev_idx + 1) * dz * 1000.0, 0.0)
    peak_iy = int(np.unravel_index(np.argmax(h_map), h_map.shape)[0])

    top_iz = np.where(any_f, nz - 1 - rev_idx, 0)
    T_top = np.take_along_axis(T_h, top_iz[None, :, :], axis=0)[0]
    Ts_C = float(np.mean(T_top[any_f])) - 273.15 if np.any(any_f) else -15.0
    T_tip_max_C = float(np.max(T_top[any_f])) - 273.15 if np.any(any_f) else -15.0

    print(
        f"  [{case_id:20s} | {wall_s:5.1f}s] h_avg={m['mean_thickness_mm']:.3f}mm, h_max={m['max_thickness_mm']:.3f}mm, "
        f"ρ_eff={m['mean_frost_density_kg_m3']:.1f}, m={m['mass_per_area_kg_m2']*1000:.1f} g/m², "
        f"q_w={m['q_wall_W_m2']:.0f} W/m², Ts={Ts_C:.1f}°C (tip_max={T_tip_max_C:.1f}°C), "
        f"ρ_cond_max_upper={float(np.max(frost_cond_rho[nz//2:])):.1f} kg/m³",
        flush=True,
    )
    return {
        "case_id": case_id,
        "title": title,
        "T_amb_C": T_amb_C,
        "threshold_mode": threshold_mode,
        "hermes_rho_max": hermes_rho_max,
        "wall_s": wall_s,
        "metrics": m,
        "phi": phi_h,
        "T": T_h,
        "rho_v": rho_h,
        "X_mm": X * 1000.0,
        "Y_mm": Y * 1000.0,
        "Z_mm": Z * 1000.0,
        "zs_mm": (np.arange(nz) + 0.5) * dz * 1000.0,
        "T_prof_C": T_prof_C,
        "rho_prof": rho_prof,
        "frost_cond_rho": frost_cond_rho,
        "peak_iy": peak_iy,
        "d_cc": d_cc,
        "dz": dz,
        "Ts_C": Ts_C,
        "T_tip_max_C": T_tip_max_C,
    }


def plot_3d_frost_points(ax, r: dict, title: str, phi_min: float = 0.04, max_pts: int = 35000):
    """在 3D 坐标系中绘制真实 3D 霜层密度分布（按密度着色，高密度深蓝、低密度浅蓝）。"""
    phi = r["phi"]
    ks, js, is_ = np.nonzero(phi >= phi_min)
    if ks.size > max_pts:
        rng = np.random.default_rng(0)
        sel = rng.choice(ks.size, size=max_pts, replace=False)
        ks, js, is_ = ks[sel], js[sel], is_[sel]
    xs = r["X_mm"][ks, js, is_]
    ys = r["Y_mm"][ks, js, is_]
    zs = r["Z_mm"][ks, js, is_]
    rho_loc = phi[ks, js, is_] * 917.0

    # 按密度排序，让高密度核心清晰可见
    order = np.argsort(rho_loc)
    sc = ax.scatter(
        xs[order], ys[order], zs[order],
        c=rho_loc[order], cmap="turbo", vmin=25.0, vmax=380.0,
        s=2.2, alpha=0.55, linewidths=0,
    )
    ax.set_xlim(0, 1.50)
    ax.set_ylim(0, 1.50)
    ax.set_zlim(0, 2.00)
    ax.set_xlabel("x (mm)", fontsize=8.5)
    ax.set_ylabel("y (mm)", fontsize=8.5)
    ax.set_zlabel("z (mm)", fontsize=8.5)
    ax.view_init(elev=22, azim=-55)
    ax.set_title(title, fontsize=9.5)
    return sc


def main():
    fig_dir = PAPER_DIR / "figures"
    res_dir = PAPER_DIR / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    print("=== Phase 1.4: 顶部致密柱物理机理诊断与 3D 结构可视化 (20 μm Hex-Prism, t=600 s) ===", flush=True)
    specs = [
        ("Hermes_Tamb16_cap400", "Hermes (T_amb=16°C, cap=400)", 16.0, "hermes", 400.0),
        ("Hermes_Tamb5_cap400", "Hermes (T_amb=5°C, cap=400)", 5.0, "hermes", 400.0),
        ("Hermes_Tamb16_cap150", "Hermes (T_amb=16°C, cap=150)", 16.0, "hermes", 150.0),
        ("Hayashi_Tamb16", "Hayashi (T_amb=16°C)", 16.0, "hayashi", 400.0),
    ]

    results = {}
    rows = []
    for cid, ttl, tamb, th, cap in specs:
        r = run_diag_case(cid, ttl, T_amb_C=tamb, threshold_mode=th, hermes_rho_max=cap)
        results[cid] = r
        m = r["metrics"]
        nz = len(r["zs_mm"])
        rows.append({
            "case_id": cid,
            "T_amb_C": tamb,
            "threshold_mode": th,
            "hermes_rho_max": cap,
            "wall_s": round(r["wall_s"], 2),
            "h_avg_mm": round(m["mean_thickness_mm"], 4),
            "h_max_mm": round(m["max_thickness_mm"], 4),
            "rho_eff_kg_m3": round(m["mean_frost_density_kg_m3"], 2),
            "m_g_m2": round(m["mass_per_area_kg_m2"] * 1000.0, 2),
            "q_w_W_m2": round(m["q_wall_W_m2"], 1),
            "Ts_mean_C": round(r["Ts_C"], 2),
            "T_tip_max_C": round(r["T_tip_max_C"], 2),
            "rho_cond_mid_kg_m3": round(float(np.mean(r["frost_cond_rho"][15:35])), 1),
            "rho_cond_upper_max_kg_m3": round(float(np.max(r["frost_cond_rho"][nz // 2 :])), 1),
        })

    with (res_dir / "phase1_04_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(rows, fp, indent=2, ensure_ascii=False)
    with (res_dir / "phase1_04_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 导出基准算例 3D VTK（便于用户在 ParaView 中交互式旋转）
    r_base = results["Hermes_Tamb16_cap400"]
    vtk_out = REPO_ROOT / "output/phase1_04_3d_vtk/hermes_tamb16_cap400_hex.vtk"
    export_hex_prism_vtk(vtk_out, r_base["phi"], r_base["T"], r_base["rho_v"], r_base["d_cc"], r_base["dz"], phi_cutoff=0.04)

    # --- 图 1：真实 3D 霜层密度渲染 + 多高度 x-y 水平切片 ---
    fig = plt.figure(figsize=(15.6, 8.6))
    for idx, cid in enumerate(("Hermes_Tamb16_cap400", "Hermes_Tamb5_cap400", "Hermes_Tamb16_cap150")):
        ax3d = fig.add_subplot(2, 3, idx + 1, projection="3d")
        sc = plot_3d_frost_points(ax3d, results[cid], results[cid]["title"])
    cbar_ax = fig.add_axes([0.935, 0.55, 0.014, 0.34])
    fig.colorbar(sc, cax=cbar_ax, label="Local Frost Density ρ (kg/m³)")

    # 下排：基准算例 (Hermes_Tamb16_cap400) 在三个高度 z = 0.06 / 0.50 / 1.30 mm 的水平切片
    z_slices = [(3, "z = 0.07 mm (Basal Crust)"), (25, "z = 0.51 mm (Porous Mid-Layer)"), (65, "z = 1.31 mm (Top Dense Clubs)")]
    for idx, (iz, ttl) in enumerate(z_slices):
        ax2d = fig.add_subplot(2, 3, 4 + idx)
        im = ax2d.imshow(
            r_base["phi"][iz] * 917.0, origin="lower", extent=[0, 1.50, 0, 1.50],
            aspect="equal", cmap="turbo", vmin=0.0, vmax=380.0,
        )
        ax2d.set_title(f"Baseline Horizontal Slice: {ttl}", fontsize=9.5)
        ax2d.set_xlabel("x (mm)")
        if idx == 0:
            ax2d.set_ylabel("y (mm)")
    cbar_ax2 = fig.add_axes([0.935, 0.10, 0.014, 0.34])
    fig.colorbar(im, cax=cbar_ax2, label="Local Frost Density ρ (kg/m³)")

    fig.subplots_adjust(left=0.04, right=0.91, top=0.92, bottom=0.07, wspace=0.22, hspace=0.26)
    fig.suptitle("Phase 1.4: 3D Volumetric Frost Density Distribution & Horizontal Slices (20 μm Hex-Prism, t=600 s)", fontsize=12)
    fig.savefig(fig_dir / "phase1_04_3d_frost_structure.png", dpi=180)
    plt.close(fig)

    # --- 图 2：四组对照 x-z 剖面 + 纵向平均密度 / 霜柱本体密度 / 温度曲线 ---
    fig = plt.figure(figsize=(15.6, 8.2))
    gs = fig.add_gridspec(2, 4, wspace=0.32, hspace=0.34, left=0.05, right=0.96, top=0.90, bottom=0.08)
    for idx, (cid, _, _, _, _) in enumerate(specs):
        ax = fig.add_subplot(gs[0, idx])
        r = results[cid]
        im = ax.imshow(
            r["phi"][:, r["peak_iy"], :] * 917.0, origin="lower",
            extent=[0, 1.50, 0, 2.00], aspect="equal", cmap="Blues", vmin=0.0, vmax=380.0,
        )
        ax.set_title(f"{r['title']}\nh={r['metrics']['mean_thickness_mm']:.2f}mm, ρ={r['metrics']['mean_frost_density_kg_m3']:.0f}", fontsize=9.0)
        ax.set_xlabel("x (mm)")
        if idx == 0:
            ax.set_ylabel("z (mm)")
        if idx == 3:
            fig.colorbar(im, ax=ax, shrink=0.82, label="ρ (kg/m³)")

    colors = {
        "Hermes_Tamb16_cap400": "tab:red",
        "Hermes_Tamb5_cap400": "tab:blue",
        "Hermes_Tamb16_cap150": "tab:green",
        "Hayashi_Tamb16": "tab:orange",
    }

    ax_p1 = fig.add_subplot(gs[1, 0:2])
    for cid, _, _, _, _ in specs:
        r = results[cid]
        ax_p1.plot(r["frost_cond_rho"], r["zs_mm"], lw=2.2, color=colors[cid], label=r["title"])
    ax_p1.set_title("Conditional Frost-Body Density ρ_body(z) (Inside Frost Columns, φ≥0.02)")
    ax_p1.set_xlabel("Mean Density Inside Frost Columns (kg/m³)")
    ax_p1.set_ylabel("Height z (mm)")
    ax_p1.grid(True, alpha=0.3)
    ax_p1.legend(fontsize=8.2)

    ax_p2 = fig.add_subplot(gs[1, 2:4])
    for cid, _, _, _, _ in specs:
        r = results[cid]
        ax_p2.plot(r["T_prof_C"], r["zs_mm"], lw=2.2, color=colors[cid], label=f"{r['title']} (tip_max={r['T_tip_max_C']:.1f}°C)")
    ax_p2.axvline(0.0, color="black", ls=":", lw=1.2, label="0 °C Cutoff")
    ax_p2.set_title("Horizontal-Average Temperature Profile T(z)")
    ax_p2.set_xlabel("Temperature T (°C)")
    ax_p2.set_ylabel("Height z (mm)")
    ax_p2.grid(True, alpha=0.3)
    ax_p2.legend(fontsize=8.2)

    fig.suptitle("Phase 1.4 Diagnosis: Origin of Top-Heavy Dense Frost Columns (T_w = -15°C, t = 600 s)", fontsize=12)
    fig.savefig(fig_dir / "phase1_04_crusting_comparison.png", dpi=180)
    plt.close(fig)
    print(f"Phase 1.4 诊断图与 VTK 已归档至: {fig_dir} 与 {vtk_out}", flush=True)


if __name__ == "__main__":
    main()
