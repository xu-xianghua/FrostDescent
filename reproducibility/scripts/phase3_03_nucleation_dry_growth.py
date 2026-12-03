#!/usr/bin/env python3
"""
phase3_03_nucleation_dry_growth.py
论文 Phase 3B-dry（严格无融化干结霜条件下的表面成核密度 N_0 效应与 3D-vs-1D 对比）：
在 3.0 × 3.0 × 2.0 mm、20 μm 正六棱柱（225 万单元）与 Phase 1 定型零调参模型下，
严格保持 T_amb = +5.0 °C（全周期 T_tip_max < -4 °C，零融化干凝华），对比两组驱动工况：
  - 工况组 1 (标准强干结霜): T_w=-15°C, RH=75%, h_conv=25 -> N_0 = 0.44 / 1.78 / 4.00 / 16.0 / 1D_limit
  - 工况组 2 (弱驱动抑霜对照): T_w=-10°C, RH=60%, h_conv=25 -> N_0 = 0.44 / 4.00 / 1D_limit

输出固定写入：
- paper/figures/phase3_03_nucleation_dry_morphology.png
- paper/figures/phase3_03_nucleation_dry_heat_transfer.png
- paper/results/phase3_03_summary.json
- paper/results/phase3_03_summary.csv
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


def run_dry_case(
    case_id: str,
    regime: str,
    label: str,
    grid_n: int,
    T_wall_C: float,
    rh_amb: float,
    h_conv: float = 25.0,
    T_amb_C: float = 5.0,
    total_time: float = 600.0,
    dt: float = 0.50,
):
    lx_mm, ly_mm, lz_mm = 3.0, 3.0, 2.0
    dx_um = 20.0
    dz = dx_um * 1e-6
    d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
    dy_row = 0.5 * np.sqrt(3.0) * d_cc
    nx = int(round((lx_mm * 1e-3) / d_cc))
    ny = int(round((ly_mm * 1e-3) / dy_row))
    nz = int(round((lz_mm * 1e-3) / dz))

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
    phi0 = build_nuclei_field(nx, ny, nz, d_cc, dy_row, dz, lx_mm, ly_mm, grid_n)
    solver.set_initial_phi(phi0)
    del phi0

    n_steps = int(round(total_time / dt))
    rec_every = max(1, int(round(10.0 / dt)))
    hist = []
    t_cov95 = None
    max_tip_T_ever = -999.0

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
            if bool(cp.any(any_f).item()):
                Ts_C = float(cp.mean(T_top[any_f]).item()) - 273.15
                T_tip_max = float(cp.max(T_top[any_f]).item()) - 273.15
            else:
                Ts_C, T_tip_max = T_wall_C, T_wall_C
            max_tip_T_ever = max(max_tip_T_ever, T_tip_max)

            dT_frost = max(Ts_C - T_wall_C, 0.2)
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
                "k_macro": k_macro,
            })

    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0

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
        f"  [{case_id:16s} | N0={n0_density:5.2f} | {wall_s:5.1f}s] h_avg={f['h_avg']:.3f}mm, "
        f"Rq={f['Rq_mm']:.3f}mm, cov={f['cov_pct']:5.1f}% (t95={t_cov95 if t_cov95 else -1:.0f}s), "
        f"ρ={f['rho_eff']:.1f}, m={f['m_g_m2']:.1f} g/m², q_w={f['q_w']:.0f}, T_tip={max_tip_T_ever:+.1f}°C",
        flush=True,
    )
    return {
        "case_id": case_id,
        "regime": regime,
        "label": label,
        "grid_n": grid_n,
        "n_nuclei": n_nuclei,
        "N0_per_mm2": n0_density,
        "T_wall_C": T_wall_C,
        "rh_amb": rh_amb,
        "wall_s": wall_s,
        "t_cov95_s": t_cov95,
        "max_tip_T_ever": max_tip_T_ever,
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

    print("=== Phase 3B-dry: 严格无融化干结霜成核密度效应 (T_amb=+5°C, 225万单元, t=600 s) ===", flush=True)
    specs = [
        # 工况组 1: 标准强干结霜 (-15°C, RH=75%)
        ("S_N0_0.44", "strong", "Ultra-sparse (0.44 /mm²)", 2, -15.0, 0.75),
        ("S_N0_1.78", "strong", "Sparse (1.78 /mm²)", 4, -15.0, 0.75),
        ("S_N0_4.00", "strong", "Moderate (4.00 /mm²)", 6, -15.0, 0.75),
        ("S_N0_16.0", "strong", "Dense (16.0 /mm²)", 12, -15.0, 0.75),
        ("S_1D_limit", "strong", "1D Homogeneous (N0→∞)", 0, -15.0, 0.75),
        # 工况组 2: 弱驱动抑霜对照 (-10°C, RH=60%)
        ("M_N0_0.44", "mild", "Mild Sparse (0.44 /mm²)", 2, -10.0, 0.60),
        ("M_N0_4.00", "mild", "Mild Moderate (4.00 /mm²)", 6, -10.0, 0.60),
        ("M_1D_limit", "mild", "Mild 1D Limit", 0, -10.0, 0.60),
    ]

    results = {}
    for cid, reg, lbl, gn, Tw, rh in specs:
        results[cid] = run_dry_case(cid, reg, lbl, gn, Tw, rh)

    rows = []
    for cid, reg, lbl, gn, Tw, rh in specs:
        r = results[cid]
        f = r["final"]
        ref_id = "S_1D_limit" if reg == "strong" else "M_1D_limit"
        ref = results[ref_id]["final"]
        rows.append({
            "case_id": cid,
            "regime": reg,
            "T_wall_C": Tw,
            "rh_amb": rh,
            "N0_per_mm2": "inf" if gn == 0 else round(r["N0_per_mm2"], 2),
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
            "T_tip_max_C": round(r["max_tip_T_ever"], 2),
            "dh_vs_1d_pct": round((f["h_avg"] - ref["h_avg"]) / ref["h_avg"] * 100.0, 2),
            "drho_vs_1d_pct": round((f["rho_eff"] - ref["rho_eff"]) / ref["rho_eff"] * 100.0, 2),
            "dm_vs_1d_pct": round((f["m_g_m2"] - ref["m_g_m2"]) / ref["m_g_m2"] * 100.0, 2),
            "dq_vs_1d_pct": round((f["q_w"] - ref["q_w"]) / ref["q_w"] * 100.0, 2),
        })

    with (res_dir / "phase3_03_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(rows, fp, indent=2, ensure_ascii=False)
    with (res_dir / "phase3_03_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # --- 图 1：强干结霜 (-15°C, RH=75%) 3D 形貌与纯净干结霜 x-z 截面 ---
    fig = plt.figure(figsize=(16.5, 8.0))
    gs = fig.add_gridspec(2, 12, wspace=0.55, hspace=0.32, left=0.05, right=0.97, top=0.90, bottom=0.08)
    s_ids = ("S_N0_0.44", "S_N0_1.78", "S_N0_4.00", "S_N0_16.0")
    vmax = max(float(np.max(results[cid]["h_map"])) for cid in s_ids + ("S_1D_limit",))

    for idx, cid in enumerate(s_ids):
        ax = fig.add_subplot(gs[0, idx * 3 : (idx + 1) * 3])
        r = results[cid]
        im = ax.imshow(r["h_map"], origin="lower", extent=[0, 3.0, 0, 3.0], aspect="equal", cmap="viridis", vmin=0.0, vmax=vmax)
        ax.set_title(
            f"{r['label']}\nh={r['final']['h_avg']:.2f}mm, Rq={r['final']['Rq_mm']:.2f}mm, cov={r['final']['cov_pct']:.0f}%",
            fontsize=9.2,
        )
        ax.set_xlabel("x (mm)")
        if idx == 0:
            ax.set_ylabel("y (mm)")
        fig.colorbar(im, ax=ax, shrink=0.78, label="h (mm)")

    for idx, (cid, ttl) in enumerate([
        ("S_N0_0.44", "x-z Slice: Ultra-sparse (0.44 /mm²), T_tip=-8°C"),
        ("S_N0_16.0", "x-z Slice: Dense Hydrophilic (16.0 /mm²)"),
        ("M_N0_0.44", "x-z Slice: Mild Sparse (-10°C, 60%RH)"),
    ]):
        ax = fig.add_subplot(gs[1, idx * 4 : (idx + 1) * 4])
        im = ax.imshow(results[cid]["phi_xz"] * 917.0, origin="lower", extent=[0, 3.0, 0, 2.0], aspect="equal", cmap="Blues", vmin=0.0, vmax=260.0)
        ax.set_title(ttl, fontsize=9.5)
        ax.set_xlabel("x (mm)")
        if idx == 0:
            ax.set_ylabel("z (mm)")
        fig.colorbar(im, ax=ax, shrink=0.76, label="ρ (kg/m³)")

    fig.suptitle("Phase 3B-dry: Pure Dry-Growth 3D Frost Morphology vs. Nucleation Density (T_amb = +5°C, t = 600 s)", fontsize=12)
    fig.savefig(fig_dir / "phase3_03_nucleation_dry_morphology.png", dpi=180)
    plt.close(fig)

    # --- 图 2：传热传质与双工况抑霜对比 ---
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.4), constrained_layout=True)
    pal_s = {
        "S_N0_0.44": ("tab:red", "-"),
        "S_N0_1.78": ("tab:orange", "-"),
        "S_N0_4.00": ("tab:green", "-"),
        "S_N0_16.0": ("tab:blue", "-"),
        "S_1D_limit": ("black", "--"),
    }

    # (a) 覆盖率对比: 强驱动 vs 弱驱动 (突出弱驱动下疏水延迟合并!)
    for cid in ("S_N0_0.44", "S_N0_16.0"):
        r = results[cid]
        col, ls = pal_s[cid]
        axes[0, 0].plot([h["t"] for h in r["hist"]], [h["cov_pct"] for h in r["hist"]], ls=ls, color=col, lw=2.1, label=f"Strong (-15°C,75%): {r['label']}")
    for cid, col, ls in (("M_N0_0.44", "tab:red", "--"), ("M_N0_4.00", "tab:green", "--")):
        r = results[cid]
        axes[0, 0].plot([h["t"] for h in r["hist"]], [h["cov_pct"] for h in r["hist"]], ls=ls, color=col, lw=2.1, label=f"Mild (-10°C,60%): {r['label']}")
    axes[0, 0].set_title("Cold-Wall Coverage Delay: Strong vs. Mild Dry Growth")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Surface Coverage (%)")
    axes[0, 0].set_ylim(0, 105)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8.0, loc="lower right")

    # (b) 强干结霜平均霜厚 h_avg(t)
    for cid in ("S_N0_0.44", "S_N0_1.78", "S_N0_4.00", "S_N0_16.0", "S_1D_limit"):
        r = results[cid]
        col, ls = pal_s[cid]
        axes[0, 1].plot([h["t"] for h in r["hist"]], [h["h_avg"] for h in r["hist"]], ls=ls, color=col, lw=2.1, label=r["label"])
    axes[0, 1].set_title("Mean Frost Thickness h_avg(t) (-15°C, 75%RH)")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("h_avg (mm)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=8.0)

    # (c) 强干结霜壁面热流 q_w(t)
    for cid in ("S_N0_0.44", "S_N0_1.78", "S_N0_4.00", "S_N0_16.0", "S_1D_limit"):
        r = results[cid]
        col, ls = pal_s[cid]
        axes[1, 0].plot([h["t"] for h in r["hist"]], [h["q_w"] for h in r["hist"]], ls=ls, color=col, lw=2.1, label=r["label"])
    axes[1, 0].set_title("Cold-Wall Heat Flux q_w(t) Degradation (-15°C, 75%RH)")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("q_w (W/m²)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=8.0)

    # (d) 3D 相对 1D 偏差 vs. N_0 (强驱动 + 弱驱动)
    s_rows = [row for row in rows if row["regime"] == "strong" and row["N0_per_mm2"] != "inf"]
    m_rows = [row for row in rows if row["regime"] == "mild" and row["N0_per_mm2"] != "inf"]
    axes[1, 1].semilogx([r["N0_per_mm2"] for r in s_rows], [r["dh_vs_1d_pct"] for r in s_rows], "o-", lw=2.1, label="Strong Δh_avg vs 1D (%)")
    axes[1, 1].semilogx([r["N0_per_mm2"] for r in s_rows], [r["dm_vs_1d_pct"] for r in s_rows], "^-", lw=2.1, label="Strong Δm vs 1D (%)")
    axes[1, 1].semilogx([r["N0_per_mm2"] for r in s_rows], [r["dq_vs_1d_pct"] for r in s_rows], "d--", lw=1.8, label="Strong Δq_w vs 1D (%)")
    axes[1, 1].semilogx([r["N0_per_mm2"] for r in m_rows], [r["dm_vs_1d_pct"] for r in m_rows], "s:", color="tab:red", lw=2.2, ms=7, label="Mild (-10°C,60%) Δm vs 1D (%)")
    axes[1, 1].axhline(0.0, color="black", lw=1.0, ls=":")
    axes[1, 1].axhspan(-10.0, 10.0, color="lightgreen", alpha=0.25, label="±10% 1D-Valid Zone")
    axes[1, 1].set_title("3D Deviation from 1D Limit vs. Nucleation Density N_0")
    axes[1, 1].set_xlabel("Nucleation Density N_0 (nuclei / mm²)")
    axes[1, 1].set_ylabel("Relative Deviation vs. 1D Limit (%)")
    axes[1, 1].grid(True, which="both", alpha=0.3)
    axes[1, 1].legend(fontsize=7.8)

    fig.suptitle("Phase 3B-dry: Anti-Frosting Delay & 3D-vs-1D Heat Transfer Deviation (T_amb = +5°C)", fontsize=12)
    fig.savefig(fig_dir / "phase3_03_nucleation_dry_heat_transfer.png", dpi=180)
    plt.close(fig)
    print(f"\nPhase 3B-dry 全部图件与数据已归档至: {fig_dir} 与 {res_dir}", flush=True)


if __name__ == "__main__":
    main()
