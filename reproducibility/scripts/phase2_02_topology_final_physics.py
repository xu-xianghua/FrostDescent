#!/usr/bin/env python3
"""
phase2_02_topology_final_physics.py
论文 P0 补充算例（统一 Section 3.2 与 Section 4 的物理口径）：
在最终定型零调参干结霜模型 (vrh 导热 + bruggeman 扩散 + z>h_max 自洽补偿 + hermes 局部闭合,
T_w=-15°C, T_amb=+5°C, RH=75%, h_conv=25, t=900 s) 下，
同场对比三种正多边形棱柱网格 (tri_prism / cartesian / hex_prism) 在 50 μm 与 20 μm 下的表现。

输出固定写入：
- paper/figures/phase2_02_topology_final_physics.png
- paper/results/phase2_02_summary.json
- paper/results/phase2_02_summary.csv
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


def run_one(dx_um: float, grid_type: str, total_time: float = 900.0, dt: float = 0.50):
    lx_mm, ly_mm, lz_mm = 1.50, 1.50, 2.00
    dz = dx_um * 1e-6
    if grid_type == "hex_prism":
        dx_s = dz * np.sqrt(2.0 / np.sqrt(3.0))
        dy_s = 0.5 * np.sqrt(3.0) * dx_s
        nx = int(round((lx_mm * 1e-3) / dx_s))
        ny = int(round((ly_mm * 1e-3) / dy_s))
    elif grid_type == "tri_prism":
        dx_s = dz * (2.0 / (3.0 ** 0.25))
        dy_s = 0.5 * np.sqrt(3.0) * dx_s
        nx = int(round((lx_mm * 1e-3) / (0.5 * dx_s)))
        ny = int(round((ly_mm * 1e-3) / dy_s))
    else:
        dx_s = dy_s = dz
        nx = int(round((lx_mm * 1e-3) / dx_s))
        ny = int(round((ly_mm * 1e-3) / dy_s))
    nz = int(round((lz_mm * 1e-3) / dz))

    cfg = ColdWall3DConfig(
        grid_type=grid_type, lx_mm=lx_mm, ly_mm=ly_mm, lz_mm=lz_mm, dx_um=dx_um,
        T_wall_C=-15.0, T_amb_C=5.0, rh_amb=0.75, h_conv=25.0,
        nuclei_grid_n=3, threshold_mode="hermes", thermal_conductivity_mode="vrh",
    )
    solver = GPUBoxFrostSolver(
        nx=nx, ny=ny, nz=nz, dx=dx_s, dy=dy_s, dz=dz,
        T_wall=258.15, T_amb=278.15, rh_amb=0.75, h_conv=25.0,
        threshold_mode="hermes", grid_type=grid_type,
        thermal_conductivity_mode="vrh", diffusion_model="bruggeman",
        boundary_resistance_mode="compensated", pcg_tol=1e-6, pcg_check_every=10,
    )
    X, Y, Z = solver.get_cell_centers()
    solver.set_initial_phi(build_initial_phi(cfg, nx, ny, nz, dx_s, centers_xyz_m=(X, Y, Z)))

    n_steps = int(round(total_time / dt))
    rec_every = int(round(15.0 / dt))
    hist = []
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        solver.step(dt)
        if step % rec_every == 0 or step == n_steps:
            m = solver.compute_metrics()
            hist.append({
                "t": step * dt,
                "h_avg": m["mean_thickness_mm"],
                "h_max": m["max_thickness_mm"],
                "rho_eff": m["mean_frost_density_kg_m3"],
                "m_g_m2": m["mass_per_area_kg_m2"] * 1000.0,
                "q_w": m["q_wall_W_m2"],
            })
    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0

    mask = solver.phi >= 0.02
    any_f = cp.any(mask, axis=0)
    rev_idx = cp.argmax(mask[::-1, :, :], axis=0)
    h_map = cp.asnumpy(cp.where(any_f, (nz - 1 - rev_idx + 1) * dz * 1000.0, 0.0))

    return {
        "grid_type": grid_type,
        "dx_um": dx_um,
        "n_cells": nx * ny * nz,
        "wall_s": wall_s,
        "hist": hist,
        "final": hist[-1],
        "h_map": h_map,
        "X_mm": X[0] * 1000.0,
        "Y_mm": Y[0] * 1000.0,
    }


def main():
    fig_dir = PAPER_DIR / "figures"
    res_dir = PAPER_DIR / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    grids = ("tri_prism", "cartesian", "hex_prism")
    results = {}
    rows = []
    print("=== Phase 2.2 (P0): 定型干结霜模型下的三类正多边形棱柱同场对照 (t=900 s) ===", flush=True)

    for dx_um in (50.0, 20.0):
        print(f"\n--- dx = {dx_um:.0f} μm ---", flush=True)
        for gt in grids:
            r = run_one(dx_um, gt)
            results[(dx_um, gt)] = r
            f = r["final"]
            print(
                f"  [{gt:9s} | {r['n_cells']:7,d} | {r['wall_s']:5.2f}s] "
                f"h_avg={f['h_avg']:.3f}mm, h_max={f['h_max']:.3f}mm, "
                f"ρ_eff={f['rho_eff']:.1f}, m={f['m_g_m2']:.2f} g/m², q_w={f['q_w']:.1f} W/m²",
                flush=True,
            )
        ref = results[(dx_um, "hex_prism")]["final"]
        for gt in grids:
            r = results[(dx_um, gt)]
            f = r["final"]
            rows.append({
                "dx_um": dx_um,
                "grid_type": gt,
                "n_cells": r["n_cells"],
                "wall_s": round(r["wall_s"], 2),
                "h_avg_mm": round(f["h_avg"], 4),
                "h_max_mm": round(f["h_max"], 4),
                "rho_eff_kg_m3": round(f["rho_eff"], 2),
                "m_g_m2": round(f["m_g_m2"], 2),
                "q_w_W_m2": round(f["q_w"], 1),
                "dh_vs_hex_pct": round((f["h_avg"] - ref["h_avg"]) / ref["h_avg"] * 100.0, 2),
                "dm_vs_hex_pct": round((f["m_g_m2"] - ref["m_g_m2"]) / ref["m_g_m2"] * 100.0, 2),
                "dq_vs_hex_pct": round((f["q_w"] - ref["q_w"]) / ref["q_w"] * 100.0, 2),
            })

    with (res_dir / "phase2_02_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(rows, fp, indent=2, ensure_ascii=False)
    with (res_dir / "phase2_02_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig = plt.figure(figsize=(14.6, 8.2))
    gs = fig.add_gridspec(2, 6, wspace=0.45, hspace=0.35, left=0.05, right=0.97, top=0.90, bottom=0.08)

    r20_t, r20_c, r20_h = results[(20.0, "tri_prism")], results[(20.0, "cartesian")], results[(20.0, "hex_prism")]
    vmax = max(float(np.max(r20_t["h_map"])), float(np.max(r20_c["h_map"])), float(np.max(r20_h["h_map"])))

    ax_c = fig.add_subplot(gs[0, 0:2])
    im_c = ax_c.imshow(r20_c["h_map"], origin="lower", extent=[0, 1.5, 0, 1.5], aspect="equal", cmap="viridis", vmin=0, vmax=vmax)
    ax_c.set_title(f"20 μm Cartesian (4-nbr, {r20_c['wall_s']:.1f}s)\nh_avg={r20_c['final']['h_avg']:.3f}mm, m={r20_c['final']['m_g_m2']:.1f} g/m²", fontsize=9.2)
    ax_c.set_xlabel("x (mm)")
    ax_c.set_ylabel("y (mm)")
    fig.colorbar(im_c, ax=ax_c, shrink=0.78, label="h (mm)")

    ax_h = fig.add_subplot(gs[0, 2:4])
    sc_h = ax_h.scatter(r20_h["X_mm"].ravel(), r20_h["Y_mm"].ravel(), c=r20_h["h_map"].ravel(), s=11, marker="h", cmap="viridis", vmin=0, vmax=vmax, edgecolors="none")
    ax_h.set_xlim(0, 1.5); ax_h.set_ylim(0, 1.5); ax_h.set_aspect("equal")
    ax_h.set_title(f"20 μm Hex-Prism (6-nbr, {r20_h['wall_s']:.1f}s)\nh_avg={r20_h['final']['h_avg']:.3f}mm, m={r20_h['final']['m_g_m2']:.1f} g/m²", fontsize=9.2)
    ax_h.set_xlabel("x (mm)")
    fig.colorbar(sc_h, ax=ax_h, shrink=0.78, label="h (mm)")

    ax_t = fig.add_subplot(gs[0, 4:6])
    sc_t = ax_t.scatter(r20_t["X_mm"].ravel(), r20_t["Y_mm"].ravel(), c=r20_t["h_map"].ravel(), s=10, marker="s", cmap="viridis", vmin=0, vmax=vmax, edgecolors="none")
    ax_t.set_xlim(0, 1.5); ax_t.set_ylim(0, 1.5); ax_t.set_aspect("equal")
    ax_t.set_title(f"20 μm Tri-Prism (3-nbr, {r20_t['wall_s']:.1f}s)\nh_avg={r20_t['final']['h_avg']:.3f}mm, m={r20_t['final']['m_g_m2']:.1f} g/m²", fontsize=9.2)
    ax_t.set_xlabel("x (mm)")
    fig.colorbar(sc_t, ax=ax_t, shrink=0.78, label="h (mm)")

    ax_m = fig.add_subplot(gs[1, 0:3])
    ax_q = fig.add_subplot(gs[1, 3:6])
    cols = {"tri_prism": "tab:green", "cartesian": "tab:blue", "hex_prism": "tab:orange"}
    for dx_um, ls in ((50.0, "--"), (20.0, "-")):
        for gt in grids:
            r = results[(dx_um, gt)]
            ts = [h["t"] for h in r["hist"]]
            ax_m.plot(ts, [h["m_g_m2"] for h in r["hist"]], ls=ls, color=cols[gt], lw=2.0, label=f"{int(dx_um)}μm {gt}")
            ax_q.plot(ts, [h["q_w"] for h in r["hist"]], ls=ls, color=cols[gt], lw=2.0, label=f"{int(dx_um)}μm {gt}")

    ax_m.set_title("Topology-Invariant Frost Mass m(t)")
    ax_m.set_xlabel("Time (s)"); ax_m.set_ylabel("Mass per area (g/m²)")
    ax_m.grid(True, alpha=0.3); ax_m.legend(fontsize=8.2, ncol=2)

    ax_q.set_title("Topology-Invariant Wall Heat Flux q_w(t)")
    ax_q.set_xlabel("Time (s)"); ax_q.set_ylabel("q_w (W/m²)")
    ax_q.grid(True, alpha=0.3); ax_q.legend(fontsize=8.2, ncol=2)

    fig.suptitle("Phase 2.2: Regular Prismatic Mesh Comparison under Final Zero-Tuned Dry-Growth Physics (t = 900 s)", fontsize=12)
    fig.savefig(fig_dir / "phase2_02_topology_final_physics.png", dpi=180)
    plt.close(fig)
    print(f"\nPhase 2.2 图件与数据已归档至: {fig_dir} 与 {res_dir}", flush=True)


if __name__ == "__main__":
    main()
