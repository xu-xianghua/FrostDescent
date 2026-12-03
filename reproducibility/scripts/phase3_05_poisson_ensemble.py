#!/usr/bin/env python3
"""
phase3_05_poisson_ensemble.py
论文 P1 补充算例（审稿人防挑刺验证）：
对比“规则分块抖动成核 (jittered grid)”与“完全空间泊松随机成核 (Spatial Poisson, 3 组独立随机种子)”
在 N_0 = 1.78 /mm² (3.0×3.0×2.0 mm, 20 μm hex_prism, 16 个核) 下的系综均值与标准差 (mean ± std)，
检验强干结霜 (-15°C, 75% RH) 与弱驱动 (-10°C, 60% RH) 两种工况下的结果稳健性。

输出固定写入：
- paper/figures/phase3_05_poisson_ensemble.png
- paper/results/phase3_05_summary.json
- paper/results/phase3_05_summary.csv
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


def build_poisson_nuclei(
    nx: int, ny: int, nz: int, d_cc: float, dy_row: float, dz: float,
    lx_mm: float, ly_mm: float, n_nuclei: int, seed: int,
    seed_radius_mm: float = 0.055, seed_phi: float = 0.12,
) -> np.ndarray:
    """完全空间泊松随机播撒 n_nuclei 个初始冰核。"""
    rng = np.random.default_rng(seed)
    phi0 = np.zeros((nz, ny, nx), dtype=np.float64)
    iz_max = min(nz, int(np.ceil((seed_radius_mm * 1e-3) / dz)) + 1)
    zs_mm = (np.arange(iz_max, dtype=np.float64) + 0.5) * dz * 1000.0
    d_cc_mm = d_cc * 1000.0
    dy_mm = dy_row * 1000.0
    rx_cells = int(np.ceil(seed_radius_mm / d_cc_mm)) + 2
    ry_cells = int(np.ceil(seed_radius_mm / dy_mm)) + 2

    xs_c = rng.uniform(0.10, lx_mm - 0.10, size=n_nuclei)
    ys_c = rng.uniform(0.10, ly_mm - 0.10, size=n_nuclei)
    pvs = seed_phi * rng.uniform(0.85, 1.15, size=n_nuclei)

    for xc, yc, pv in zip(xs_c, ys_c, pvs):
        ix_c = int(round(xc / d_cc_mm))
        iy_c = int(round(yc / dy_mm))
        i0, i1 = max(0, ix_c - rx_cells), min(nx, ix_c + rx_cells + 1)
        j0, j1 = max(0, iy_c - ry_cells), min(ny, iy_c + ry_cells + 1)
        js = np.arange(j0, j1, dtype=np.float64)
        is_ = np.arange(i0, i1, dtype=np.float64)
        row_shift = (np.arange(j0, j1) % 2) * (0.5 * d_cc_mm)
        X_loc = (is_[None, :] + 0.5) * d_cc_mm + row_shift[:, None]
        Y_loc = np.broadcast_to(((js + 0.5) * dy_mm)[:, None], (j1 - j0, i1 - i0))
        dist2 = (X_loc[None, :, :] - xc) ** 2 + (Y_loc[None, :, :] - yc) ** 2 + zs_mm[:, None, None] ** 2
        mask = dist2 <= (seed_radius_mm ** 2)
        sub = phi0[:iz_max, j0:j1, i0:i1]
        sub[mask] = np.maximum(sub[mask], pv)
    return phi0


def run_one(T_wall_C: float, rh_amb: float, seed: int, total_time: float = 600.0, dt: float = 0.50):
    lx_mm, ly_mm, lz_mm = 3.0, 3.0, 2.0
    dz = 20e-6
    d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
    dy = 0.5 * np.sqrt(3.0) * d_cc
    nx = int(round((lx_mm * 1e-3) / d_cc))
    ny = int(round((ly_mm * 1e-3) / dy))
    nz = int(round((lz_mm * 1e-3) / dz))

    solver = GPUBoxFrostSolver(
        nx=nx, ny=ny, nz=nz, dx=d_cc, dy=dy, dz=dz,
        T_wall=T_wall_C + 273.15, T_amb=278.15, rh_amb=rh_amb, h_conv=25.0,
        threshold_mode="hermes", grid_type="hex_prism",
        thermal_conductivity_mode="vrh", diffusion_model="bruggeman",
        boundary_resistance_mode="compensated", pcg_tol=1e-6, pcg_check_every=10,
    )
    phi0 = build_poisson_nuclei(nx, ny, nz, d_cc, dy, dz, lx_mm, ly_mm, n_nuclei=16, seed=seed)
    solver.set_initial_phi(phi0)
    del phi0

    n_steps = int(round(total_time / dt))
    rec_every = int(round(10.0 / dt))
    hist = []
    t_cov95 = None
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()

    for step in range(1, n_steps + 1):
        solver.step(dt)
        t_cur = step * dt
        if step % rec_every == 0 or step == n_steps:
            m = solver.compute_metrics()
            mask = solver.phi >= 0.02
            any_f = cp.any(mask, axis=0)
            cov_pct = float(cp.mean(any_f.astype(cp.float64)).item()) * 100.0
            if t_cov95 is None and cov_pct >= 95.0:
                t_cov95 = t_cur
            hist.append({
                "t": t_cur,
                "h_avg": m["mean_thickness_mm"],
                "rho_eff": m["mean_frost_density_kg_m3"],
                "m_g_m2": m["mass_per_area_kg_m2"] * 1000.0,
                "q_w": m["q_wall_W_m2"],
                "cov_pct": cov_pct,
            })

    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0
    mask = solver.phi >= 0.02
    any_f = cp.any(mask, axis=0)
    rev_idx = cp.argmax(mask[::-1, :, :], axis=0)
    h_map = cp.asnumpy(cp.where(any_f, (nz - 1 - rev_idx + 1) * dz * 1000.0, 0.0))
    return {"seed": seed, "wall_s": wall_s, "t_cov95": t_cov95, "hist": hist, "final": hist[-1], "h_map": h_map}


def main():
    fig_dir = PAPER_DIR / "figures"
    res_dir = PAPER_DIR / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    # 读取 phase3_03 中对应 N0=1.78 /mm² 基准值作对比
    with (res_dir / "phase3_03_summary.json").open("r", encoding="utf-8") as fp:
        p33 = {r["case_id"]: r for r in json.load(fp)}
    jittered_ref = p33["S_N0_1.78"]

    regimes = [
        ("strong", -15.0, 0.75, "Strong Dry (-15°C, 75%RH)"),
        ("mild", -10.0, 0.60, "Mild Dry (-10°C, 60%RH)"),
    ]
    seeds = (101, 202, 303)
    rows = []
    ensemble = {}

    print("=== Phase 3.5 (P1): 纯空间泊松随机成核 3 种子系综验证 (N0=1.78 /mm², 225万单元) ===", flush=True)
    for reg, Tw, rh, lbl in regimes:
        runs = []
        for sd in seeds:
            r = run_one(Tw, rh, sd)
            runs.append(r)
            f = r["final"]
            rows.append({
                "regime": reg,
                "seed": sd,
                "wall_s": round(r["wall_s"], 1),
                "t_cov95_s": r["t_cov95"],
                "h_avg_mm": round(f["h_avg"], 4),
                "rho_eff_kg_m3": round(f["rho_eff"], 2),
                "m_g_m2": round(f["m_g_m2"], 2),
                "q_w_W_m2": round(f["q_w"], 1),
            })
            print(
                f"  [{reg:6s} seed={sd}] [{r['wall_s']:4.1f}s] t95={r['t_cov95']:.0f}s, "
                f"h_avg={f['h_avg']:.3f}mm, ρ={f['rho_eff']:.1f}, m={f['m_g_m2']:.2f} g/m², q_w={f['q_w']:.1f}",
                flush=True,
            )
        ensemble[reg] = runs

    stats = {}
    for reg, _, _, _ in regimes:
        runs = ensemble[reg]
        for metric in ("h_avg", "rho_eff", "m_g_m2", "q_w"):
            vals = np.array([r["final"][metric] for r in runs])
            stats[f"{reg}_{metric}_mean"] = round(float(np.mean(vals)), 4)
            stats[f"{reg}_{metric}_std"] = round(float(np.std(vals)), 4)
            stats[f"{reg}_{metric}_cv_pct"] = round(float(np.std(vals) / np.mean(vals) * 100.0), 2)
        t95s = np.array([r["t_cov95"] for r in runs])
        stats[f"{reg}_t95_mean"] = round(float(np.mean(t95s)), 1)
        stats[f"{reg}_t95_std"] = round(float(np.std(t95s)), 1)

    with (res_dir / "phase3_05_summary.json").open("w", encoding="utf-8") as fp:
        json.dump({"runs": rows, "ensemble_stats": stats, "jittered_strong_ref": jittered_ref}, fp, indent=2, ensure_ascii=False)
    with (res_dir / "phase3_05_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"\n  [强干结霜 Poisson 系综 mean±std] h={stats['strong_h_avg_mean']:.3f}±{stats['strong_h_avg_std']:.3f} mm (vs Jittered {jittered_ref['h_avg_mm']:.3f}), "
        f"m={stats['strong_m_g_m2_mean']:.2f}±{stats['strong_m_g_m2_std']:.2f} g/m² (vs Jittered {jittered_ref['m_g_m2']:.2f}), "
        f"q_w={stats['strong_q_w_mean']:.1f}±{stats['strong_q_w_std']:.1f} W/m² (CV={stats['strong_q_w_cv_pct']:.2f}%)",
        flush=True,
    )

    # 绘图：上排 Strong 两个种子 Poisson 高度图 + 覆盖率系综阴影带；下排 m(t) 与 q_w(t) 系综包络
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), constrained_layout=True)

    im0 = axes[0, 0].imshow(ensemble["strong"][0]["h_map"], origin="lower", extent=[0, 3, 0, 3], aspect="equal", cmap="viridis")
    axes[0, 0].set_title(f"Spatial Poisson Realization (seed=101, N0=1.78 /mm²)\nh_avg={ensemble['strong'][0]['final']['h_avg']:.3f}mm")
    axes[0, 0].set_xlabel("x (mm)"); axes[0, 0].set_ylabel("y (mm)")
    fig.colorbar(im0, ax=axes[0, 0], shrink=0.82, label="h (mm)")

    for reg, col, lbl in (("strong", "tab:blue", "Strong (-15°C, 75%)"), ("mild", "tab:orange", "Mild (-10°C, 60%)")):
        runs = ensemble[reg]
        ts = np.array([h["t"] for h in runs[0]["hist"]])
        covs = np.array([[h["cov_pct"] for h in r["hist"]] for r in runs])
        ms = np.array([[h["m_g_m2"] for h in r["hist"]] for r in runs])
        qs = np.array([[h["q_w"] for h in r["hist"]] for r in runs])

        axes[0, 1].fill_between(ts, np.min(covs, axis=0), np.max(covs, axis=0), color=col, alpha=0.22)
        axes[0, 1].plot(ts, np.mean(covs, axis=0), lw=2.2, color=col, label=f"{lbl} Poisson mean")

        axes[1, 0].fill_between(ts, np.min(ms, axis=0), np.max(ms, axis=0), color=col, alpha=0.22)
        axes[1, 0].plot(ts, np.mean(ms, axis=0), lw=2.2, color=col, label=f"{lbl} Poisson mean")

        axes[1, 1].fill_between(ts, np.min(qs, axis=0), np.max(qs, axis=0), color=col, alpha=0.22)
        axes[1, 1].plot(ts, np.mean(qs, axis=0), lw=2.2, color=col, label=f"{lbl} Poisson mean")

    axes[1, 0].scatter([600.0], [jittered_ref["m_g_m2"]], color="black", marker="*", s=130, zorder=6, label="Jittered Grid Ref (Strong)")
    axes[1, 1].scatter([600.0], [jittered_ref["q_w_W_m2"]], color="black", marker="*", s=130, zorder=6, label="Jittered Grid Ref (Strong)")

    axes[0, 1].set_title("Cold-Wall Coverage Ensemble Envelope (3 Seeds)")
    axes[0, 1].set_xlabel("Time (s)"); axes[0, 1].set_ylabel("Coverage (%)"); axes[0, 1].set_ylim(0, 105)
    axes[0, 1].grid(True, alpha=0.3); axes[0, 1].legend(fontsize=8.2)

    axes[1, 0].set_title("Accumulated Frost Mass m(t): Poisson vs. Jittered Grid")
    axes[1, 0].set_xlabel("Time (s)"); axes[1, 0].set_ylabel("Mass per area (g/m²)")
    axes[1, 0].grid(True, alpha=0.3); axes[1, 0].legend(fontsize=8.2)

    axes[1, 1].set_title("Wall Heat Flux q_w(t): Poisson Ensemble vs. Jittered Grid")
    axes[1, 1].set_xlabel("Time (s)"); axes[1, 1].set_ylabel("q_w (W/m²)")
    axes[1, 1].grid(True, alpha=0.3); axes[1, 1].legend(fontsize=8.2)

    fig.suptitle("Phase 3.5: Robustness of 3D Frosting Metrics under Spatial Poisson Random Nucleation", fontsize=12)
    fig.savefig(fig_dir / "phase3_05_poisson_ensemble.png", dpi=180)
    plt.close(fig)
    print(f"Phase 3.5 图件与数据已归档至: {fig_dir} 与 {res_dir}", flush=True)


if __name__ == "__main__":
    main()
