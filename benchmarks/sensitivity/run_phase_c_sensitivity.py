#!/usr/bin/env python3
"""
benchmarks/sensitivity/run_phase_c_sensitivity.py
FrostDescent CPC Phase C discretization, closure, boundary, and lattice-symmetry sensitivity suite (C1-C6):
  - C1: Decoupled dt and pcg_tol sweeps (fixed tol=1e-8 vs. dt; fixed dt=0.25 vs. tol)
  - C2: Hermes threshold clamp-rate statistics (rho_min = 10/25/40/60 kg/m^3 + constant baselines)
  - C3: Vapor storage formulation comparison (apparent vs. porous)
  - C4: External boundary-layer modes (compensated vs. compensated_local vs. series, single & multi-nuclei)
  - C5: Specific interfacial area closures (legacy_cell V^{-1/3} vs. fixed_length l_c=20 um at 40/20 um)
  - C6: 4-fold and 6-fold angular harmonic analysis of single-colony contours (cartesian / hex_prism / tri_prism)

Outputs:
  - paper/cpc/results/phase_c_sensitivity.json
  - paper/cpc/figures/fig_phase_c_sensitivity.png
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from frostdescent import (
    BoundaryConfig,
    FrostSimulation,
    GridConfig,
    PhysicsConfig,
    RunConfig,
    SimulationConfig,
    SolverConfig,
)


def _run_case(
    lx_mm=1.5, ly_mm=1.5, lz_mm=2.0, dx_um=20.0, grid_type="hex_prism",
    dt=0.25, t_end=300.0, pcg_tol=1e-6, nucleation_mode="poisson",
    physics_kw=None, boundary_kw=None, record_clamp=False,
):
    p_kw = dict(physics_kw or {})
    b_kw = dict(boundary_kw or {})
    cfg = SimulationConfig(
        grid=GridConfig.from_domain_mm(lx_mm, ly_mm, lz_mm, dx_um=dx_um, grid_type=grid_type),
        physics=PhysicsConfig(**p_kw),
        boundary=BoundaryConfig(**b_kw),
        solver=SolverConfig(backend="gpu", pcg_tol=pcg_tol, pcg_check_every=10),
        run=RunConfig(dt=dt, total_time=t_end, seed=42, nucleation_mode=nucleation_mode, nucleation_density_per_mm2=4.0),
    )
    sim = FrostSimulation(cfg)
    sim.seed_from_run_config()
    n_steps = int(round(t_end / dt))
    clamp_min_list = []
    clamp_max_list = []
    sim.backend.synchronize()
    t0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        do_rec = record_clamp and (step % max(1, n_steps // 10) == 0 or step == 1)
        sim.step(dt, record_clamp_stats=do_rec)
        if do_rec and sim.last_clamp_stats:
            clamp_min_list.append(sim.last_clamp_stats["hermes_clamped_min_frac"])
            clamp_max_list.append(sim.last_clamp_stats["hermes_clamped_max_frac"])
    sim.backend.synchronize()
    wall_s = time.perf_counter() - t0
    m = sim.compute_metrics()
    res = {
        "wall_s": round(wall_s, 2),
        "h_avg_mm": round(m["mean_thickness_mm"], 4),
        "h_max_mm": round(m["max_thickness_mm"], 4),
        "cov_pct": round(m["coverage_pct"], 2),
        "rho_eff_kg_m3": round(m["mean_frost_density_kg_m3"], 2),
        "m_g_m2": round(m["mass_per_area_kg_m2"] * 1000.0, 3),
        "q_w_W_m2": round(m["q_wall_W_m2"], 2),
        "avg_diff_it": round(sim.total_diff_iters / n_steps, 1),
        "avg_heat_it": round(sim.total_heat_iters / n_steps, 1),
    }
    if record_clamp and clamp_min_list:
        res["clamp_min_frac_mean"] = round(float(np.mean(clamp_min_list)), 4)
        res["clamp_max_frac_mean"] = round(float(np.mean(clamp_max_list)), 4)
    return res, sim


def run_c1_dt_tol_decoupled():
    dt_sweep = []
    for dt in (0.10, 0.25, 0.50, 1.00):
        r, _ = _run_case(dt=dt, t_end=300.0, pcg_tol=1e-8)
        r["dt_s"] = dt
        dt_sweep.append(r)

    tol_sweep = []
    for tol in (1e-4, 1e-6, 1e-8):
        r, _ = _run_case(dt=0.25, t_end=300.0, pcg_tol=tol)
        r["pcg_tol"] = tol
        tol_sweep.append(r)
    return {"dt_sweep_tol1e8": dt_sweep, "tol_sweep_dt025": tol_sweep}


def run_c2_hermes_thresholds():
    rows = []
    for rmin in (10.0, 25.0, 40.0, 60.0):
        r, _ = _run_case(
            dt=0.25, t_end=300.0,
            physics_kw={"threshold_mode": "hermes", "hermes_rho_min": rmin},
            record_clamp=True,
        )
        r["label"] = f"hermes_min{int(rmin)}"
        rows.append(r)
    for phi_th, lbl in [(25.0 / 917.0, "const_25kgm3"), (0.05, "const_46kgm3")]:
        r, _ = _run_case(
            dt=0.25, t_end=300.0,
            physics_kw={"threshold_mode": "constant", "interface_xy_threshold": phi_th, "interface_z_threshold": phi_th},
        )
        r["label"] = lbl
        rows.append(r)
    return rows


def run_c3_vapor_storage():
    out = {}
    for mode in ("apparent", "porous"):
        r, _ = _run_case(dt=0.25, t_end=300.0, physics_kw={"vapor_storage_mode": mode})
        out[mode] = r
    return out


def run_c4_boundary_sensitivity():
    rows = []
    for nuc in ("poisson", "center_dot"):
        for bc_mode in ("compensated", "compensated_local", "series"):
            r, _ = _run_case(
                lx_mm=2.0, ly_mm=2.0, lz_mm=2.0, dx_um=25.0, dt=0.25, t_end=180.0,
                nucleation_mode=nuc, boundary_kw={"boundary_resistance_mode": bc_mode},
            )
            r["nucleation"] = nuc
            r["bc_mode"] = bc_mode
            rows.append(r)
    return rows


def run_c5_surface_area_scaling():
    rows = []
    for sa_mode, lc in [("legacy_cell", None), ("fixed_length", 20.0e-6)]:
        for dx_um in (40.0, 20.0):
            r, _ = _run_case(
                lx_mm=1.5, ly_mm=1.5, lz_mm=2.0, dx_um=dx_um, dt=0.25, t_end=300.0,
                physics_kw={"surface_area_model": sa_mode, "characteristic_length": lc},
            )
            r["surface_area_model"] = sa_mode
            r["dx_um"] = dx_um
            rows.append(r)
    return rows


def run_c6_angular_harmonics():
    """Free expansion of a single central nucleus (t=40 s, dt=0.25 s): extract R(theta) and 4-fold/6-fold harmonics."""
    rows = []
    for gt in ("cartesian", "hex_prism", "tri_prism"):
        r, sim = _run_case(
            lx_mm=3.0, ly_mm=3.0, lz_mm=1.0, dx_um=20.0, grid_type=gt,
            dt=0.25, t_end=40.0, nucleation_mode="center_dot",
        )
        cov = sim.backend.to_numpy(sim.backend.xp.any(sim.phi >= 0.02, axis=0))
        X2d, Y2d = sim.grid.get_xy_centers_2d()
        cx, cy = 0.5 * float(X2d.max()), 0.5 * float(Y2d.max())
        dx_c = (X2d - cx) * 1e3
        dy_c = (Y2d - cy) * 1e3
        rad = np.sqrt(dx_c**2 + dy_c**2)
        ang = np.arctan2(dy_c, dx_c)

        # Sample maximum radius across 72 angular sectors to construct R(theta)
        n_bins = 72
        edges = np.linspace(-np.pi, np.pi, n_bins + 1)
        r_theta = np.zeros(n_bins)
        for b in range(n_bins):
            m_b = cov & (ang >= edges[b]) & (ang < edges[b + 1])
            r_theta[b] = float(rad[m_b].max()) if np.any(m_b) else 0.0

        fft_c = np.fft.rfft(r_theta)
        c0 = max(abs(fft_c[0]), 1e-12)
        c3 = float(abs(fft_c[3]) / c0)
        c4 = float(abs(fft_c[4]) / c0)
        c6 = float(abs(fft_c[6]) / c0)
        r["grid_type"] = gt
        r["R_mean_mm"] = round(float(np.mean(r_theta)), 4)
        r["harmonic_c3"] = round(c3, 4)
        r["harmonic_c4"] = round(c4, 4)
        r["harmonic_c6"] = round(c6, 4)
        rows.append(r)
    return rows


def plot_phase_c(res: dict, fig_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.8), dpi=200)

    # (a) C1: Decoupled dt & tol errors vs dt=0.10s, tol=1e-8
    ax = axes[0, 0]
    ref = res["C1"]["dt_sweep_tol1e8"][0]
    dts = [r["dt_s"] for r in res["C1"]["dt_sweep_tol1e8"]]
    em = [abs(r["m_g_m2"] - ref["m_g_m2"]) / ref["m_g_m2"] * 100 for r in res["C1"]["dt_sweep_tol1e8"]]
    eh = [abs(r["h_avg_mm"] - ref["h_avg_mm"]) / ref["h_avg_mm"] * 100 for r in res["C1"]["dt_sweep_tol1e8"]]
    eq = [abs(r["q_w_W_m2"] - ref["q_w_W_m2"]) / ref["q_w_W_m2"] * 100 for r in res["C1"]["dt_sweep_tol1e8"]]
    ax.plot(dts, em, "o-", lw=2, label="Mass m (%)")
    ax.plot(dts, eh, "s--", lw=2, label="Thickness h_avg (%)")
    ax.plot(dts, eq, "^:", lw=2, label="Wall heat flux q_w (%)")
    ax.set_xlabel("Time step Δt (s) [fixed pcg_tol = 1e-8]")
    ax.set_ylabel("Relative deviation vs. Δt = 0.10 s (%)")
    ax.set_title("(a) C1: Pure Temporal Discretization Sensitivity", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # (b) C2: Hermes lower clamp sensitivity
    ax = axes[0, 1]
    c2 = res["C2"]
    labels = [r["label"] for r in c2]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, [r["h_avg_mm"] for r in c2], w, label="h_avg (mm)", color="#1f77b4")
    ax2 = ax.twinx()
    ax2.bar(x + w / 2, [r["m_g_m2"] for r in c2], w, label="m (g/m²)", color="#ff7f0e", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("h_avg (mm)", color="#1f77b4")
    ax2.set_ylabel("Frost mass m (g/m²)", color="#ff7f0e")
    ax.set_title("(b) C2: Front-Density Threshold Closure Sensitivity", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)

    # (c) C4: External boundary model sensitivity (poisson vs center_dot)
    ax = axes[1, 0]
    c4 = res["C4"]
    bcs = ["compensated", "compensated_local", "series"]
    x = np.arange(len(bcs))
    m_pois = [[r["m_g_m2"] for r in c4 if r["nucleation"] == "poisson" and r["bc_mode"] == b][0] for b in bcs]
    m_dot = [[r["m_g_m2"] for r in c4 if r["nucleation"] == "center_dot" and r["bc_mode"] == b][0] for b in bcs]
    ax.bar(x - 0.18, m_pois, 0.35, label="Multi-nuclei (N₀=4/mm²)", color="#2ca02c")
    ax.bar(x + 0.18, m_dot, 0.35, label="Single isolated seed", color="#9467bd")
    ax.set_xticks(x)
    ax.set_xticklabels(bcs, fontsize=9)
    ax.set_ylabel("Frost mass at t = 180 s (g/m²)")
    ax.set_title("(c) C4: Reduced-Order External Boundary Sensitivity", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    # (d) C6: Angular harmonics |c_n / c_0| across topologies
    ax = axes[1, 1]
    c6 = res["C6"]
    gts = [r["grid_type"] for r in c6]
    x = np.arange(len(gts))
    ax.bar(x - 0.25, [r["harmonic_c3"] for r in c6], 0.24, label="3-fold |c₃/c₀|")
    ax.bar(x, [r["harmonic_c4"] for r in c6], 0.24, label="4-fold |c₄/c₀|")
    ax.bar(x + 0.25, [r["harmonic_c6"] for r in c6], 0.24, label="6-fold |c₆/c₀|")
    ax.set_xticks(x)
    ax.set_xticklabels(gts, fontsize=9.5)
    ax.set_ylabel("Normalized angular harmonic |cₙ / c₀|")
    ax.set_title("(d) C6: Colony Contour Angular Harmonics (t = 40 s)", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.suptitle("FrostDescent Phase C: Discretization, Closure, Boundary, and Lattice-Symmetry Sensitivity",
                 fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    print("=== Running FrostDescent Phase C Sensitivity Suite (C1–C6) ===", flush=True)
    res = {}
    for name, fn in [
        ("C1", run_c1_dt_tol_decoupled),
        ("C2", run_c2_hermes_thresholds),
        ("C3", run_c3_vapor_storage),
        ("C4", run_c4_boundary_sensitivity),
        ("C5", run_c5_surface_area_scaling),
        ("C6", run_c6_angular_harmonics),
    ]:
        ts = time.perf_counter()
        res[name] = fn()
        print(f"  {name} finished in {time.perf_counter() - ts:.1f} s", flush=True)

    out_json = REPO_ROOT / "paper" / "cpc" / "results" / "phase_c_sensitivity.json"
    out_fig = REPO_ROOT / "paper" / "cpc" / "figures" / "fig_phase_c_sensitivity.png"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    plot_phase_c(res, out_fig)

    print(f"\n=== Phase C Complete ({time.perf_counter() - t0:.1f} s) ===", flush=True)
    print("  C1 dt sweep (m, q_w):", [(r["dt_s"], r["m_g_m2"], r["q_w_W_m2"]) for r in res["C1"]["dt_sweep_tol1e8"]])
    print("  C1 tol sweep (m, q_w):", [(r["pcg_tol"], r["m_g_m2"], r["q_w_W_m2"]) for r in res["C1"]["tol_sweep_dt025"]])
    print("  C2 clamp_min_frac (hermes_min25):", [r.get("clamp_min_frac_mean") for r in res["C2"] if r["label"] == "hermes_min25"])
    print("  C3 apparent vs porous:", res["C3"]["apparent"]["m_g_m2"], "vs", res["C3"]["porous"]["m_g_m2"])
    print("  C6 harmonics:", [(r["grid_type"], r["harmonic_c3"], r["harmonic_c4"], r["harmonic_c6"]) for r in res["C6"]])


if __name__ == "__main__":
    main()
