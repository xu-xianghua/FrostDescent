#!/usr/bin/env python3
"""
benchmarks/verification/run_v10_v11.py
Supplemental CPC verification benchmarks (V10 and V11):
  - V10: 3D variable-coefficient diffusion MMS (-div(Gamma grad u) = f) on cartesian and hex_prism
         across 3 mesh levels with fixed outer cell centers (interior L1/L2/Linf + CPU/GPU parity)
  - V11: 1D planar moving-front benchmark (40 / 20 / 10 um x legacy_cell / fixed_length with proportional dt)

Outputs:
  - paper/cpc/results/verification_v10_v11.json
  - paper/cpc/figures/fig_verification_v10_v11.png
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
    PrismaticGrid,
    SimulationConfig,
    SolverConfig,
    get_backend,
)
from frostdescent.linalg.pcg import MatrixFreePCGSolver
from frostdescent.operators import build_face_conductances


def _mms_exact(X, Y, Z, L):
    """u = sin(pi x/L) sin(pi y/L) sin(pi z/L), Gamma = 1 + 0.5 x/L + 0.3 y/L + 0.2 z/L."""
    kx = np.pi / L
    sx, cx = np.sin(kx * X), np.cos(kx * X)
    sy, cy = np.sin(kx * Y), np.cos(kx * Y)
    sz, cz = np.sin(kx * Z), np.cos(kx * Z)
    u = sx * sy * sz
    gam = 1.0 + 0.5 * (X / L) + 0.3 * (Y / L) + 0.2 * (Z / L)
    ux = kx * cx * sy * sz
    uy = kx * sx * cy * sz
    uz = kx * sx * sy * cz
    f = 3.0 * (kx ** 2) * gam * u - (0.5 / L * ux + 0.3 / L * uy + 0.2 / L * uz)
    return u, gam, f


def run_v10_mms_3d():
    """V10: 3D variable-coefficient diffusion MMS convergence (cartesian & hex_prism, exact outer cell centers)."""
    L = 1.0e-3
    out = {}

    for gt in ("cartesian", "hex_prism"):
        rows = []
        for dx_um in (125.0, 62.5, 31.25):
            be = get_backend("gpu")
            gcfg = GridConfig.from_domain_mm(1.0, 1.0, 1.0, dx_um=dx_um, grid_type=gt)
            grid = PrismaticGrid(gcfg.nx, gcfg.ny, gcfg.nz, gcfg.dx, gcfg.dy, gcfg.dz, gt, be)
            X, Y, Z = grid.get_cell_centers()
            u_ex, gam_np, f_np = _mms_exact(X, Y, Z, L)

            gam_dev = be.asarray(gam_np)
            Kx, Ky, Kz, Kdiag, diag_s = build_face_conductances(gam_dev, grid, be)
            diag = diag_s.copy()
            rhs = be.asarray(f_np * grid.vol)

            # Fix outer boundary cell centers to exact analytical values to isolate interior variable-coeff operator accuracy
            bnd = np.zeros(grid.shape, dtype=bool)
            bnd[0, :, :] = True
            bnd[-1, :, :] = True
            bnd[:, 0, :] = True
            bnd[:, -1, :] = True
            bnd[:, :, 0] = True
            bnd[:, :, -1] = True

            # Exact SPD-preserving Dirichlet elimination (avoids penalty ill-conditioning):
            # 1) Move a_ij * u_ex_j across boundary-touching faces to interior RHS and zero those faces;
            # 2) Set boundary cells to diag=1, rhs=u_ex.
            bnd_dev = be.asarray(bnd, dtype=bool)
            u_ex_dev = be.asarray(u_ex)
            xp = be.xp

            def _elim_pair(K, s1, s2):
                if K is None:
                    return None
                b1, b2 = bnd_dev[s1], bnd_dev[s2]
                # Shift boundary coupling to interior RHS
                rhs[s1] += xp.where((~b1) & b2, K * u_ex_dev[s2], 0.0)
                rhs[s2] += xp.where((~b2) & b1, K * u_ex_dev[s1], 0.0)
                return xp.where(b1 | b2, 0.0, K)

            Kx = _elim_pair(Kx, (slice(None), slice(None), slice(None, -1)), (slice(None), slice(None), slice(1, None)))
            Ky = _elim_pair(Ky, (slice(None), slice(None, -1), slice(None)), (slice(None), slice(1, None), slice(None)))
            Kz = _elim_pair(Kz, (slice(None, -1), slice(None), slice(None)), (slice(1, None), slice(None), slice(None)))
            if Kdiag is not None:
                Kdiag_new = Kdiag.copy()
                b1 = bnd_dev[:, 0:-1:2, 1:]
                b2 = bnd_dev[:, 1::2, :-1]
                kd_e = Kdiag[:, 0::2, :]
                rhs[:, 0:-1:2, 1:] += xp.where((~b1) & b2, kd_e * u_ex_dev[:, 1::2, :-1], 0.0)
                rhs[:, 1::2, :-1] += xp.where((~b2) & b1, kd_e * u_ex_dev[:, 0:-1:2, 1:], 0.0)
                Kdiag_new[:, 0::2, :] = xp.where(b1 | b2, 0.0, kd_e)
                if grid.ny > 2:
                    b1o = bnd_dev[:, 1:-1:2, :-1]
                    b2o = bnd_dev[:, 2::2, 1:]
                    kd_o = Kdiag[:, 1::2, :]
                    rhs[:, 1:-1:2, :-1] += xp.where((~b1o) & b2o, kd_o * u_ex_dev[:, 2::2, 1:], 0.0)
                    rhs[:, 2::2, 1:] += xp.where((~b2o) & b1o, kd_o * u_ex_dev[:, 1:-1:2, :-1], 0.0)
                    Kdiag_new[:, 1::2, :] = xp.where(b1o | b2o, 0.0, kd_o)
                Kdiag = Kdiag_new

            diag = xp.where(bnd_dev, 1.0, diag)
            rhs = xp.where(bnd_dev, u_ex_dev, rhs)

            pcg = MatrixFreePCGSolver(grid, be, tol=1e-13, max_iter=3000, check_every=5, use_fused_kernels=True)
            u_num_dev, iters, rel_res = pcg.solve(xp.zeros_like(rhs), rhs, diag, Kx, Ky, Kz, Kdiag=Kdiag)
            u_num = be.to_numpy(u_num_dev)

            interior = ~bnd
            err = np.abs(u_num[interior] - u_ex[interior])
            ref = np.abs(u_ex[interior])
            l1 = float(np.mean(err) / np.mean(ref))
            l2 = float(np.linalg.norm(err) / np.linalg.norm(ref))
            linf = float(np.max(err) / np.max(ref))

            # Verify CPU vs. GPU MMS parity on the coarsest mesh
            cpu_gpu_diff = None
            if dx_um == 125.0:
                be_c = get_backend("cpu")
                grid_c = PrismaticGrid(gcfg.nx, gcfg.ny, gcfg.nz, gcfg.dx, gcfg.dy, gcfg.dz, gt, be_c)
                pcg_c = MatrixFreePCGSolver(grid_c, be_c, tol=1e-13, max_iter=3000, check_every=5)
                u_cpu, _, _ = pcg_c.solve(
                    np.zeros_like(u_ex), be.to_numpy(rhs), be.to_numpy(diag),
                    be.to_numpy(Kx), be.to_numpy(Ky), be.to_numpy(Kz),
                    Kdiag=be.to_numpy(Kdiag) if Kdiag is not None else None,
                )
                cpu_gpu_diff = float(np.linalg.norm(u_num - u_cpu) / np.linalg.norm(u_cpu))

            rows.append({
                "dx_um": dx_um, "n_cells": grid.n_total,
                "rel_l1": l1, "rel_l2": l2, "rel_linf": linf,
                "iters": iters, "rel_res": rel_res,
                "cpu_gpu_rel_l2": cpu_gpu_diff,
            })

        orders_l2 = [float(np.log(rows[i]["rel_l2"] / rows[i + 1]["rel_l2"]) / np.log(2.0)) for i in range(len(rows) - 1)]
        orders_l1 = [float(np.log(rows[i]["rel_l1"] / rows[i + 1]["rel_l1"]) / np.log(2.0)) for i in range(len(rows) - 1)]
        out[gt] = {"rows": rows, "orders_l2": orders_l2, "orders_l1": orders_l1}
    return out


def run_v11_planar_front():
    """V11: 1D planar frost front coupled refinement test (40 / 20 / 10 um x legacy_cell / fixed_length)."""
    # Constant front threshold phi_th = 0.05 with linear k/D to test planar front scaling across grids and a_iv closures
    rows = []
    t_end = 120.0
    for sa_mode, lc in [("legacy_cell", None), ("fixed_length", 20.0e-6)]:
        for dx_um, dt in [(40.0, 0.20), (20.0, 0.10), (10.0, 0.05)]:
            nz = int(round(1.6e-3 / (dx_um * 1e-6)))
            dx = dx_um * 1e-6
            cfg = SimulationConfig(
                grid=GridConfig(nx=2, ny=2, nz=nz, dx=dx, dy=dx, dz=dx, grid_type="cartesian"),
                physics=PhysicsConfig(
                    thermal_conductivity_mode="vrh",
                    diffusion_model="bruggeman",
                    threshold_mode="constant",
                    interface_xy_threshold=0.05,
                    interface_z_threshold=0.05,
                    surface_area_model=sa_mode,
                    characteristic_length=lc,
                    accommodation_coeff=0.05,
                ),
                boundary=BoundaryConfig(T_wall=258.15, T_amb=278.15, rh_amb=0.75, h_conv=25.0, boundary_resistance_mode="compensated"),
                solver=SolverConfig(backend="gpu", pcg_tol=1e-9, pcg_check_every=5, exact_active_set=True),
            )
            sim = FrostSimulation(cfg)
            # Matched initial ice mass: phi = 0.10 across bottom 0.04 mm (identical initial mass for 40/20/10 um)
            n_seed_z = max(1, int(round(40.0 / dx_um)))
            phi0 = np.zeros(sim.grid.shape, dtype=np.float64)
            phi0[:n_seed_z, :, :] = 0.10
            sim.set_initial_phi(phi0)

            n_steps = int(round(t_end / dt))
            for _ in range(n_steps):
                sim.step(dt)

            m = sim.compute_metrics()
            mb = sim.mass_balance_error()
            phi_h, _, _ = sim.get_fields_host()
            phi_z = np.mean(phi_h, axis=(1, 2))
            # Interpolate continuous front height (phi=0.02) and active-band thickness
            active_cells = int(np.sum((phi_z > 1e-6) & (phi_z < 0.05)))
            rows.append({
                "surface_area_model": sa_mode,
                "dx_um": dx_um,
                "dt_s": dt,
                "h_avg_mm": round(m["mean_thickness_mm"], 4),
                "m_g_m2": round(m["mass_per_area_kg_m2"] * 1000.0, 3),
                "rho_eff_kg_m3": round(m["mean_frost_density_kg_m3"], 2),
                "q_w_W_m2": round(m["q_wall_W_m2"], 2),
                "active_band_um": round(active_cells * dx_um, 1),
                "mass_rel_err": mb["rel_err"],
            })
    return {"rows": rows}


def plot_v10_v11(v10: dict, v11: dict, fig_path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)

    # (a) V10 3D Variable-Coeff MMS
    for gt, mk, col in [("cartesian", "o-", "#1f77b4"), ("hex_prism", "s--", "#d62728")]:
        rs = v10[gt]["rows"]
        dxs = [r["dx_um"] for r in rs]
        l2s = [r["rel_l2"] for r in rs]
        ax1.loglog(dxs, l2s, mk, color=col, lw=2.0, ms=6, label=f"{gt} (orders={[round(o,2) for o in v10[gt]['orders_l2']]})")
    xs = np.array([31.25, 125.0])
    ax1.loglog(xs, 2.5e-2 * (xs / 125.0) ** 2, "k:", alpha=0.6, label="Slope 2 (O(h²))")
    ax1.set_xlabel("Nominal grid spacing Δx (μm)")
    ax1.set_ylabel("Volume-weighted relative L₂ error")
    ax1.set_title("(a) V10: 3D Variable-Coefficient Diffusion MMS", fontweight="bold")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=8.5)

    # (b) V11 1D Planar Front Space-Time Study
    for sa, mk, col in [("legacy_cell", "o-", "#1f77b4"), ("fixed_length", "s--", "#ff7f0e")]:
        rs = [r for r in v11["rows"] if r["surface_area_model"] == sa]
        ax2.plot([r["dx_um"] for r in rs], [r["h_avg_mm"] for r in rs], mk, color=col, lw=2.0, ms=6, label=f"h_avg ({sa})")
    ax2b = ax2.twinx()
    for sa, mk, col in [("legacy_cell", "^:", "#2ca02c"), ("fixed_length", "d:", "#9467bd")]:
        rs = [r for r in v11["rows"] if r["surface_area_model"] == sa]
        ax2b.plot([r["dx_um"] for r in rs], [r["m_g_m2"] for r in rs], mk, color=col, lw=1.8, ms=5.5, label=f"mass m ({sa})")
    ax2.invert_xaxis()
    ax2.set_xlabel("Grid spacing Δx (μm) [Δt scaled proportionally]")
    ax2.set_ylabel("Planar frost thickness h_avg (mm)")
    ax2b.set_ylabel("Accumulated frost mass m (g/m²)")
    ax2.set_title("(b) V11: 1D Planar Front Scale Dependence (t = 120 s)", fontweight="bold")
    ax2.grid(True, alpha=0.3)
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2b.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, fontsize=8.0, loc="center left")

    fig.suptitle("FrostDescent Supplemental Verification: 3D Variable-Coefficient MMS (V10) & 1D Planar Front (V11)",
                 fontsize=12.0, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    print("=== Running V10 (3D MMS) & V11 (1D Planar Front) ===", flush=True)
    v10 = run_v10_mms_3d()
    v11 = run_v11_planar_front()
    out = {"V10_mms_3d": v10, "V11_planar_front": v11}

    res_path = REPO_ROOT / "paper" / "cpc" / "results" / "verification_v10_v11.json"
    fig_path = REPO_ROOT / "paper" / "cpc" / "figures" / "fig_verification_v10_v11.png"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    plot_v10_v11(v10, v11, fig_path)

    print(f"=== V10 & V11 Complete ({time.perf_counter() - t0:.1f} s) ===", flush=True)
    for gt in ("cartesian", "hex_prism"):
        print(f"  V10 {gt:9s} L2 orders: {[round(x, 3) for x in v10[gt]['orders_l2']]}, CPU-GPU: {v10[gt]['rows'][0]['cpu_gpu_rel_l2']:.2e}")
    for r in v11["rows"]:
        print(f"  V11 {r['surface_area_model']:12s} dx={r['dx_um']:4.0f}um dt={r['dt_s']:.2f}s | h={r['h_avg_mm']:.4f}mm, m={r['m_g_m2']:.2f}g/m², rho={r['rho_eff_kg_m3']:.1f}, mass_err={r['mass_rel_err']:.2e}")


if __name__ == "__main__":
    main()
