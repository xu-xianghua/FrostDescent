#!/usr/bin/env python3
"""
benchmarks/verification/run_v12_v13.py
Verification benchmarks V12, V13, and V05 stiff-ODE asymptotics for FrostDescent:
  - V12: Production headspace boundary-compensation verification across the Robin/Dirichlet
         branch switch: (a) algebraic total heat/vapor resistance check and (b) full 1D steady
         composite frost-layer + compensated-headspace FVM solve via MatrixFreePCGSolver.
  - V13: 3D latent-heat damping energy budget, 4-level time-step sweep (dt = 0.50, 0.25, 0.125,
         0.0625 s on 300 s ice-saturation porous-storage frost growth), and frozen-porosity
         omitted mass residual.
  - V05_asymptotics: 0D adiabatic stiff-ODE check confirming the O(1) C_num plateau for
         dt >> tau_kin and O(dt) convergence once dt <= tau_kin.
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
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from scipy.integrate import solve_ivp

from frostdescent.backend import get_backend
from frostdescent.config import (
    BoundaryConfig,
    GridConfig,
    PhysicsConfig,
    SimulationConfig,
    SolverConfig,
)
from frostdescent.grid import PrismaticGrid
from frostdescent.linalg.pcg import MatrixFreePCGSolver
from frostdescent.operators import build_face_conductances
from frostdescent.physics.boundary import (
    chilton_colburn_h_mass,
    compute_headspace_state,
    compute_top_heat_params,
    compute_top_vapor_params,
)
from frostdescent.physics.conductivity import compute_k_eff
from frostdescent.physics.kinetics import R_VAPOR, rho_v_sat_scalar
from frostdescent.simulation import FrostSimulation


def run_v12_headspace_compensation():
    """V12: Algebraic resistance check + full 1D steady composite FVM flux check across branch switch."""
    be = get_backend("cpu")
    p = PhysicsConfig()
    h_conv = 25.0
    h_mass = chilton_colburn_h_mass(h_conv, p.k_gas, p.rho_gas, p.cp_gas, p.D_v)
    dz = 20e-6

    # (a) Algebraic discrete resistance check
    alg_rows = []
    for n_gap in (20, 40, 50, 52, 53, 55, 56, 70, 100):
        lz = n_gap * dz
        g = PrismaticGrid(nx=2, ny=2, nz=n_gap, dx=dz, dy=dz, dz=dz, grid_type="cartesian", backend=be)
        phi = np.zeros(g.shape, dtype=np.float64)
        l_gap, hs_mask = compute_headspace_state(phi, "compensated", g, be)

        k_cell = np.full(g.shape, p.k_gas, dtype=np.float64)
        k_cell, K_top_h = compute_top_heat_params(
            k_cell, l_gap, hs_mask, "compensated", "convection", h_conv, p.k_gas, g, be
        )
        _, _, Kz_h, _, _ = build_face_conductances(k_cell, g, be)
        R_tot_h_area = (1.0 / (g.gz_bnd * k_cell[0, 0, 0]) + (float(np.sum(1.0 / Kz_h[:, 0, 0])) if n_gap > 1 else 0.0) + 1.0 / float(K_top_h[0, 0])) * g.az
        R_target_h = 1.0 / h_conv
        rel_err_h = abs(R_tot_h_area - R_target_h) / R_target_h

        D_cell = np.full(g.shape, p.D_v, dtype=np.float64)
        D_cell, K_top_d = compute_top_vapor_params(
            D_cell, l_gap, hs_mask, "compensated", "robin", h_mass, p.D_v, g, be
        )
        _, _, Kz_d, _, _ = build_face_conductances(D_cell, g, be)
        R_tot_d_area = (1.0 / (g.gz_bnd * D_cell[0, 0, 0]) + (float(np.sum(1.0 / Kz_d[:, 0, 0])) if n_gap > 1 else 0.0) + 1.0 / float(K_top_d[0, 0])) * g.az
        R_target_d = 1.0 / h_mass
        rel_err_d = abs(R_tot_d_area - R_target_d) / R_target_d

        alg_rows.append({
            "n_gap": n_gap,
            "l_gap_mm": round(lz * 1e3, 3),
            "heat_branch": "elevated_k_dirichlet" if (lz / p.k_gas >= R_target_h) else "adjusted_robin",
            "rel_err_h": rel_err_h,
            "vapor_branch": "elevated_D_dirichlet" if (lz / p.D_v >= R_target_d) else "adjusted_robin",
            "rel_err_d": rel_err_d,
        })

    # (b) Full 1D steady composite FVM solve (10 frost cells at phi=0.15 + compensated headspace)
    n_frost = 10
    phi_f = 0.15
    k_frost_eff = float(compute_k_eff(np.array([phi_f]), p.thermal_conductivity_mode, p.k_frost, p.k_gas, p.rho_frost, np)[0])
    T_w, T_amb = 258.15, 278.15
    fvm_rows = []
    for n_gap in (20, 45, 52, 53, 55, 56, 80):
        nz = n_frost + n_gap
        g = PrismaticGrid(nx=2, ny=2, nz=nz, dx=dz, dy=dz, dz=dz, grid_type="cartesian", backend=be)
        phi = np.zeros(g.shape, dtype=np.float64)
        phi[:n_frost, :, :] = phi_f
        l_gap, hs_mask = compute_headspace_state(phi, "compensated", g, be)

        k_cell = compute_k_eff(phi, p.thermal_conductivity_mode, p.k_frost, p.k_gas, p.rho_frost, np)
        k_cell, K_top_h = compute_top_heat_params(
            k_cell, l_gap, hs_mask, "compensated", "convection", h_conv, p.k_gas, g, be
        )
        Kx, Ky, Kz, Kdiag, diag = build_face_conductances(k_cell, g, be)
        K_bot = g.gz_bnd * k_cell[0, :, :]
        diag[0, :, :] += K_bot
        diag[-1, :, :] += K_top_h
        rhs = np.zeros(g.shape, dtype=np.float64)
        rhs[0, :, :] += K_bot * T_w
        rhs[-1, :, :] += K_top_h * T_amb
        pcg = MatrixFreePCGSolver(g, be, tol=1e-13, max_iter=5000, check_every=5, use_fused_kernels=False)
        T_sol, iters, _ = pcg.solve(np.full(g.shape, 0.5 * (T_w + T_amb)), rhs, diag, Kx, Ky, Kz, Kdiag=Kdiag)

        q_bot = float(np.mean(K_bot * (T_sol[0, :, :] - T_w)) / g.az)
        q_top = float(np.mean(K_top_h * (T_amb - T_sol[-1, :, :])) / g.az)
        q_exact = (T_amb - T_w) / ((n_frost * dz) / k_frost_eff + 1.0 / h_conv)
        fvm_rows.append({
            "n_gap": n_gap,
            "l_gap_mm": round(n_gap * dz * 1e3, 3),
            "branch": "elevated_k_dirichlet" if (n_gap * dz / p.k_gas >= 1.0 / h_conv) else "adjusted_robin",
            "q_bot_W_m2": round(q_bot, 6),
            "q_exact_W_m2": round(q_exact, 6),
            "rel_err_q_bot": abs(q_bot - q_exact) / q_exact,
            "rel_err_q_bot_vs_top": abs(q_bot - q_top) / q_exact,
            "pcg_iters": iters,
        })

    return {
        "algebraic_resistance": {
            "h_conv": h_conv,
            "h_mass": round(h_mass, 6),
            "max_rel_err_h": max(r["rel_err_h"] for r in alg_rows),
            "max_rel_err_d": max(r["rel_err_d"] for r in alg_rows),
            "rows": alg_rows,
        },
        "composite_1d_fvm": {
            "n_frost": n_frost,
            "phi_frost": phi_f,
            "k_frost_eff": round(k_frost_eff, 6),
            "max_rel_err_q": max(r["rel_err_q_bot"] for r in fvm_rows),
            "rows": fvm_rows,
        },
    }


def run_v13_damping_and_porosity_dt_sweep():
    """V13: 4-level dt sweep on 300 s 3D ice-saturation porous-storage case."""
    rows = []
    for dt in (0.50, 0.25, 0.125, 0.0625):
        t0 = time.perf_counter()
        cfg = SimulationConfig(
            grid=GridConfig.from_domain_mm(1.5, 1.5, 2.0, 25.0, "hex_prism"),
            physics=PhysicsConfig(saturation_mode="ice", vapor_storage_mode="porous"),
            boundary=BoundaryConfig(T_wall=258.15, T_amb=278.15, rh_amb=0.75, h_conv=25.0),
            solver=SolverConfig(backend="gpu", pcg_tol=1e-7, enable_latent_damping=True),
        )
        sim = FrostSimulation(cfg)
        sim.seed_from_run_config()
        n_steps = int(round(300.0 / dt))
        for _ in range(n_steps):
            sim.step(dt, record_diagnostics=True)
        met = sim.compute_metrics()
        m_info = sim.mass_balance_error()
        xp = sim.backend.xp
        fmask = sim.phi >= 0.02
        T_tip_max_C = float(xp.max(sim.T[fmask]).item()) - 273.15 if bool(xp.any(fmask).item()) else -15.0
        eta_signed = abs(sim.cum_damping_energy_J) / max(sim.cum_latent_abs_J, 1e-30)
        eta_abs = sim.cum_damping_abs_J / max(sim.cum_latent_abs_J, 1e-30)
        por_frac = abs(sim.cum_porosity_omitted_kg) / max(m_info["total_water_kg"], 1e-30)
        rows.append({
            "dt_s": dt,
            "n_steps": n_steps,
            "wall_s": round(time.perf_counter() - t0, 2),
            "h_avg_mm": round(met["mean_thickness_mm"], 5),
            "m_g_m2": round(met["mass_per_area_kg_m2"] * 1e3, 4),
            "q_w_W_m2": round(met["q_wall_W_m2"], 2),
            "T_tip_max_C": round(T_tip_max_C, 3),
            "eta_damp_signed_pct": round(eta_signed * 100.0, 3),
            "eta_damp_abs_pct": round(eta_abs * 100.0, 3),
            "porosity_omitted_rel": por_frac,
            "mass_rel_err": m_info["rel_err"],
        })
        print(
            f"  dt={dt:6.4f}s ({rows[-1]['wall_s']:5.1f}s) | m={rows[-1]['m_g_m2']:.3f}, "
            f"h={rows[-1]['h_avg_mm']:.4f}, q_w={rows[-1]['q_w_W_m2']:.2f}, "
            f"T_max={rows[-1]['T_tip_max_C']:.2f} C, eta_damp={rows[-1]['eta_damp_signed_pct']:.2f}%, "
            f"por_omitted={por_frac:.2e}",
            flush=True,
        )

    ref = rows[-1]
    for r in rows:
        r["rel_err_m_vs_ref_pct"] = round((r["m_g_m2"] - ref["m_g_m2"]) / ref["m_g_m2"] * 100.0, 3)
        r["rel_err_h_vs_ref_pct"] = round((r["h_avg_mm"] - ref["h_avg_mm"]) / ref["h_avg_mm"] * 100.0, 3)
        r["rel_err_qw_vs_ref_pct"] = round((r["q_w_W_m2"] - ref["q_w_W_m2"]) / ref["q_w_W_m2"] * 100.0, 3)
    return rows


def run_v05_asymptotics():
    """V05 stiff-ODE asymptotic verification (dt >> tau_kin plateau vs. dt <= tau_kin O(dt))."""
    T0 = 258.15
    rho_sat0 = rho_v_sat_scalar(T0, mode="ice")
    rho_v0 = 3.0 * rho_sat0
    phi0 = 0.05
    rho_ice, cp_ice, rho_g, cp_g, L_sub = 917.0, 2100.0, 1.2, 1005.0, 2.83e6
    alpha = 0.05
    dx = 20.0e-6
    a_iv = 1.0 / dx
    c0 = alpha * np.sqrt(R_VAPOR * T0 / (2.0 * np.pi)) * a_iv
    tau_kin = 1.0 / c0

    def rhs_ode(t, y):
        rv, T, phi = y
        c = alpha * np.sqrt(R_VAPOR * T / (2.0 * np.pi)) * a_iv
        mdot = c * (rv - rho_v_sat_scalar(T, mode="ice"))
        rcp = phi * rho_ice * cp_ice + (1.0 - phi) * rho_g * cp_g
        return [-mdot, (mdot * L_sub) / rcp, mdot / rho_ice]

    t_end = 1e-3
    sol_ref = solve_ivp(rhs_ode, [0.0, t_end], [rho_v0, T0, phi0], method="Radau", rtol=1e-12, atol=1e-14)
    T_ref = float(sol_ref.y[1, -1])

    rows = []
    for dt in (1e-3, 1e-4, 1e-5, 2e-6, 5e-7):
        cfg = SimulationConfig(
            grid=GridConfig(nx=1, ny=1, nz=1, dx=dx, dy=dx, dz=dx, grid_type="cartesian"),
            physics=PhysicsConfig(accommodation_coeff=alpha, surface_area_model="legacy_cell", saturation_mode="ice"),
            boundary=BoundaryConfig(T_wall=T0, T_amb=T0, rh_amb=0.0, h_conv=0.0, h_mass=0.0, top_vapor_bc="robin", top_heat_bc="convection"),
            solver=SolverConfig(backend="cpu", pcg_tol=1e-13, pcg_check_every=1, enable_latent_damping=True),
        )
        cfg.physics.k_frost = 1e-12
        cfg.physics.k_gas = 1e-12
        sim = FrostSimulation(cfg)
        sim.T.fill(T0)
        sim.rho_v.fill(rho_v0)
        sim.set_initial_phi(np.full((1, 1, 1), phi0))
        n_st = int(round(t_end / dt))
        for _ in range(n_st):
            sim.step(dt, record_diagnostics=True)
        T_end = float(sim.T[0, 0, 0])
        rows.append({
            "dt_s": dt,
            "dt_over_tau": round(dt / tau_kin, 3),
            "T_err_K": abs(T_end - T_ref),
            "eta_damp_signed": abs(sim.cum_damping_energy_J) / max(sim.cum_latent_abs_J, 1e-30),
        })
    return {"tau_kin_s": tau_kin, "T_ref_K": T_ref, "rows": rows}


def main():
    t0 = time.perf_counter()
    print("=== V12: Production Headspace Boundary Compensation (Algebraic + 1D Composite FVM) ===", flush=True)
    v12 = run_v12_headspace_compensation()
    print(
        f"  alg max_rel_err_h={v12['algebraic_resistance']['max_rel_err_h']:.2e}, "
        f"max_rel_err_d={v12['algebraic_resistance']['max_rel_err_d']:.2e}, "
        f"1D FVM max_rel_err_q={v12['composite_1d_fvm']['max_rel_err_q']:.3e}",
        flush=True,
    )

    print("\n=== V13: 3D Latent-Heat Damping Energy Budget, 4-Level dt Sweep & Frozen Porosity ===", flush=True)
    v13 = run_v13_damping_and_porosity_dt_sweep()

    print("\n=== V05 Asymptotics: 0D Stiff ODE (dt >> tau_kin vs dt <= tau_kin) ===", flush=True)
    v05 = run_v05_asymptotics()
    print(f"  tau_kin={v05['tau_kin_s']:.2e} s, T_err(5e-7 s)={v05['rows'][-1]['T_err_K']:.2e} K", flush=True)

    out_path = REPO_ROOT / "paper" / "cpc" / "results" / "verification_v12_v13.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"V12_headspace_compensation": v12, "V13_damping_porosity_dt_sweep": v13, "V05_asymptotics": v05}, f, indent=2)
    print(f"\nSaved {out_path} ({time.perf_counter() - t0:.1f} s)")


if __name__ == "__main__":
    main()
