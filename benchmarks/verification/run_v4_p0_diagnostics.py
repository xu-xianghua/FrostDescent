#!/usr/bin/env python3
"""
benchmarks/verification/run_v4_p0_diagnostics.py
Targeted P0 numerical diagnostics for the FrostDescent CPC manuscript:
  - D1 (P0-05): Production headspace boundary-compensation resistance & branch-switch continuity check
                (directly calling compute_headspace_state, compute_top_vapor_params, compute_top_heat_params)
  - D2 (P0-03): Latent-heat damping energy budget (eta_damp, signed & absolute) and frozen-porosity
                omitted mass term on a representative 3D frost-growth production run (dt=0.25 s, 0.50 s)
  - D3 (P0-03): V05 stiff 0D ODE asymptotic verification across dt in [0.5, 1e-6] s demonstrating
                the O(1) C_num plateau for dt >> c^{-1} and O(dt) convergence for dt <= c^{-1}
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")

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
from frostdescent.operators import build_face_conductances
from frostdescent.physics.boundary import (
    chilton_colburn_h_mass,
    compute_headspace_state,
    compute_top_heat_params,
    compute_top_vapor_params,
)
from frostdescent.physics.kinetics import R_VAPOR, rho_v_sat_scalar
from frostdescent.simulation import FrostSimulation


def run_d1_boundary_compensation_check():
    """D1: Verify total discrete headspace resistance across Robin/Dirichlet branch switch."""
    be = get_backend("cpu")
    p = PhysicsConfig()
    h_conv = 25.0
    h_mass = chilton_colburn_h_mass(h_conv, p.k_gas, p.rho_gas, p.cp_gas, p.D_v)
    dz = 20e-6
    # Thermal switch occurs at l_gap = k_gas / h_conv = 0.026 / 25 = 1.04 mm (52 cells)
    # Vapor switch occurs at l_gap = D_v / h_mass ~ 2.5e-5 / 0.0228 ~ 1.10 mm (55 cells)
    rows = []
    for n_gap in (20, 40, 50, 52, 53, 55, 56, 70, 100):
        lz = n_gap * dz
        g = PrismaticGrid(nx=2, ny=2, nz=n_gap, dx=dz, dy=dz, dz=dz, grid_type="cartesian", backend=be)
        phi = np.zeros(g.shape, dtype=np.float64)
        l_gap, hs_mask = compute_headspace_state(phi, "compensated", g, be)

        # Heat resistance check: solve steady 1D conduction with T_bot=258.15, T_amb=278.15
        k_cell = np.full(g.shape, p.k_gas, dtype=np.float64)
        k_cell, K_top_h = compute_top_heat_params(
            k_cell, l_gap, hs_mask, "compensated", "convection", h_conv, p.k_gas, g, be
        )
        # Series discrete resistance from z=0 (bottom face of cell 0) to ambient:
        # 1/(gz_bnd * k[0]) + sum_{k=0..nz-2} 1/Kz[k] + 1/K_top_h
        _, _, Kz_h, _, _ = build_face_conductances(k_cell, g, be)
        R_bot = 1.0 / (g.gz_bnd * k_cell[0, 0, 0])
        R_int = float(np.sum(1.0 / Kz_h[:, 0, 0])) if n_gap > 1 else 0.0
        R_top = 1.0 / float(K_top_h[0, 0])
        R_tot_h_area = (R_bot + R_int + R_top) * g.az  # (m^2 K / W)
        R_target_h = 1.0 / h_conv
        rel_err_h = abs(R_tot_h_area - R_target_h) / R_target_h

        # Vapor resistance check
        D_cell = np.full(g.shape, p.D_v, dtype=np.float64)
        D_cell, K_top_d = compute_top_vapor_params(
            D_cell, l_gap, hs_mask, "compensated", "robin", h_mass, p.D_v, g, be
        )
        _, _, Kz_d, _, _ = build_face_conductances(D_cell, g, be)
        Rd_bot = 1.0 / (g.gz_bnd * D_cell[0, 0, 0])
        Rd_int = float(np.sum(1.0 / Kz_d[:, 0, 0])) if n_gap > 1 else 0.0
        Rd_top = 1.0 / float(K_top_d[0, 0])
        R_tot_d_area = (Rd_bot + Rd_int + Rd_top) * g.az  # (s / m)
        R_target_d = 1.0 / h_mass
        rel_err_d = abs(R_tot_d_area - R_target_d) / R_target_d

        rows.append({
            "n_gap": n_gap,
            "l_gap_mm": round(lz * 1e3, 3),
            "heat_branch": "elevated_k_dirichlet" if (lz / p.k_gas >= R_target_h) else "adjusted_robin",
            "R_tot_h_m2K_W": round(R_tot_h_area, 8),
            "R_target_h": round(R_target_h, 8),
            "rel_err_h": rel_err_h,
            "vapor_branch": "elevated_D_dirichlet" if (lz / p.D_v >= R_target_d) else "adjusted_robin",
            "rel_err_d": rel_err_d,
        })
    return {
        "h_conv": h_conv,
        "h_mass": round(h_mass, 6),
        "max_rel_err_h": max(r["rel_err_h"] for r in rows),
        "max_rel_err_d": max(r["rel_err_d"] for r in rows),
        "rows": rows,
    }


def run_d2_production_damping_and_porosity():
    """D2: Quantify latent-heat damping energy ratio eta_damp and frozen-porosity omitted mass on 3D frost growth."""
    rows = []
    for dt in (0.50, 0.25):
        for sat_mode in ("ice",):
            cfg = SimulationConfig(
                grid=GridConfig.from_domain_mm(1.5, 1.5, 2.0, 25.0, "hex_prism"),
                physics=PhysicsConfig(saturation_mode=sat_mode, vapor_storage_mode="porous"),
                boundary=BoundaryConfig(T_wall=258.15, T_amb=278.15, rh_amb=0.75, h_conv=25.0),
                solver=SolverConfig(backend="gpu", pcg_tol=1e-7, enable_latent_damping=True),
            )
            sim = FrostSimulation(cfg)
            sim.seed_from_run_config()
            n_steps = int(round(300.0 / dt))
            for _ in range(n_steps):
                sim.step(dt, record_diagnostics=True)
            m_info = sim.mass_balance_error()
            met = sim.compute_metrics()
            eta_signed = abs(sim.cum_damping_energy_J) / max(sim.cum_latent_abs_J, 1e-30)
            eta_abs = sim.cum_damping_abs_J / max(sim.cum_latent_abs_J, 1e-30)
            por_frac = abs(sim.cum_porosity_omitted_kg) / max(m_info["total_water_kg"], 1e-30)
            rows.append({
                "dt_s": dt,
                "saturation_mode": sat_mode,
                "t_end_s": 300.0,
                "h_avg_mm": round(met["mean_thickness_mm"], 4),
                "m_g_m2": round(met["mass_per_area_kg_m2"] * 1e3, 3),
                "q_w_W_m2": round(met["q_wall_W_m2"], 2),
                "cum_latent_J": sim.cum_latent_energy_J,
                "cum_damping_signed_J": sim.cum_damping_energy_J,
                "cum_damping_abs_J": sim.cum_damping_abs_J,
                "eta_damp_signed": eta_signed,
                "eta_damp_abs": eta_abs,
                "cum_porosity_omitted_kg": sim.cum_porosity_omitted_kg,
                "porosity_omitted_rel": por_frac,
                "mass_rel_err": m_info["rel_err"],
            })
    return rows


def run_d3_v05_asymptotics():
    """D3: Verify V05 0D adiabatic ODE plateau (dt >> c^-1) vs. O(dt) convergence (dt <= c^-1)."""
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

    t_end = 1e-3  # 1 ms >> tau_kin (2.9e-6 s), reaches full equilibrium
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
    print("=== D1: Production Headspace Boundary-Compensation Resistance Check ===")
    d1 = run_d1_boundary_compensation_check()
    print(json.dumps(d1, indent=2))

    print("\n=== D2: 3D Production Latent-Heat Damping Energy & Frozen-Porosity Budget ===")
    d2 = run_d2_production_damping_and_porosity()
    print(json.dumps(d2, indent=2))

    print("\n=== D3: V05 0D Adiabatic Asymptotic Verification (dt >> tau_kin vs dt <= tau_kin) ===")
    d3 = run_d3_v05_asymptotics()
    print(json.dumps(d3, indent=2))

    out_path = REPO_ROOT / "paper" / "cpc" / "results" / "verification_v4_p0_diagnostics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"D1_boundary": d1, "D2_damping_porosity": d2, "D3_v05_asymptotics": d3}, f, indent=2)
    print(f"\nSaved {out_path} ({time.perf_counter() - t0:.1f} s)")


if __name__ == "__main__":
    main()
