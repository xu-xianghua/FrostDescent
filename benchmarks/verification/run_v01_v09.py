#!/usr/bin/env python3
"""
benchmarks/verification/run_v01_v09.py
FrostDescent CPC numerical verification suite (V01-V09):
  - V01: Spatial convergence of 3D Cartesian Poisson and interior prismatic Laplacians (cartesian / hex_prism / tri_prism)
  - V02: Temporal 1st-order convergence on transient 1D diffusion Fourier mode
  - V03: 3-layer composite 1D steady conduction series resistance and interface flux continuity
  - V04: Closed-domain uniform linear deposition ODE exact solution and mass conservation
  - V05: Stiff coupled 0D desublimation-latent-heat ODE vs. SciPy Radau reference and latent damping
  - V06: Explicit CSR vs. matrix-free operator equivalence across all three grid types (CPU & GPU)
  - V07: Isolated-seed lateral front speed vs. dt and d_cc/dt step-cap diagnostics
  - V08: Long-time open- and closed-domain water mass conservation and physical boundedness
  - V09: CPU vs. GPU parity and bit-exact GPU checkpoint/restart verification

Outputs:
  - paper/cpc/results/verification_v01_v09.json
  - paper/cpc/figures/fig_verification_v01_v09.png
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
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
from scipy.integrate import solve_ivp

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
from frostdescent.linalg.csr import assemble_csr_matrix, solve_csr_pcg
from frostdescent.linalg.pcg import MatrixFreePCGSolver
from frostdescent.operators import apply_stencil_3d, build_face_conductances
from frostdescent.physics.kinetics import R_VAPOR, rho_v_sat_scalar


def run_v01_spatial_order():
    """V01: Discrete Laplacian convergence on smooth fields and 3D Cartesian Poisson solve convergence."""
    backend = get_backend("cpu")
    L = 1.0e-3
    results = {}

    # 1) Full 3D Cartesian Poisson BVP (Neumann x/y, Dirichlet z=0,L)
    cart_solve = []
    for n in (8, 16, 32):
        dx = L / n
        grid = PrismaticGrid(n, n, n, dx, dx, dx, "cartesian", backend)
        X, Y, Z = grid.get_cell_centers()
        kx, ky, kz = np.pi / L, np.pi / L, np.pi / L
        lam = kx**2 + ky**2 + kz**2
        u_ex = np.cos(kx * X) * np.cos(ky * Y) * np.sin(kz * Z)
        prop = np.ones(grid.shape, dtype=np.float64)
        Kx, Ky, Kz, Kdiag, diag_s = build_face_conductances(prop, grid, backend)
        diag = diag_s.copy()
        # Dirichlet z=0, z=L (u=0 on both boundaries)
        diag[0, :, :] += grid.gz_bnd
        diag[-1, :, :] += grid.gz_bnd
        rhs = (lam * u_ex) * grid.vol
        pcg = MatrixFreePCGSolver(grid, backend, tol=1e-13, max_iter=2000, check_every=1)
        u_num, iters, _ = pcg.solve(np.zeros_like(rhs), rhs, diag, Kx, Ky, Kz)
        err_l2 = float(np.linalg.norm(u_num - u_ex) / np.linalg.norm(u_ex))
        err_inf = float(np.max(np.abs(u_num - u_ex)))
        cart_solve.append({"n": n, "dx_m": dx, "rel_l2": err_l2, "linf": err_inf, "iters": iters})

    orders_cart = [
        float(np.log(cart_solve[i]["rel_l2"] / cart_solve[i + 1]["rel_l2"]) / np.log(2.0))
        for i in range(len(cart_solve) - 1)
    ]
    results["cartesian_3d_poisson_solve"] = {"rows": cart_solve, "orders_l2": orders_cart}

    # 2) Interior discrete Laplacian truncation-error orders across all three prismatic grids
    op_conv = {}
    for gt in ("cartesian", "hex_prism", "tri_prism"):
        rows = []
        for dx_um in (100.0, 50.0, 25.0):
            gcfg = GridConfig.from_domain_mm(2.0, 2.0, 0.4, dx_um=dx_um, grid_type=gt)
            grid = PrismaticGrid(gcfg.nx, gcfg.ny, gcfg.nz, gcfg.dx, gcfg.dy, gcfg.dz, gt, backend)
            X, Y, Z = grid.get_cell_centers()
            kx, ky = 2.0 * np.pi / 2.0e-3, 2.0 * np.pi / 2.0e-3
            u = np.sin(kx * X) * np.sin(ky * Y)
            lap_ex = -(kx**2 + ky**2) * u
            prop = np.ones(grid.shape, dtype=np.float64)
            Kx, Ky, Kz, Kdiag, diag_s = build_face_conductances(prop, grid, backend)
            # -(A u)/V == Laplacian(u) on interior cells
            lap_num = -apply_stencil_3d(u, diag_s, Kx, Ky, Kz, Kdiag=Kdiag) / grid.vol
            sl = (slice(1, -1), slice(2, -2), slice(2, -2))
            rel_l2 = float(np.linalg.norm(lap_num[sl] - lap_ex[sl]) / np.linalg.norm(lap_ex[sl]))
            rows.append({"dx_um": dx_um, "rel_l2": rel_l2})
        orders = [
            float(np.log(rows[i]["rel_l2"] / rows[i + 1]["rel_l2"]) / np.log(2.0))
            for i in range(len(rows) - 1)
        ]
        op_conv[gt] = {"rows": rows, "orders_l2": orders}
    results["operator_truncation_order"] = op_conv
    return results


def run_v02_temporal_order():
    """V02: Temporal convergence order on a fixed fine mesh (nz=64) 1D Fourier diffusion mode (expected 1.0)."""
    backend = get_backend("cpu")
    L = 1.0e-3
    D = 2.5e-5
    nz = 64
    dz = L / nz
    grid = PrismaticGrid(2, 2, nz, dz, dz, dz, "cartesian", backend)
    _, _, Z = grid.get_cell_centers()
    t_end = 0.008  # D*pi^2/L^2 * t_end ~= 1.97 (decay factor ~0.14)
    lam = D * (np.pi / L) ** 2
    u0 = np.sin(np.pi * Z / L)
    u_ex = u0 * np.exp(-lam * t_end)

    prop = np.full(grid.shape, D, dtype=np.float64)
    Kx, Ky, Kz, _, diag_s = build_face_conductances(prop, grid, backend)
    diag_s[0, :, :] += grid.gz_bnd * D
    diag_s[-1, :, :] += grid.gz_bnd * D
    pcg = MatrixFreePCGSolver(grid, backend, tol=1e-13, max_iter=2000, check_every=1)

    rows = []
    for n_steps in (4, 8, 16, 32):
        dt = t_end / n_steps
        u = u0.copy()
        diag = diag_s + grid.vol / dt
        for _ in range(n_steps):
            rhs = (grid.vol / dt) * u
            u, _, _ = pcg.solve(u, rhs, diag, Kx, Ky, Kz)
        err = float(np.linalg.norm(u - u_ex) / np.linalg.norm(u_ex))
        rows.append({"n_steps": n_steps, "dt_s": dt, "rel_l2": err})

    orders = [
        float(np.log(rows[i]["rel_l2"] / rows[i + 1]["rel_l2"]) / np.log(2.0))
        for i in range(len(rows) - 1)
    ]
    return {"rows": rows, "orders_l2": orders}


def run_v03_multilayer_conduction():
    """V03: 3-layer composite steady conduction verifying harmonic face conductances and flux continuity."""
    backend = get_backend("cpu")
    nz = 30
    dz = 50.0e-6
    grid = PrismaticGrid(2, 2, nz, dz, dz, dz, "cartesian", backend)
    k_vals = [0.026, 0.25, 2.2]
    k_cell = np.empty(grid.shape, dtype=np.float64)
    k_cell[0:10] = k_vals[0]
    k_cell[10:20] = k_vals[1]
    k_cell[20:30] = k_vals[2]

    T_bot, T_top = 258.15, 278.15
    L_layer = 10 * dz
    R_tot = sum(L_layer / k for k in k_vals)
    q_exact = (T_top - T_bot) / R_tot

    Kx, Ky, Kz, _, diag_s = build_face_conductances(k_cell, grid, backend)
    K_bot = grid.gz_bnd * k_cell[0]
    K_top = grid.gz_bnd * k_cell[-1]
    diag = diag_s.copy()
    diag[0] += K_bot
    diag[-1] += K_top
    rhs = np.zeros(grid.shape, dtype=np.float64)
    rhs[0] += K_bot * T_bot
    rhs[-1] += K_top * T_top

    pcg = MatrixFreePCGSolver(grid, backend, tol=1e-14, max_iter=2000, check_every=1)
    T_num, iters, _ = pcg.solve(np.full_like(rhs, 268.0), rhs, diag, Kx, Ky, Kz)
    q_bot = float(np.mean(k_cell[0] * (T_num[0] - T_bot) / (0.5 * dz)))
    q_top = float(np.mean(k_cell[-1] * (T_top - T_num[-1]) / (0.5 * dz)))
    # Verify internal interface fluxes
    q_if1 = float(np.mean(Kz[9] * (T_num[10] - T_num[9]) / grid.az))
    q_if2 = float(np.mean(Kz[19] * (T_num[20] - T_num[19]) / grid.az))
    max_q_err = max(abs(q - q_exact) / q_exact for q in (q_bot, q_top, q_if1, q_if2))
    return {
        "q_exact_W_m2": q_exact,
        "q_bot_W_m2": q_bot,
        "q_if1_W_m2": q_if1,
        "q_if2_W_m2": q_if2,
        "q_top_W_m2": q_top,
        "max_flux_rel_err": max_q_err,
        "iters": iters,
    }


def run_v04_closed_linear_deposition():
    """V04: Closed-domain isothermal linear deposition ODE vs. exact solution and mass conservation."""
    T0 = 260.0
    rho_sat = rho_v_sat_scalar(T0)
    rho_v0 = 1.8 * rho_sat
    dx = 50.0e-6
    cfg = SimulationConfig(
        grid=GridConfig(nx=4, ny=4, nz=4, dx=dx, dy=dx, dz=dx, grid_type="hex_prism"),
        physics=PhysicsConfig(
            phase_model="simple", kappa=2.0e-5, surface_area_model="legacy_cell",
            L_subl=0.0,  # Isothermal (L_subl=0) to match exact linear deposition ODE
        ),
        boundary=BoundaryConfig(T_wall=T0, T_amb=T0, rh_amb=0.0, h_conv=0.0, h_mass=0.0, top_vapor_bc="robin"),
        solver=SolverConfig(backend="cpu", pcg_tol=1e-14, pcg_check_every=1, enable_latent_damping=False),
    )
    sim = FrostSimulation(cfg)
    sim.T.fill(T0)
    sim.rho_v.fill(rho_v0)
    sim.set_initial_phi(np.full(sim.grid.shape, 0.10))

    c_rate = 2.0e-5 * sim.grid.area_to_vol
    dt = 0.05
    n_steps = 40
    for _ in range(n_steps):
        sim.step(dt)
    t_end = n_steps * dt
    rv_num = float(np.mean(sim.rho_v))
    rv_exact_cont = rho_sat + (rho_v0 - rho_sat) * np.exp(-c_rate * t_end)
    rv_exact_be = rho_sat + (rho_v0 - rho_sat) / ((1.0 + c_rate * dt) ** n_steps)
    mb = sim.mass_balance_error()
    return {
        "t_end_s": t_end,
        "rv_num": rv_num,
        "rv_exact_continuous": rv_exact_cont,
        "rv_exact_backward_euler": rv_exact_be,
        "rel_err_vs_be": abs(rv_num - rv_exact_be) / rv_exact_be,
        "rel_err_vs_cont": abs(rv_num - rv_exact_cont) / rv_exact_cont,
        "mass_rel_err": mb["rel_err"],
    }


def run_v05_stiff_latent_ode():
    """V05: Stiff coupled 0D desublimation-latent-heat ODE vs. SciPy Radau reference."""
    T0 = 258.15
    rho_sat0 = rho_v_sat_scalar(T0)
    rho_v0 = 3.0 * rho_sat0
    phi0 = 0.05
    rho_ice, cp_ice, rho_g, cp_g, L_sub = 917.0, 2100.0, 1.2, 1005.0, 2.83e6
    alpha = 0.05
    dx = 20.0e-6
    a_iv = 1.0 / dx

    def rhs_ode(t, y):
        rv, T, phi = y
        c = alpha * np.sqrt(R_VAPOR * T / (2.0 * np.pi)) * a_iv
        mdot = c * (rv - rho_v_sat_scalar(T))
        rcp = phi * rho_ice * cp_ice + (1.0 - phi) * rho_g * cp_g
        return [-mdot, (mdot * L_sub) / rcp, mdot / rho_ice]

    t_end = 1.0
    sol_ref = solve_ivp(rhs_ode, [0.0, t_end], [rho_v0, T0, phi0], method="Radau", rtol=1e-11, atol=1e-13)
    rv_ref, T_ref, phi_ref = [float(v) for v in sol_ref.y[:, -1]]

    # Compare enable_latent_damping=True vs. False on a closed 1x1x1 FrostSimulation cell
    rows = []
    for damping in (True, False):
        for dt in (0.5, 0.1, 0.01):
            cfg = SimulationConfig(
                grid=GridConfig(nx=1, ny=1, nz=1, dx=dx, dy=dx, dz=dx, grid_type="cartesian"),
                physics=PhysicsConfig(accommodation_coeff=alpha, surface_area_model="legacy_cell"),
                boundary=BoundaryConfig(T_wall=T0, T_amb=T0, rh_amb=0.0, h_conv=0.0, h_mass=0.0, top_vapor_bc="robin", top_heat_bc="convection"),
                solver=SolverConfig(backend="cpu", pcg_tol=1e-13, pcg_check_every=1, enable_latent_damping=damping),
            )
            # Remove bottom Dirichlet coupling to isolate an adiabatic 0D cell
            cfg.physics.k_frost = 1e-12
            cfg.physics.k_gas = 1e-12
            sim = FrostSimulation(cfg)
            sim.T.fill(T0)
            sim.rho_v.fill(rho_v0)
            sim.set_initial_phi(np.full((1, 1, 1), phi0))
            n_st = int(round(t_end / dt))
            T_max_seen = T0
            for _ in range(n_st):
                sim.step(dt)
                T_max_seen = max(T_max_seen, float(sim.T[0, 0, 0]))
            T_end = float(sim.T[0, 0, 0])
            phi_end = float(sim.phi[0, 0, 0])
            rows.append({
                "damping": damping, "dt_s": dt,
                "T_end_K": T_end, "T_max_K": T_max_seen, "T_err_K": abs(T_end - T_ref),
                "phi_err": abs(phi_end - phi_ref),
            })
    return {"ref_radau": {"rv": rv_ref, "T_K": T_ref, "phi": phi_ref}, "rows": rows}


def run_v06_csr_vs_matrix_free():
    """V06: Explicit CSR vs. matrix-free operator equivalence across all three grids (CPU & GPU)."""
    rng = np.random.default_rng(7)
    out = {}
    for be_name in ("cpu", "gpu"):
        be = get_backend(be_name)
        out[be_name] = {}
        for gt in ("cartesian", "hex_prism", "tri_prism"):
            grid = PrismaticGrid(9, 8, 6, 50e-6, 50e-6, 50e-6, gt, be)
            prop = be.asarray(rng.uniform(0.05, 2.0, size=grid.shape))
            Kx, Ky, Kz, Kdiag, diag_s = build_face_conductances(prop, grid, be)
            diag = diag_s + be.asarray(rng.uniform(0.1, 1.0, size=grid.shape))
            A = assemble_csr_matrix(diag, Kx, Ky, Kz, grid, be, Kdiag=Kdiag)
            x = be.asarray(rng.standard_normal(grid.shape))
            rhs = be.asarray(rng.standard_normal(grid.shape))
            pcg = MatrixFreePCGSolver(grid, be, tol=1e-12, max_iter=1000, check_every=1, use_fused_kernels=be.is_gpu)
            y_mf = be.xp.empty_like(x)
            pcg.apply_into(x, diag, Kx, Ky, Kz, y_mf, Kdiag=Kdiag)
            y_csr = A.dot(x.ravel()).reshape(grid.shape)
            rel_ax = float(np.linalg.norm(be.to_numpy(y_mf - y_csr)) / np.linalg.norm(be.to_numpy(y_csr)))
            sol_mf, it_mf, _ = pcg.solve(be.xp.zeros_like(rhs), rhs, diag, Kx, Ky, Kz, Kdiag=Kdiag)
            sol_csr, it_csr, _ = solve_csr_pcg(A, be.xp.zeros_like(rhs), rhs, diag, be, tol=1e-12, max_iter=1000, check_every=1)
            rel_sol = float(np.linalg.norm(be.to_numpy(sol_mf - sol_csr)) / np.linalg.norm(be.to_numpy(sol_csr)))
            out[be_name][gt] = {"rel_ax": rel_ax, "rel_sol": rel_sol, "it_mf": it_mf, "it_csr": it_csr}
    return out


def run_v07_front_speed_convergence():
    """V07: Isolated-seed lateral frost-wave speed vs. dt and d_cc/dt step-cap diagnostics (20 um hex_prism, GPU)."""
    rows = []
    L_mm, lz_mm, dx_um, t_end = 4.0, 1.0, 20.0, 40.0
    for dt in (1.0, 0.5, 0.25, 0.125):
        cfg = SimulationConfig(
            grid=GridConfig.from_domain_mm(L_mm, L_mm, lz_mm, dx_um=dx_um, grid_type="hex_prism"),
            solver=SolverConfig(backend="gpu", pcg_tol=1e-7, pcg_check_every=10),
        )
        sim = FrostSimulation(cfg)
        sim.seed_from_run_config()
        n_steps = int(round(t_end / dt))
        rec_20 = int(round(20.0 / dt))
        r20 = 0.0
        for step in range(1, n_steps + 1):
            sim.step(dt)
            if step in (rec_20, n_steps):
                cov = sim.backend.to_numpy(sim.backend.xp.any(sim.phi >= 0.02, axis=0))
                row_mid = cov[sim.grid.ny // 2]
                idx = np.where(row_mid)[0]
                rx_mm = (idx.max() + 0.5) * sim.grid.dx * 1e3 - 0.5 * L_mm if idx.size else 0.0
                if step == rec_20:
                    r20 = rx_mm
                else:
                    r40 = rx_mm
        m = sim.compute_metrics()
        v_20_40 = (r40 - r20) / 20.0 * 1000.0
        cap = sim.grid.dx / dt * 1e6
        rows.append({
            "dt_s": dt, "step_cap_um_s": round(cap, 2),
            "rx_20s_mm": round(r20, 4), "rx_40s_mm": round(r40, 4),
            "v_front_20_40_um_s": round(v_20_40, 2),
            "cov_40s_pct": round(m["coverage_pct"], 2),
            "m_40s_g_m2": round(m["mass_per_area_kg_m2"] * 1000.0, 3),
        })
    return {"rows": rows}


def run_v08_long_conservation():
    """V08: Open-domain (300 s) and closed-domain (60 s, exact_active_set) mass conservation and boundedness."""
    # Open domain 300 s (GPU)
    cfg_o = SimulationConfig(
        grid=GridConfig.from_domain_mm(1.0, 1.0, 1.5, dx_um=50.0, grid_type="hex_prism"),
        solver=SolverConfig(backend="gpu", pcg_tol=1e-8, pcg_check_every=10, check_finite=True),
    )
    sim_o = FrostSimulation(cfg_o)
    sim_o.seed_from_run_config()
    trace_open = []
    for k in range(1, 601):
        sim_o.step(0.5)
        if k % 100 == 0:
            mb = sim_o.mass_balance_error()
            phi_h, _, rv_h = sim_o.get_fields_host()
            trace_open.append({
                "t_s": k * 0.5, "mass_rel_err": mb["rel_err"],
                "phi_min": float(phi_h.min()), "phi_max": float(phi_h.max()),
                "rv_min": float(rv_h.min()),
            })

    # Closed domain 60 s (CPU, exact_active_set=True)
    cfg_c = SimulationConfig(
        grid=GridConfig(nx=8, ny=8, nz=8, dx=50e-6, dy=50e-6, dz=50e-6, grid_type="hex_prism"),
        boundary=BoundaryConfig(h_mass=0.0, top_vapor_bc="robin"),
        solver=SolverConfig(backend="cpu", pcg_tol=1e-12, pcg_check_every=1, exact_active_set=True, check_finite=True),
    )
    sim_c = FrostSimulation(cfg_c)
    sim_c.seed_from_run_config()
    for _ in range(120):
        sim_c.step(0.5)
    mb_c = sim_c.mass_balance_error()
    return {"open_300s_trace": trace_open, "closed_60s_rel_err": mb_c["rel_err"]}


def run_v09_cpu_gpu_and_restart():
    """V09: Full short-run CPU vs. GPU parity and GPU checkpoint/restart verification."""
    def _make(be):
        cfg = SimulationConfig(
            grid=GridConfig(nx=12, ny=12, nz=10, dx=50e-6, dy=50e-6, dz=50e-6, grid_type="hex_prism"),
            solver=SolverConfig(backend=be, pcg_tol=1e-11, pcg_check_every=1),
        )
        s = FrostSimulation(cfg)
        s.seed_from_run_config()
        return s

    s_cpu = _make("cpu")
    s_gpu = _make("gpu")
    for _ in range(20):
        s_cpu.step(0.5)
        s_gpu.step(0.5)
    p_c, T_c, r_c = s_cpu.get_fields_host()
    p_g, T_g, r_g = s_gpu.get_fields_host()

    # GPU checkpoint/restart
    s_g1 = _make("gpu")
    for _ in range(10):
        s_g1.step(0.5)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "gpu_ckpt.npz"
        s_g1.save_checkpoint(ckpt)
        s_g2 = _make("gpu")
        s_g2.load_checkpoint(ckpt)
        for _ in range(10):
            s_g2.step(0.5)
    p_r, T_r, r_r = s_g2.get_fields_host()

    return {
        "cpu_vs_gpu": {
            "rel_l2_phi": float(np.linalg.norm(p_g - p_c) / max(np.linalg.norm(p_c), 1e-30)),
            "rel_l2_T": float(np.linalg.norm(T_g - T_c) / np.linalg.norm(T_c)),
            "rel_l2_rho_v": float(np.linalg.norm(r_g - r_c) / np.linalg.norm(r_c)),
        },
        "gpu_checkpoint_restart": {
            "max_abs_phi": float(np.max(np.abs(p_r - p_g))),
            "max_abs_T": float(np.max(np.abs(T_r - T_g))),
            "max_abs_rho_v": float(np.max(np.abs(r_r - r_g))),
        },
    }


def plot_summary(res: dict, fig_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), dpi=200)

    # (a) V01 Spatial convergence
    ax = axes[0, 0]
    c_rows = res["V01"]["cartesian_3d_poisson_solve"]["rows"]
    ax.loglog([r["dx_m"] * 1e6 for r in c_rows], [r["rel_l2"] for r in c_rows], "ko-", lw=2, label="3D Poisson Solve (Cartesian)")
    for gt, mk in [("cartesian", "s--"), ("hex_prism", "^-"), ("tri_prism", "d:")]:
        rows = res["V01"]["operator_truncation_order"][gt]["rows"]
        ax.loglog([r["dx_um"] for r in rows], [r["rel_l2"] for r in rows], mk, lw=1.8, label=f"Operator ({gt})")
    xs = np.array([25.0, 100.0])
    ax.loglog(xs, 1.5e-2 * (xs / 100.0) ** 2, "k:", alpha=0.6, label="Slope 2 (O(h²))")
    ax.set_xlabel("Grid spacing Δx (μm)")
    ax.set_ylabel("Relative L₂ error")
    ax.set_title("(a) V01: Spatial Second-Order Convergence", fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    # (b) V02 Temporal convergence
    ax = axes[0, 1]
    t_rows = res["V02"]["rows"]
    dts = np.array([r["dt_s"] * 1e3 for r in t_rows])
    errs = np.array([r["rel_l2"] for r in t_rows])
    ax.loglog(dts, errs, "o-", color="#1f77b4", lw=2, label="Backward Euler (nz=64)")
    ax.loglog(dts, errs[0] * (dts / dts[0]), "k:", alpha=0.6, label="Slope 1 (O(Δt))")
    ax.set_xlabel("Time step Δt (ms)")
    ax.set_ylabel("Relative L₂ error")
    ax.set_title("(b) V02: Temporal First-Order Convergence", fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.5)

    # (c) V07 Front propagation speed vs dt & d_cc/dt cap
    ax = axes[1, 0]
    f_rows = res["V07"]["rows"]
    dt_f = [r["dt_s"] for r in f_rows]
    ax.plot(dt_f, [r["v_front_20_40_um_s"] for r in f_rows], "o-", color="#d62728", lw=2.2, ms=6, label="Measured v_front (20–40 s)")
    ax.plot(dt_f, [r["step_cap_um_s"] for r in f_rows], "s--", color="#7f7f7f", lw=1.6, label="Numerical cap d_cc / Δt")
    ax.set_xscale("log")
    ax.set_xlabel("Time step Δt (s)")
    ax.set_ylabel("Lateral front speed (μm/s)")
    ax.set_title("(c) V07: Front Speed vs. Step-Cap Limit (20 μm hex_prism)", fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.5)

    # (d) V08 Open-domain water mass balance residual over 300 s
    ax = axes[1, 1]
    o_rows = res["V08"]["open_300s_trace"]
    ax.semilogy([r["t_s"] for r in o_rows], [max(r["mass_rel_err"], 1e-16) for r in o_rows], "o-", color="#2ca02c", lw=2, label="Open-domain mass residual")
    ax.axhline(res["V08"]["closed_60s_rel_err"], color="#9467bd", ls="--", lw=1.8, label=f"Closed-domain 60s ({res['V08']['closed_60s_rel_err']:.1e})")
    ax.set_xlabel("Physical time t (s)")
    ax.set_ylabel("Relative mass balance error")
    ax.set_title("(d) V08: Global Water Mass Conservation", fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.suptitle("FrostDescent Code & Solution Verification Suite (V01–V09)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    print("=== Running FrostDescent CPC Verification Suite (V01–V09) ===", flush=True)
    res = {}
    for name, fn in [
        ("V01", run_v01_spatial_order),
        ("V02", run_v02_temporal_order),
        ("V03", run_v03_multilayer_conduction),
        ("V04", run_v04_closed_linear_deposition),
        ("V05", run_v05_stiff_latent_ode),
        ("V06", run_v06_csr_vs_matrix_free),
        ("V07", run_v07_front_speed_convergence),
        ("V08", run_v08_long_conservation),
        ("V09", run_v09_cpu_gpu_and_restart),
    ]:
        ts = time.perf_counter()
        res[name] = fn()
        print(f"  {name} finished in {time.perf_counter() - ts:.2f} s", flush=True)

    out_json = REPO_ROOT / "paper" / "cpc" / "results" / "verification_v01_v09.json"
    out_fig = REPO_ROOT / "paper" / "cpc" / "figures" / "fig_verification_v01_v09.png"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    plot_summary(res, out_fig)

    print(f"\n=== V01–V09 Complete ({time.perf_counter() - t0:.1f} s) ===", flush=True)
    print(f"  V01 Cartesian Poisson orders: {[round(x, 3) for x in res['V01']['cartesian_3d_poisson_solve']['orders_l2']]}")
    for gt in ("cartesian", "hex_prism", "tri_prism"):
        print(f"  V01 Operator order ({gt:9s}): {[round(x, 3) for x in res['V01']['operator_truncation_order'][gt]['orders_l2']]}")
    print(f"  V02 Temporal orders         : {[round(x, 3) for x in res['V02']['orders_l2']]}")
    print(f"  V03 Multilayer max flux err : {res['V03']['max_flux_rel_err']:.2e}")
    print(f"  V04 Linear dep err vs BE    : {res['V04']['rel_err_vs_be']:.2e} (mass_err={res['V04']['mass_rel_err']:.2e})")
    print(f"  V06 Max CSR-MF Ax err (GPU) : {max(v['rel_ax'] for v in res['V06']['gpu'].values()):.2e}")
    print(f"  V07 Front speed (20-40s)    : {[(r['dt_s'], r['v_front_20_40_um_s'], r['step_cap_um_s']) for r in res['V07']['rows']]}")
    print(f"  V08 Open 300s / Closed 60s  : {res['V08']['open_300s_trace'][-1]['mass_rel_err']:.2e} / {res['V08']['closed_60s_rel_err']:.2e}")
    print(f"  V09 CPU-GPU phi / Restart   : {res['V09']['cpu_vs_gpu']['rel_l2_phi']:.2e} / {res['V09']['gpu_checkpoint_restart']['max_abs_phi']:.2e}")


if __name__ == "__main__":
    main()
