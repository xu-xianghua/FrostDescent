#!/usr/bin/env python3
"""
benchmarks/verification/run_v3_supplemental.py
Round-3 CPC review targeted small-domain verification & benchmark suite:
  1. V10b: 3D variable-coefficient MMS through the ACTUAL production boundary assembly
           (cold-wall half-cell Dirichlet at z=0, zero-flux lateral walls, top Robin at z=Lz),
           reporting both bulk field L2 error and cold-wall heat-flux q_w error.
  2. C7:   Water-Magnus vs. Ice-saturation interfacial vapor pressure closure (saturation_mode='water' vs 'ice')
           on Lee & Ro (2002) dry-growth benchmarks (T_w = -15 °C and -20 °C, T_a = +5 °C, RH = 56%).
  3. B_dev: 0.57M-cell device-side pre-allocated CSR update + cuSPARSE PCG benchmark
           (separating GPU value-update time from cuSPARSE solve time) vs. B_host, C, and D.

Output:
  - paper/cpc/results/verification_v3_supplemental.json
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import cupy as cp
import cupyx.scipy.sparse as cpsp
import numpy as np

from frostdescent import (
    BoundaryConfig,
    FrostSimulation,
    GridConfig,
    PhysicsConfig,
    SimulationConfig,
    SolverConfig,
)
from frostdescent.backend import get_backend
from frostdescent.grid import PrismaticGrid
from frostdescent.linalg.pcg import MatrixFreePCGSolver
from frostdescent.operators import build_face_conductances
from cases.cold_wall_3d import ColdWall3DConfig, build_initial_phi


# =====================================================================
# 1. V10b: Production-Boundary 3D Variable-Coefficient MMS
# =====================================================================
def run_v10b_production_boundary_mms() -> Dict:
    """3D variable-coefficient MMS exercising production boundary paths:
    - z = 0:   half-cell Dirichlet u(x,y,0) = 1.0  (K_bot = k_0 * A_z / (0.5 * dz))
    - lateral: zero-flux adiabatic walls (du/dn = 0)
    - z = Lz:  production Robin BC k*du/dz + h_top*(u - T_amb(x,y)) = 0
               with K_top = h_top * A_z / (1 + 0.5 * h_top * dz / k_top)
    """
    Lx, Ly, Lz = 1.0, 1.0, 1.0
    h_top = 5.0
    out = {}

    for grid_type in ("cartesian", "hex_prism"):
        rows = []
        for n in (16, 32, 64):
            dz = Lz / n
            be = get_backend("gpu")
            if grid_type == "cartesian":
                g = PrismaticGrid(nx=n, ny=n, nz=n, dx=Lx / n, dy=Ly / n, dz=dz, grid_type="cartesian", backend=be)
                xs = (np.arange(g.nx) + 0.5) * g.dx
                ys = (np.arange(g.ny) + 0.5) * g.dy
                X = np.broadcast_to(xs[None, None, :], g.shape)
                Y = np.broadcast_to(ys[None, :, None], g.shape)
                Lx_eff, Ly_eff = Lx, Ly
            else:
                d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
                dy_row = 0.5 * np.sqrt(3.0) * d_cc
                nx = max(8, int(round(Lx / d_cc)))
                ny = max(8, int(round(Ly / dy_row)))
                if ny % 2 == 1:
                    ny += 1
                g = PrismaticGrid(nx=nx, ny=ny, nz=n, dx=d_cc, dy=dy_row, dz=dz, grid_type="hex_prism", backend=be)
                Lx_eff = nx * d_cc
                Ly_eff = ny * dy_row
                xs_base = (np.arange(g.nx) + 0.5) * d_cc
                ys_base = (np.arange(g.ny) + 0.5) * dy_row
                X = np.broadcast_to(xs_base[None, None, :], g.shape).copy()
                X[:, 1::2, :] += 0.5 * d_cc
                Y = np.broadcast_to(ys_base[None, :, None], g.shape)

            zs = (np.arange(g.nz) + 0.5) * dz
            Z = np.broadcast_to(zs[:, None, None], g.shape)

            # For cartesian: full 3D x,y,z cos*cos*sin + z^2 (exact zero-flux on planar walls)
            # For hex_prism: also evaluate full 3D cos*cos*sin + z^2 (note odd-r x-walls are staggered by +-0.25*d_cc)
            ax = np.pi / Lx_eff
            ay = np.pi / Ly_eff
            az = 0.5 * np.pi / Lz

            cx, sx = np.cos(ax * X), np.sin(ax * X)
            cy, sy = np.cos(ay * Y), np.sin(ay * Y)
            sz, cz = np.sin(az * Z), np.cos(az * Z)
            sz2 = np.sin(np.pi * Z / Lz)
            cz2 = np.cos(np.pi * Z / Lz)

            u_ex = 1.0 + 0.5 * cx * cy * sz + 0.4 * (Z / Lz) ** 2
            ux = -0.5 * ax * sx * cy * sz
            uy = -0.5 * ay * cx * sy * sz
            uz = 0.5 * az * cx * cy * cz + 0.8 * Z / (Lz ** 2)
            uxx = -0.5 * (ax ** 2) * cx * cy * sz
            uyy = -0.5 * (ay ** 2) * cx * cy * sz
            uzz = -0.5 * (az ** 2) * cx * cy * sz + 0.8 / (Lz ** 2)

            k = 1.0 + 0.3 * cx * cy + 0.2 * sz2
            kx = -0.3 * ax * sx * cy
            ky = -0.3 * ay * cx * sy
            kz = 0.2 * (np.pi / Lz) * cz2

            # Manufactured volumetric source f = -div(k grad u_ex)
            f_vol = -(kx * ux + ky * uy + kz * uz + k * (uxx + uyy + uzz))

            # Exact top boundary Robin ambient T_amb(x,y) at z = Lz
            X2 = X[0]
            Y2 = Y[0]
            cx2, cy2 = np.cos(ax * X2), np.cos(ay * Y2)
            u_top_ex = 1.0 + 0.5 * cx2 * cy2 * 1.0 + 0.4
            uz_top_ex = 0.8 / Lz  # cos(pi/2) = 0
            k_top_ex = 1.0 + 0.3 * cx2 * cy2  # sin(pi) = 0
            T_amb_top = u_top_ex + (k_top_ex / h_top) * uz_top_ex

            # Exact cold-wall area-averaged heat flux at z = 0: q_w = <k(x,y,0) * uz(x,y,0)>
            k_bot_ex = 1.0 + 0.3 * cx2 * cy2
            uz_bot_ex = 0.5 * az * cx2 * cy2
            q_w_ex = float(np.mean(k_bot_ex * uz_bot_ex))

            # Assemble using ACTUAL production operators & boundary conductances on GPU
            xp = be.xp
            k_dev = be.asarray(k)
            Kx, Ky, Kz, Kdiag, diag_spatial = build_face_conductances(k_dev, g, be)
            diag = diag_spatial.copy()
            rhs = be.asarray(f_vol * g.vol)

            # Bottom cold wall z=0: half-cell Dirichlet u_w = 1.0
            K_bot = k_dev[0] * (g.az / (0.5 * g.dz))
            diag[0] += K_bot
            rhs[0] += K_bot * 1.0

            # Top wall z=Lz: production Robin BC
            K_top = (h_top * g.az) / (1.0 + 0.5 * h_top * g.dz / xp.maximum(k_dev[-1], 1e-30))
            diag[-1] += K_top
            rhs[-1] += K_top * be.asarray(T_amb_top)

            pcg = MatrixFreePCGSolver(g, be, tol=1e-12, max_iter=6000, check_every=5, use_fused_kernels=True)
            u_num_dev, iters, _ = pcg.solve(xp.ones_like(rhs), rhs, diag, Kx, Ky, Kz, Kdiag=Kdiag)
            u_num = be.to_numpy(u_num_dev)

            err = u_num - u_ex
            l2_rel = float(np.linalg.norm(err) / np.linalg.norm(u_ex))
            # Production cold-wall heat flux q_w = <k_0 * (u_0 - u_w) / (0.5 * dz)>
            q_w_num = float(np.mean(k[0] * (u_num[0] - 1.0) / (0.5 * g.dz)))
            qw_rel_err = abs(q_w_num - q_w_ex) / max(abs(q_w_ex), 1e-30)

            rows.append({
                "n_z": n,
                "shape": list(g.shape),
                "h_char": float(g.dz),
                "pcg_iters": int(iters),
                "bulk_L2_rel": l2_rel,
                "q_w_num": q_w_num,
                "q_w_ex": q_w_ex,
                "q_w_rel_err": float(qw_rel_err),
            })

        # Compute observed orders
        for i in range(1, len(rows)):
            r = rows[i - 1]["h_char"] / rows[i]["h_char"]
            rows[i]["order_bulk_L2"] = float(np.log(rows[i - 1]["bulk_L2_rel"] / rows[i]["bulk_L2_rel"]) / np.log(r))
            rows[i]["order_q_w"] = float(np.log(rows[i - 1]["q_w_rel_err"] / rows[i]["q_w_rel_err"]) / np.log(r))
        out[grid_type] = rows
    return out


# =====================================================================
# 2. C7: Water-Magnus vs. Ice-Saturation Closure on Lee & Ro (2002)
# =====================================================================
def calc_vertical_mixed_hconv(T_amb_C: float, T_wall_C: float, v_m_s: float, L_m: float) -> float:
    T_film = 0.5 * (T_amb_C + T_wall_C) + 273.15
    nu = 1.35e-5 * ((T_film / 273.15) ** 1.7)
    k_air = 0.0242 * ((T_film / 273.15) ** 0.85)
    Pr = 0.715
    Re = v_m_s * L_m / nu
    Nu_f = 0.664 * (Re ** 0.5) * (Pr ** (1.0 / 3.0))
    beta = 1.0 / T_film
    Gr = 9.81 * beta * abs(T_amb_C - T_wall_C) * (L_m ** 3) / (nu ** 2)
    Nu_n = 0.59 * ((Gr * Pr) ** 0.25)
    Nu_mix = ((Nu_f ** 3) + (Nu_n ** 3)) ** (1.0 / 3.0)
    return float(Nu_mix * k_air / L_m)


def run_c7_ice_vs_water_saturation() -> Dict:
    exp_path = REPO_ROOT / "paper/data/external_experiments.csv"
    if not exp_path.exists():
        exp_path = REPO_ROOT / "reproducibility/data/external_experiments.csv"
    exp_rows = []
    with exp_path.open("r", encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            if "LeeRo2002" in r["source"]:
                exp_rows.append({
                    "T_wall_C": float(r["T_wall_C"]),
                    "t_s": float(r["t_s"]),
                    "h_mm": float(r["h_mm"]) if r["h_mm"] else None,
                    "rho_kg_m3": float(r["rho_kg_m3"]) if r["rho_kg_m3"] else None,
                })

    results = []
    for T_wall_C in (-15.0, -20.0):
        h_conv = calc_vertical_mixed_hconv(5.0, T_wall_C, 0.35, 0.082)
        for sat_mode in ("water", "ice"):
            lx_mm, ly_mm, lz_mm, dx_um = 1.50, 1.50, 3.0, 20.0
            dz = dx_um * 1e-6
            d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
            dy_row = 0.5 * np.sqrt(3.0) * d_cc
            nx = int(round((lx_mm * 1e-3) / d_cc))
            ny = int(round((ly_mm * 1e-3) / dy_row))
            nz = int(round((lz_mm * 1e-3) / dz))

            cw_cfg = ColdWall3DConfig(
                grid_type="hex_prism", lx_mm=lx_mm, ly_mm=ly_mm, lz_mm=lz_mm, dx_um=dx_um,
                T_wall_C=T_wall_C, T_amb_C=5.0, rh_amb=0.56, h_conv=h_conv,
                nuclei_grid_n=3, threshold_mode="hermes", thermal_conductivity_mode="vrh",
            )
            cfg = SimulationConfig(
                grid=GridConfig(nx=nx, ny=ny, nz=nz, dx=d_cc, dy=dy_row, dz=dz, grid_type="hex_prism"),
                physics=PhysicsConfig(
                    thermal_conductivity_mode="vrh",
                    diffusion_model="bruggeman",
                    threshold_mode="hermes",
                    saturation_mode=sat_mode,
                ),
                boundary=BoundaryConfig(
                    T_wall=T_wall_C + 273.15,
                    T_amb=5.0 + 273.15,
                    rh_amb=0.56,
                    h_conv=h_conv,
                    boundary_resistance_mode="compensated",
                ),
                solver=SolverConfig(backend="gpu", pcg_tol=1e-6, use_fused_kernels=True),
            )
            sim = FrostSimulation(cfg)
            X_c, Y_c, Z_c = sim.grid.get_cell_centers()
            phi0 = build_initial_phi(cw_cfg, nx, ny, nz, d_cc, centers_xyz_m=(X_c, Y_c, Z_c))
            sim.set_initial_phi(phi0)

            dt = 0.50
            n_steps = int(round(6000.0 / dt))
            ts, hs, rhos = [0.0], [0.0], [0.0]
            t0 = time.perf_counter()
            for step in range(1, n_steps + 1):
                sim.step(dt)
                if step % 60 == 0:  # every 30 s
                    st = sim.compute_metrics()
                    ts.append(step * dt)
                    hs.append(st["mean_thickness_mm"])
                    rhos.append(st["mean_frost_density_kg_m3"])
            st_end = sim.compute_metrics()
            wall_s = time.perf_counter() - t0

            ts_arr, hs_arr, rhos_arr = np.array(ts), np.array(hs), np.array(rhos)
            # Strictly filter experimental points within the simulated time range [0, 6000 s]
            t_max_sim = float(ts_arr[-1])
            pts_h = [p for p in exp_rows if abs(p["T_wall_C"] - T_wall_C) < 0.1 and p["h_mm"] is not None and p["t_s"] <= t_max_sim]
            pts_r = [p for p in exp_rows if abs(p["T_wall_C"] - T_wall_C) < 0.1 and p["rho_kg_m3"] is not None and p["t_s"] <= t_max_sim]

            h_err_signed = [(float(np.interp(p["t_s"], ts_arr, hs_arr)) - p["h_mm"]) / p["h_mm"] * 100.0 for p in pts_h]
            r_err_signed = [(float(np.interp(p["t_s"], ts_arr, rhos_arr)) - p["rho_kg_m3"]) / p["rho_kg_m3"] * 100.0 for p in pts_r]

            results.append({
                "T_wall_C": T_wall_C,
                "saturation_mode": sat_mode,
                "h_conv_W_m2K": round(h_conv, 3),
                "wall_s": round(wall_s, 2),
                "h_avg_end_mm": round(st_end["mean_thickness_mm"], 4),
                "rho_eff_end_kg_m3": round(st_end["mean_frost_density_kg_m3"], 2),
                "m_end_g_m2": round(st_end["mass_per_area_kg_m2"] * 1000.0, 2),
                "q_w_end_W_m2": round(st_end["q_wall_W_m2"], 2),
                "n_exp_h": len(pts_h),
                "t_window_h_s": [min(p["t_s"] for p in pts_h), max(p["t_s"] for p in pts_h)],
                "MAPE_h_pct": round(float(np.mean(np.abs(h_err_signed))), 2),
                "bias_h_pct": round(float(np.mean(h_err_signed)), 2),
                "n_exp_rho": len(pts_r),
                "t_window_rho_s": [min(p["t_s"] for p in pts_r), max(p["t_s"] for p in pts_r)],
                "MAPE_rho_pct": round(float(np.mean(np.abs(r_err_signed))), 2),
                "bias_rho_pct": round(float(np.mean(r_err_signed)), 2),
            })
    return {"lee_ro_2002_saturation_comparison": results}


# =====================================================================
# 3. B_dev: 0.57M Device-Side Pre-Allocated CSR Update vs B_host / C / D
# =====================================================================
def build_hex_csr_pattern_and_scatter(grid: PrismaticGrid):
    """Build CSR sparsity structure ONCE on host and transfer (indptr, indices, map) to GPU.
    Every nonzero entry in csr.data is gathered directly from a concatenated GPU array
    [diag, -Ke, -Kn_same, -Kn_diag, -Kz] via a single GPU gather `data = flat_vals[gather_idx]`.
    """
    nz, ny, nx = grid.nz, grid.ny, grid.nx
    N = nz * ny * nx
    idx = np.arange(N, dtype=np.int32).reshape(nz, ny, nx)

    # Offsets into concatenated [diag (N), -Ke, -Kn_same, -Kn_diag, -Kz]
    n_diag = N
    n_ke = nz * ny * (nx - 1)
    n_kns = nz * (ny - 1) * nx
    n_knd = nz * (ny - 1) * (nx - 1)
    n_kz = (nz - 1) * ny * nx

    off_ke = n_diag
    off_kns = off_ke + n_ke
    off_knd = off_kns + n_kns
    off_kz = off_knd + n_knd

    rows_l, cols_l, src_l = [], [], []
    # Diagonal
    rows_l.append(idx.ravel())
    cols_l.append(idx.ravel())
    src_l.append(np.arange(N, dtype=np.int32))

    # Ke: (k, j, i) <-> (k, j, i+1)
    ke_src = off_ke + np.arange(n_ke, dtype=np.int32)
    r_e, c_e = idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel()
    rows_l.extend([r_e, c_e])
    cols_l.extend([c_e, r_e])
    src_l.extend([ke_src, ke_src])

    # Kn_same: (k, j, i) <-> (k, j+1, i)
    kns_src = off_kns + np.arange(n_kns, dtype=np.int32)
    r_ns, c_ns = idx[:, :-1, :].ravel(), idx[:, 1:, :].ravel()
    rows_l.extend([r_ns, c_ns])
    cols_l.extend([c_ns, r_ns])
    src_l.extend([kns_src, kns_src])

    # Kn_diag: even j -> (j, i+1)<->(j+1, i); odd j -> (j, i)<->(j+1, i+1)
    knd_grid = (off_knd + np.arange(n_knd, dtype=np.int32)).reshape(nz, ny - 1, nx - 1)
    j_even = np.arange(0, ny - 1, 2)
    j_odd = np.arange(1, ny - 1, 2)
    if len(j_even) > 0:
        r_ev, c_ev = idx[:, j_even, 1:].ravel(), idx[:, j_even + 1, :-1].ravel()
        s_ev = knd_grid[:, j_even, :].ravel()
        rows_l.extend([r_ev, c_ev])
        cols_l.extend([c_ev, r_ev])
        src_l.extend([s_ev, s_ev])
    if len(j_odd) > 0:
        r_od, c_od = idx[:, j_odd, :-1].ravel(), idx[:, j_odd + 1, 1:].ravel()
        s_od = knd_grid[:, j_odd, :].ravel()
        rows_l.extend([r_od, c_od])
        cols_l.extend([c_od, r_od])
        src_l.extend([s_od, s_od])

    # Kz: (k, j, i) <-> (k+1, j, i)
    kz_src = off_kz + np.arange(n_kz, dtype=np.int32)
    r_z, c_z = idx[:-1, :, :].ravel(), idx[1:, :, :].ravel()
    rows_l.extend([r_z, c_z])
    cols_l.extend([c_z, r_z])
    src_l.extend([kz_src, kz_src])

    rows = np.concatenate(rows_l)
    cols = np.concatenate(cols_l)
    srcs = np.concatenate(src_l)

    # Sort by (row, col) to form canonical CSR directly
    order = np.lexsort((cols, rows))
    rows_s = rows[order]
    cols_s = cols[order]
    srcs_s = srcs[order]
    indptr = np.zeros(N + 1, dtype=np.int32)
    np.add.at(indptr[1:], rows_s, 1)
    np.cumsum(indptr, out=indptr)

    return cp.asarray(indptr), cp.asarray(cols_s), cp.asarray(srcs_s), N


def solve_gpu_csr_pcg_device(A_csr, diag_1d, rhs_1d, x0_1d, tol=1e-6, max_iter=3000, check_every=10):
    x = x0_1d.copy()
    r = rhs_1d - A_csr.dot(x)
    rhs_norm = float(cp.linalg.norm(rhs_1d).item())
    tol_abs = tol * max(rhs_norm, 1e-30)
    if float(cp.linalg.norm(r).item()) <= tol_abs:
        return x, 0
    inv_diag = 1.0 / cp.maximum(diag_1d, 1e-30)
    z = inv_diag * r
    p = z.copy()
    rz_old = float(cp.dot(r, z).item())
    for it in range(1, max_iter + 1):
        Ap = A_csr.dot(p)
        pAp = float(cp.dot(p, Ap).item())
        if abs(pAp) < 1e-30:
            break
        alpha = rz_old / pAp
        x += alpha * p
        r -= alpha * Ap
        if it % check_every == 0 or it == max_iter:
            if float(cp.linalg.norm(r).item()) <= tol_abs:
                return x, it
        z = inv_diag * r
        rz_new = float(cp.dot(r, z).item())
        beta = rz_new / max(rz_old, 1e-30)
        p = z + beta * p
        rz_old = rz_new
    return x, max_iter


def run_b_dev_csr_benchmark() -> Dict:
    """0.57M-cell benchmark comparing device-side pre-allocated CSR update + cuSPARSE PCG
    against B_host (host-assembled CSR) and D (fused CUDA matrix-free)."""
    # Exact 0.57M geometry from Phase D: 1.5x1.5x2.0 mm @ 20 um hex_prism? Wait: check exact shape of 567,000!
    # 567,000 = 100 * 81 * 70 (nz=100, ny=81, nx=70)
    dz = 20e-6
    d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
    dy_row = 0.5 * np.sqrt(3.0) * d_cc
    gcfg = GridConfig(nx=70, ny=81, nz=100, dx=d_cc, dy=dy_row, dz=dz, grid_type="hex_prism")
    be_gpu = get_backend("gpu")
    g = PrismaticGrid(nx=70, ny=81, nz=100, dx=d_cc, dy=dy_row, dz=dz, grid_type="hex_prism", backend=be_gpu)
    assert g.nx * g.ny * g.nz == 567000

    # Initialize a realistic frost state (same as Phase D)
    cfg = SimulationConfig(
        grid=gcfg,
        physics=PhysicsConfig(thermal_conductivity_mode="vrh", diffusion_model="bruggeman", threshold_mode="hermes"),
        boundary=BoundaryConfig(T_wall=258.15, T_amb=278.15, rh_amb=0.75, h_conv=25.0),
        solver=SolverConfig(backend="gpu", pcg_tol=1e-6, use_fused_kernels=True),
    )
    sim_d = FrostSimulation(cfg)
    phi0 = np.zeros(g.shape, dtype=np.float64)
    phi0[0, ::10, ::10] = 0.15
    sim_d.set_initial_phi(phi0)
    # Warm-up 2 steps
    for _ in range(2):
        sim_d.step(0.5)

    # Extract exact diffusion & heat linear systems for one step
    be = sim_d.backend
    xp = be.xp
    # Build diffusion system arrays
    from frostdescent.physics.diffusivity import compute_D_eff
    from frostdescent.physics.conductivity import compute_k_eff
    D_arr = compute_D_eff(sim_d.phi, cfg.physics.diffusion_model, cfg.physics.D_v, cfg.physics.D_frost_ratio, xp)
    k_arr = compute_k_eff(sim_d.phi, cfg.physics.thermal_conductivity_mode, cfg.physics.k_frost, cfg.physics.k_gas, cfg.physics.rho_frost, xp)
    Kx_d, Ky_d, Kz_d, Kdiag_d, diag_d = build_face_conductances(D_arr, g, be)
    diag_d = diag_d + g.vol / 0.5
    rhs_d = (g.vol / 0.5) * sim_d.rho_v
    x0_d = sim_d.rho_v.copy()
    diag_d[-1] += 1e-7
    rhs_d[-1] += 1e-7 * sim_d.rho_v_amb

    Kx_h, Ky_h, Kz_h, Kdiag_h, diag_h = build_face_conductances(k_arr, g, be)
    C_eff = g.vol * (sim_d.phi * 917.0 * 2100.0 + (1.0 - sim_d.phi) * 1.2 * 1005.0)
    diag_h = diag_h + C_eff / 0.5
    K_bot = k_arr[0] * (g.az / (0.5 * g.dz))
    diag_h[0] += K_bot
    rhs_h = (C_eff / 0.5) * sim_d.T
    rhs_h[0] += K_bot * 258.15
    x0_h = sim_d.T.copy()

    # Pre-build CSR sparsity pattern ONCE
    t_pat0 = time.perf_counter()
    indptr, indices, gather_idx, N = build_hex_csr_pattern_and_scatter(g)
    cp.cuda.Stream.null.synchronize()
    pattern_build_ms = (time.perf_counter() - t_pat0) * 1000.0

    def update_csr_device(Kx, Ky, Kz, Kdiag, diag):
        flat = cp.concatenate([
            diag.ravel(),
            (-Kx).ravel(),
            (-Ky).ravel(),
            (-Kdiag).ravel(),
            (-Kz).ravel(),
        ])
        data = flat[gather_idx]
        return cpsp.csr_matrix((data, indices, indptr), shape=(N, N))

    # Warm-up device CSR and fused MF
    A_d = update_csr_device(Kx_d, Ky_d, Kz_d, Kdiag_d, diag_d)
    _, it_d_csr = solve_gpu_csr_pcg_device(A_d, diag_d.ravel(), rhs_d.ravel(), x0_d.ravel(), tol=1e-6)
    A_h = update_csr_device(Kx_h, Ky_h, Kz_h, Kdiag_h, diag_h)
    _, it_h_csr = solve_gpu_csr_pcg_device(A_h, diag_h.ravel(), rhs_h.ravel(), x0_h.ravel(), tol=1e-6)

    pcg_fused = MatrixFreePCGSolver(g, be, tol=1e-6, max_iter=3000, check_every=10, use_fused_kernels=True)
    _, it_d_mf, _ = pcg_fused.solve(x0_d, rhs_d, diag_d, Kx_d, Ky_d, Kz_d, Kdiag=Kdiag_d)
    _, it_h_mf, _ = pcg_fused.solve(x0_h, rhs_h, diag_h, Kx_h, Ky_h, Kz_h, Kdiag=Kdiag_h)

    pcg_unfused = MatrixFreePCGSolver(g, be, tol=1e-6, max_iter=3000, check_every=10, use_fused_kernels=False)
    _, _, _ = pcg_unfused.solve(x0_d, rhs_d, diag_d, Kx_d, Ky_d, Kz_d, Kdiag=Kdiag_d)
    _, _, _ = pcg_unfused.solve(x0_h, rhs_h, diag_h, Kx_h, Ky_h, Kz_h, Kdiag=Kdiag_h)

    # Timed repeats (5 repeats, take median)
    upd_times, csr_solve_times, csr_tot_times = [], [], []
    mf_fused_times, mf_unfused_times = [], []
    for _ in range(5):
        cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        A_d = update_csr_device(Kx_d, Ky_d, Kz_d, Kdiag_d, diag_d)
        A_h = update_csr_device(Kx_h, Ky_h, Kz_h, Kdiag_h, diag_h)
        cp.cuda.Stream.null.synchronize()
        t1 = time.perf_counter()
        xd_c, _ = solve_gpu_csr_pcg_device(A_d, diag_d.ravel(), rhs_d.ravel(), x0_d.ravel(), tol=1e-6)
        xh_c, _ = solve_gpu_csr_pcg_device(A_h, diag_h.ravel(), rhs_h.ravel(), x0_h.ravel(), tol=1e-6)
        cp.cuda.Stream.null.synchronize()
        t2 = time.perf_counter()
        upd_times.append((t1 - t0) * 1000.0)
        csr_solve_times.append((t2 - t1) * 1000.0)
        csr_tot_times.append((t2 - t0) * 1000.0)

        t3 = time.perf_counter()
        xd_f, _, _ = pcg_fused.solve(x0_d, rhs_d, diag_d, Kx_d, Ky_d, Kz_d, Kdiag=Kdiag_d)
        xh_f, _, _ = pcg_fused.solve(x0_h, rhs_h, diag_h, Kx_h, Ky_h, Kz_h, Kdiag=Kdiag_h)
        cp.cuda.Stream.null.synchronize()
        t4 = time.perf_counter()
        mf_fused_times.append((t4 - t3) * 1000.0)

        t5 = time.perf_counter()
        _, _, _ = pcg_unfused.solve(x0_d, rhs_d, diag_d, Kx_d, Ky_d, Kz_d, Kdiag=Kdiag_d)
        _, _, _ = pcg_unfused.solve(x0_h, rhs_h, diag_h, Kx_h, Ky_h, Kz_h, Kdiag=Kdiag_h)
        cp.cuda.Stream.null.synchronize()
        t6 = time.perf_counter()
        mf_unfused_times.append((t6 - t5) * 1000.0)

    # Also measure standalone single SpMV latency: cuSPARSE CSR vs fused CUDA stencil
    x_vec = x0_d.ravel()
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        _ = A_d.dot(x_vec)
    cp.cuda.Stream.null.synchronize()
    cusparse_spmv_ms = (time.perf_counter() - t0) * 1000.0 / 100.0

    y_buf = cp.empty_like(x0_d)
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        pcg_fused.apply_into(y_buf, x0_d, diag_d, Kx_d, Ky_d, Kz_d, Kdiag_d)
    cp.cuda.Stream.null.synchronize()
    fused_spmv_ms = (time.perf_counter() - t0) * 1000.0 / 100.0

    return {
        "n_cells": g.nx * g.ny * g.nz,
        "iters_diff": int(it_d_csr),
        "iters_heat": int(it_h_csr),
        "iters_match_mf": (it_d_csr == it_d_mf and it_h_csr == it_h_mf),
        "one_time_pattern_build_ms": round(pattern_build_ms, 2),
        "device_csr_update_ms_median": round(float(np.median(upd_times)), 3),
        "device_csr_solve_ms_median": round(float(np.median(csr_solve_times)), 3),
        "device_csr_total_ms_median": round(float(np.median(csr_tot_times)), 3),
        "mf_unfused_solve_ms_median": round(float(np.median(mf_unfused_times)), 3),
        "mf_fused_solve_ms_median": round(float(np.median(mf_fused_times)), 3),
        "speedup_fused_vs_device_csr_solve": round(float(np.median(csr_solve_times) / np.median(mf_fused_times)), 2),
        "speedup_fused_vs_device_csr_total": round(float(np.median(csr_tot_times) / np.median(mf_fused_times)), 2),
        "cusparse_spmv_ms": round(cusparse_spmv_ms, 4),
        "fused_stencil_ms": round(fused_spmv_ms, 4),
        "spmv_speedup_fused_vs_cusparse": round(cusparse_spmv_ms / fused_spmv_ms, 2),
    }


def main():
    t0 = time.perf_counter()
    print("=== [1/3] Running V10b Production-Boundary 3D MMS ===", flush=True)
    v10b = run_v10b_production_boundary_mms()
    print(json.dumps(v10b, indent=2), flush=True)

    print("\n=== [2/3] Running B_dev Device-Side Pre-Allocated CSR Benchmark (0.57M) ===", flush=True)
    b_dev = run_b_dev_csr_benchmark()
    print(json.dumps(b_dev, indent=2), flush=True)

    print("\n=== [3/3] Running C7 Water-Magnus vs. Ice-Saturation Closure (Lee & Ro 2002) ===", flush=True)
    c7 = run_c7_ice_vs_water_saturation()
    print(json.dumps(c7, indent=2), flush=True)

    out_path = REPO_ROOT / "paper/cpc/results/verification_v3_supplemental.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "V10b_production_boundary_mms": v10b,
        "B_dev_device_csr_0p57M": b_dev,
        "C7_ice_vs_water_saturation": c7,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({payload['total_wall_s']} s)", flush=True)


if __name__ == "__main__":
    main()
