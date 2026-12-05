"""
frostdescent.simulation
Unified CPU/GPU coupled frost time-stepping engine (FrostSimulation):
  - Executes identical discretization on CPU (SciPy CSR / NumPy matrix-free) and GPU (cuSPARSE CSR / CuPy unfused / Fused CUDA)
  - Tracks open/closed-domain cumulative water mass and heat-flux budgets
  - Supports checkpoint/restart, NaN/bound checks, and reproducible run manifests
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .backend import ArrayBackend, get_backend
from .config import BoundaryConfig, GridConfig, PhysicsConfig, SimulationConfig, SolverConfig
from .grid import PrismaticGrid
from .linalg.csr import assemble_csr_matrix, solve_csr_pcg
from .linalg.pcg import MatrixFreePCGSolver
from .operators import build_face_conductances
from .physics.boundary import (
    chilton_colburn_h_mass,
    compute_headspace_state,
    compute_top_heat_params,
    compute_top_vapor_params,
)
from .physics.conductivity import compute_k_eff
from .physics.diffusivity import compute_D_eff
from .physics.front import compute_interface_mask
from .physics.kinetics import R_VAPOR, compute_phase_coeff, rho_v_sat_array, rho_v_sat_scalar


def _git_commit_short() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


class FrostSimulation:
    """3D mesoscale coupled frost-growth solver on regular prismatic grids (CPU and GPU backends)."""

    def __init__(
        self,
        config: SimulationConfig,
        T_wall_map: Optional[np.ndarray] = None,
    ) -> None:
        self.config = config
        self.backend: ArrayBackend = get_backend(config.solver.backend)
        xp = self.backend.xp

        g = config.grid
        p = config.physics
        b = config.boundary
        s = config.solver

        self.grid = PrismaticGrid(
            nx=g.nx,
            ny=g.ny,
            nz=g.nz,
            dx=g.dx,
            dy=g.dy,
            dz=g.dz,
            grid_type=g.grid_type,
            backend=self.backend,
        )
        self.physics = p
        self.boundary = b
        self.solver_cfg = s

        # Cold-wall temperature (scalar or 2D spatial map)
        if T_wall_map is not None:
            tw_arr = np.asarray(T_wall_map, dtype=np.float64)
            if tw_arr.shape != (self.grid.ny, self.grid.nx):
                raise ValueError(f"T_wall_map shape must be {(self.grid.ny, self.grid.nx)}, got {tw_arr.shape}")
            self._T_wall_2d = self.backend.asarray(tw_arr)
            self.T_wall = float(np.mean(tw_arr))
        else:
            self._T_wall_2d = None
            self.T_wall = float(b.T_wall)

        self.T_amb = float(b.T_amb)
        self.rh_amb = float(b.rh_amb)
        self.h_conv = float(b.h_conv)
        self.top_heat_bc = str(b.top_heat_bc).lower()
        self.top_vapor_bc = str(b.top_vapor_bc).lower()
        self.boundary_resistance_mode = str(b.boundary_resistance_mode).lower()

        if b.h_mass is not None:
            self.h_mass = float(b.h_mass)
        else:
            self.h_mass = chilton_colburn_h_mass(self.h_conv, p.k_gas, p.rho_gas, p.cp_gas, p.D_v)

        self.rho_v_amb = self.rh_amb * rho_v_sat_scalar(self.T_amb)

        # Linear solver
        self.linear_solver_mode = str(s.linear_solver).lower()
        if self.linear_solver_mode not in ("matrix_free_pcg", "csr_pcg"):
            raise ValueError(f"Unsupported linear_solver '{s.linear_solver}'.")
        if self.linear_solver_mode == "matrix_free_pcg":
            self._pcg = MatrixFreePCGSolver(
                grid=self.grid,
                backend=self.backend,
                tol=s.pcg_tol,
                max_iter=s.pcg_max_iter,
                check_every=s.pcg_check_every,
                use_fused_kernels=s.use_fused_kernels,
            )
        else:
            self._pcg = None

        # Field initialization
        shape = self.grid.shape
        self.phi = xp.zeros(shape, dtype=np.float64)
        self.rho_v = xp.full(shape, self.rho_v_amb, dtype=np.float64)
        self.T = self._init_steady_temperature()
        self._last_k_bot = None

        # Runtime and conservation budget accumulators
        self.step_count = 0
        self.time_s = 0.0
        self.total_diff_iters = 0
        self.total_heat_iters = 0
        self.last_diff_res = 0.0
        self.last_heat_res = 0.0
        self.last_clamp_stats: Dict[str, float] = {}
        self.initial_water_mass_kg = self.total_water_mass_kg()
        self.cum_vapor_in_kg = 0.0
        self.cum_heat_top_J = 0.0
        self.cum_heat_bot_J = 0.0
        self.cum_latent_energy_J = 0.0
        self.cum_latent_abs_J = 0.0
        self.cum_damping_energy_J = 0.0
        self.cum_damping_abs_J = 0.0
        self.cum_porosity_omitted_kg = 0.0
        self.last_active_set_passes = 1
        self.last_active_set_unresolved = 0

    def _init_steady_temperature(self):
        xp = self.backend.xp
        lz = self.grid.lz
        tw = self._T_wall_2d if self._T_wall_2d is not None else self.T_wall
        if self.top_heat_bc == "convection" and self.h_conv > 0.0:
            R_air = lz / self.physics.k_gas
            R_conv = 1.0 / self.h_conv
            if self.boundary_resistance_mode in ("compensated", "compensated_local"):
                if R_air >= R_conv:
                    T_top = self.T_amb
                else:
                    T_top = tw + (self.T_amb - tw) * (R_air / R_conv)
            else:
                T_top = tw + (self.T_amb - tw) * R_air / (R_air + R_conv)
        else:
            T_top = self.T_amb

        z_centers = self.grid.z_centers
        if self._T_wall_2d is not None:
            frac = (z_centers / max(lz, 1e-12))[:, None, None]
            t_top_3d = T_top[None, :, :] if hasattr(T_top, "ndim") else T_top
            return (tw[None, :, :] + frac * (t_top_3d - tw[None, :, :])).copy()
        T_z = self.T_wall + (z_centers / max(lz, 1e-12)) * (T_top - self.T_wall)
        return xp.broadcast_to(T_z[:, None, None], self.grid.shape).copy()

    def set_initial_phi(self, phi_host: np.ndarray) -> None:
        arr = np.asarray(phi_host, dtype=np.float64)
        if arr.shape == (self.grid.ny, self.grid.nx):
            self.phi.fill(0.0)
            self.phi[0, :, :] = self.backend.asarray(arr)
        elif arr.shape == self.grid.shape:
            self.phi = self.backend.asarray(arr)
        else:
            raise ValueError(f"phi_host shape must be {self.grid.shape} or {(self.grid.ny, self.grid.nx)}, got {arr.shape}")
        self.initial_water_mass_kg = self.total_water_mass_kg()
        self.cum_vapor_in_kg = 0.0

    def seed_from_run_config(self) -> None:
        """Initialize nucleation seeds from RunConfig using low-memory 2D construction."""
        rc = self.config.run
        X2d, Y2d = self.grid.get_xy_centers_2d()
        X_mm, Y_mm = X2d * 1e3, Y2d * 1e3
        lx_mm = float(np.max(X_mm))
        ly_mm = float(np.max(Y_mm))
        phi0 = np.zeros((self.grid.ny, self.grid.nx), dtype=np.float64)

        mode = str(rc.nucleation_mode).lower()
        if mode == "uniform_layer":
            phi0.fill(rc.seed_phi)
        elif mode == "center_dot":
            cx, cy = 0.5 * lx_mm, 0.5 * ly_mm
            phi0[(X_mm - cx) ** 2 + (Y_mm - cy) ** 2 <= rc.seed_radius_mm ** 2] = rc.seed_phi
        elif mode == "poisson":
            rng = np.random.default_rng(rc.seed)
            area_mm2 = max(lx_mm * ly_mm, 1e-6)
            n_seeds = max(1, int(round(rc.nucleation_density_per_mm2 * area_mm2)))
            margin = min(0.15, 0.1 * min(lx_mm, ly_mm))
            cx_list = rng.uniform(margin, max(lx_mm - margin, margin), size=n_seeds)
            cy_list = rng.uniform(margin, max(ly_mm - margin, margin), size=n_seeds)
            r2 = rc.seed_radius_mm ** 2
            for xc, yc in zip(cx_list, cy_list):
                phi0[(X_mm - xc) ** 2 + (Y_mm - yc) ** 2 <= r2] = rc.seed_phi
        else:
            raise ValueError(f"Unsupported nucleation_mode '{rc.nucleation_mode}'.")
        self.set_initial_phi(phi0)

    def _solve_linear(self, x0, rhs, diag, Kx, Ky, Kz, Kdiag=None) -> Tuple[Any, int, float]:
        if self.linear_solver_mode == "matrix_free_pcg":
            return self._pcg.solve(x0, rhs, diag, Kx, Ky, Kz, Kdiag=Kdiag)
        A = assemble_csr_matrix(diag, Kx, Ky, Kz, self.grid, self.backend, Kdiag=Kdiag)
        return solve_csr_pcg(
            A,
            x0,
            rhs,
            diag,
            self.backend,
            tol=self.solver_cfg.pcg_tol,
            max_iter=self.solver_cfg.pcg_max_iter,
            check_every=self.solver_cfg.pcg_check_every,
        )

    def total_water_mass_kg(self) -> float:
        """Compute total domain water mass (gas-phase vapor + solid ice) in kg."""
        xp = self.backend.xp
        if str(self.physics.vapor_storage_mode).lower() == "porous":
            eps_por = xp.maximum(1.0 - self.phi, 0.0)
            m_v = float(xp.sum(eps_por * self.rho_v).item()) * self.grid.vol
        else:
            m_v = float(xp.sum(self.rho_v).item()) * self.grid.vol
        m_i = float(xp.sum(self.phi).item()) * self.grid.vol * self.physics.rho_frost
        return m_v + m_i

    def mass_balance_error(self) -> Dict[str, float]:
        """Return normalized global water mass balance residual relative to initial mass plus cumulative boundary inflow."""
        m_now = self.total_water_mass_kg()
        m_expected = self.initial_water_mass_kg + self.cum_vapor_in_kg
        abs_err = m_now - m_expected
        rel_err = abs(abs_err) / max(abs(m_expected), 1e-30)
        return {
            "total_water_kg": m_now,
            "expected_water_kg": m_expected,
            "abs_err_kg": abs_err,
            "rel_err": rel_err,
        }

    def step(self, dt: float, record_clamp_stats: bool = False, record_diagnostics: bool = False) -> None:
        """Advance one coupled step: semi-implicit vapor diffusion, phase change, and latent-damped heat conduction."""
        xp = self.backend.xp
        p = self.physics
        g = self.grid
        inv_dt = 1.0 / float(dt)
        eps = 1e-6

        # 0) Reduced-order headspace boundary-layer state
        l_gap, headspace_mask = compute_headspace_state(
            self.phi, self.boundary_resistance_mode, g, self.backend, eps=eps
        )

        # 1) Active interface mask and linearized phase-change coefficient c_i
        if record_clamp_stats:
            interface_mask, self.last_clamp_stats = compute_interface_mask(
                self.phi, self.T, self.T_wall, self._T_wall_2d, g, p, self.backend, return_stats=True
            )
        else:
            interface_mask = compute_interface_mask(
                self.phi, self.T, self.T_wall, self._T_wall_2d, g, p, self.backend, return_stats=False
            )

        sat_mode = self.config.physics.saturation_mode
        rho_sat = rho_v_sat_array(self.T, xp, mode=sat_mode)
        supersat = self.rho_v - rho_sat

        is_mixed = (self.phi > eps) & (self.phi < 1.0 - eps)
        pure_gas = self.phi <= eps
        pure_frost = self.phi >= 1.0 - eps
        can_deposit = is_mixed | pure_gas
        can_sublime = is_mixed | pure_frost
        if p.max_deposition_temperature is not None:
            can_deposit = can_deposit & (self.T < p.max_deposition_temperature)

        activate = interface_mask & (
            (can_deposit & can_sublime)
            | (can_deposit & (supersat > 0.0))
            | (can_sublime & (supersat < 0.0))
        )

        c_raw = compute_phase_coeff(
            self.T,
            self.phi,
            p.phase_model,
            p.accommodation_coeff,
            p.kappa,
            g.vol,
            p.surface_area_model,
            p.characteristic_length,
            xp,
        )
        coeff = xp.where(activate, c_raw, 0.0)
        vc = g.vol * coeff

        # 2) Assemble vapor-diffusion face conductances and diagonal
        D_cell = compute_D_eff(self.phi, p.diffusion_model, p.D_v, p.D_frost_ratio, xp)
        D_cell, K_top_d = compute_top_vapor_params(
            D_cell, l_gap, headspace_mask, self.boundary_resistance_mode,
            self.top_vapor_bc, self.h_mass, p.D_v, g, self.backend
        )
        Kx_d, Ky_d, Kz_d, Kdiag_d, diag_d_spatial = build_face_conductances(D_cell, g, self.backend)
        diag_d_spatial[-1, :, :] += K_top_d

        if str(p.vapor_storage_mode).lower() == "porous":
            storage_d = g.vol * xp.maximum(1.0 - self.phi, 1e-6) * inv_dt
        else:
            storage_d = g.vol * inv_dt

        g_supply = diag_d_spatial + storage_d
        diag_d = g_supply + vc
        rhs_d = storage_d * self.rho_v + vc * rho_sat
        rhs_d[-1, :, :] += K_top_d * self.rho_v_amb

        # 3) Implicit vapor diffusion solve (optional bounded-source re-solve: disabled by default
        #    for zero extra solves in production; when exact_active_set=True, re-solves bound-violating cells up to 5 solves total)
        fixed_m_dot = None
        vol_rho_inv_dt = g.vol * p.rho_frost * inv_dt
        self.last_active_set_passes = 1
        self.last_active_set_unresolved = 0
        if self.solver_cfg.exact_active_set:
            rho_v_prev = self.rho_v
            max_passes = 5
            for _as_iter in range(max_passes):
                self.last_active_set_passes = _as_iter + 1
                self.rho_v, it_d, self.last_diff_res = self._solve_linear(
                    rho_v_prev, rhs_d, diag_d, Kx_d, Ky_d, Kz_d, Kdiag=Kdiag_d
                )
                self.total_diff_iters += it_d
                m_lin_now = (g.vol * coeff) * (self.rho_v - rho_sat)
                bad_sign = (coeff > 0.0) & (
                    ((~can_sublime) & (self.rho_v < rho_sat))
                    | ((~can_deposit) & (self.rho_v > rho_sat))
                )
                hit_sub = (coeff > 0.0) & (m_lin_now < -xp.maximum(self.phi, 0.0) * vol_rho_inv_dt - 1e-30)
                hit_dep = (coeff > 0.0) & (m_lin_now > xp.maximum(1.0 - self.phi, 0.0) * vol_rho_inv_dt + 1e-30)
                del m_lin_now
                viol = bad_sign | hit_sub | hit_dep
                n_viol = int(xp.sum(viol).item())
                if n_viol == 0:
                    del bad_sign, hit_sub, hit_dep, viol
                    break
                if _as_iter == max_passes - 1:
                    # Cap reached: do not mutate diag_d/rhs_d for an unexecuted solve;
                    # fall through to post-solve clipping in step 4.
                    self.last_active_set_unresolved = n_viol
                    del bad_sign, hit_sub, hit_dep, viol
                    break
                if fixed_m_dot is None:
                    fixed_m_dot = xp.zeros_like(self.phi)
                fixed_m_dot = xp.where(hit_sub, -xp.maximum(self.phi, 0.0) * vol_rho_inv_dt, fixed_m_dot)
                fixed_m_dot = xp.where(hit_dep, xp.maximum(1.0 - self.phi, 0.0) * vol_rho_inv_dt, fixed_m_dot)
                coeff = xp.where(viol, 0.0, coeff)
                del bad_sign, hit_sub, hit_dep, viol
                vc = g.vol * coeff
                diag_d = g_supply + vc
                rhs_d = storage_d * rho_v_prev + vc * rho_sat - fixed_m_dot
                rhs_d[-1, :, :] += K_top_d * self.rho_v_amb
            del rho_v_prev
        else:
            self.rho_v, it_d, self.last_diff_res = self._solve_linear(
                self.rho_v, rhs_d, diag_d, Kx_d, Ky_d, Kz_d, Kdiag=Kdiag_d
            )
            self.total_diff_iters += it_d

        self.rho_v = xp.maximum(self.rho_v, 0.0)

        # Accumulate top-boundary net vapor inflow (open-domain mass budget)
        vapor_in_rate = float(xp.sum(K_top_d * (self.rho_v_amb - self.rho_v[-1, :, :])).item())
        self.cum_vapor_in_kg += vapor_in_rate * dt
        del D_cell, Kx_d, Ky_d, Kz_d, Kdiag_d, diag_d_spatial, diag_d, rhs_d, K_top_d

        # 4) Compute consistent phase-change rate, latent heat source, and dphi from rho_v^{n+1}
        m_dot = (g.vol * coeff) * (self.rho_v - rho_sat)
        if fixed_m_dot is not None:
            m_dot = m_dot + fixed_m_dot
            del fixed_m_dot
        m_dot = xp.where(~can_deposit, xp.minimum(m_dot, 0.0), m_dot)
        m_dot = xp.where(~can_sublime, xp.maximum(m_dot, 0.0), m_dot)
        m_dot_max_dep = xp.maximum(1.0 - self.phi, 0.0) * vol_rho_inv_dt
        m_dot_max_sub = xp.maximum(self.phi, 0.0) * vol_rho_inv_dt
        m_dot = xp.where(
            m_dot > 0.0,
            xp.minimum(m_dot, m_dot_max_dep),
            xp.maximum(m_dot, -m_dot_max_sub),
        )
        S_T = m_dot * p.L_subl
        dphi = m_dot * (dt / (g.vol * p.rho_frost))
        if record_diagnostics:
            self.cum_latent_energy_J += float(xp.sum(S_T).item()) * dt
            self.cum_latent_abs_J += float(xp.sum(xp.abs(S_T)).item()) * dt
            self.cum_porosity_omitted_kg += -float(xp.sum(self.rho_v * dphi).item()) * g.vol
        del m_dot, m_dot_max_dep, m_dot_max_sub, rho_sat, supersat, c_raw

        # 5) Implicit latent-heat thermal damping d_T = L_subl * G_eff * d(rho_sat)/dT
        if self.solver_cfg.enable_latent_damping:
            dT_fd = 0.01
            drho_dT = xp.maximum(
                0.0,
                (
                    rho_v_sat_array(self.T + dT_fd, xp, mode=sat_mode)
                    - rho_v_sat_array(self.T - dT_fd, xp, mode=sat_mode)
                )
                / (2.0 * dT_fd),
            )
            g_eff = (vc * g_supply) / xp.maximum(vc + g_supply, 1e-30)
            d_T = xp.where(coeff > 0.0, p.L_subl * g_eff * drho_dT, 0.0)
            del drho_dT, g_eff
        else:
            d_T = 0.0
        del vc, g_supply, coeff

        # 6) Assemble heat-conduction face conductances and diagonal
        k_cell = compute_k_eff(self.phi, p.thermal_conductivity_mode, p.k_frost, p.k_gas, p.rho_frost, xp)
        k_cell, K_top_h = compute_top_heat_params(
            k_cell, l_gap, headspace_mask, self.boundary_resistance_mode,
            self.top_heat_bc, self.h_conv, p.k_gas, g, self.backend
        )
        del headspace_mask

        rho_cp = self.phi * (p.rho_frost * p.cp_frost) + (1.0 - self.phi) * (p.rho_gas * p.cp_gas)
        C_cell = g.vol * rho_cp

        Kx_h, Ky_h, Kz_h, Kdiag_h, diag_h_spatial = build_face_conductances(k_cell, g, self.backend)
        diag_h = C_cell * inv_dt + d_T + diag_h_spatial

        self._last_k_bot = k_cell[0, :, :].copy()
        K_bot_h = g.gz_bnd * k_cell[0, :, :]
        diag_h[0, :, :] += K_bot_h
        diag_h[-1, :, :] += K_top_h

        rhs_h = (C_cell * inv_dt + d_T) * self.T + S_T
        tw_bot = self._T_wall_2d if self._T_wall_2d is not None else self.T_wall
        rhs_h[0, :, :] += K_bot_h * tw_bot
        rhs_h[-1, :, :] += K_top_h * self.T_amb

        # 7) Implicit heat-conduction solve
        T_prev_diag = self.T.copy() if (record_diagnostics and self.solver_cfg.enable_latent_damping) else None
        self.T, it_h, self.last_heat_res = self._solve_linear(
            self.T, rhs_h, diag_h, Kx_h, Ky_h, Kz_h, Kdiag=Kdiag_h
        )
        self.total_heat_iters += it_h
        if T_prev_diag is not None:
            q_damp_arr = d_T * (self.T - T_prev_diag)
            self.cum_damping_energy_J += float(xp.sum(q_damp_arr).item()) * dt
            self.cum_damping_abs_J += float(xp.sum(xp.abs(q_damp_arr)).item()) * dt
            del T_prev_diag, q_damp_arr

        # Accumulate top heat inflow and bottom cold-wall heat extraction
        self.cum_heat_top_J += float(xp.sum(K_top_h * (self.T_amb - self.T[-1, :, :])).item()) * dt
        self.cum_heat_bot_J += float(xp.sum(K_bot_h * (self.T[0, :, :] - tw_bot)).item()) * dt

        # 8) Update ice volume fraction phi
        self.phi = xp.clip(self.phi + dphi, 0.0, 1.0)
        self.step_count += 1
        self.time_s += float(dt)

        if self.solver_cfg.check_finite:
            if not (
                bool(xp.all(xp.isfinite(self.T)).item())
                and bool(xp.all(xp.isfinite(self.rho_v)).item())
                and bool(xp.all(xp.isfinite(self.phi)).item())
            ):
                raise FloatingPointError(f"Non-finite value detected at step {self.step_count} (t={self.time_s:.3f} s).")

    def compute_metrics(self) -> Dict[str, Any]:
        """Compute macroscopic frost metrics via device reductions (returns scalars and 1D density profile)."""
        xp = self.backend.xp
        g = self.grid
        p = self.physics
        mask = self.phi >= 0.02
        any_frost = xp.any(mask, axis=0)
        rev_idx = xp.argmax(mask[::-1, :, :], axis=0)
        top_iz = g.nz - 1 - rev_idx
        h_map_mm = xp.where(any_frost, (top_iz + 1) * g.dz * 1000.0, 0.0)

        mean_h_mm = float(xp.mean(h_map_mm).item())
        max_h_mm = float(xp.max(h_map_mm).item())
        cov_pct = float(xp.mean(any_frost).item() * 100.0)
        mass_per_area = float(xp.mean(xp.sum(self.phi, axis=0)).item() * g.dz * p.rho_frost)
        rho_eff = mass_per_area / (mean_h_mm * 1e-3) if mean_h_mm > 1e-9 else 0.0

        k_bot = (
            self._last_k_bot
            if self._last_k_bot is not None
            else compute_k_eff(self.phi[0, :, :], p.thermal_conductivity_mode, p.k_frost, p.k_gas, p.rho_frost, xp)
        )
        tw_bot = self._T_wall_2d if self._T_wall_2d is not None else self.T_wall
        q_wall = float(xp.mean(k_bot * (self.T[0, :, :] - tw_bot) / (0.5 * g.dz)).item())
        density_profile_z = self.backend.to_numpy(xp.mean(self.phi, axis=(1, 2)) * p.rho_frost)

        return {
            "mean_thickness_mm": mean_h_mm,
            "max_thickness_mm": max_h_mm,
            "coverage_pct": cov_pct,
            "mass_per_area_kg_m2": mass_per_area,
            "mean_frost_density_kg_m3": rho_eff,
            "q_wall_W_m2": q_wall,
            "density_profile_z": density_profile_z,
        }

    def get_fields_host(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.backend.to_numpy(self.phi),
            self.backend.to_numpy(self.T),
            self.backend.to_numpy(self.rho_v),
        )

    def save_checkpoint(self, path: Path | str) -> None:
        """Save full field arrays and accumulators for bit-exact checkpoint/restart."""
        phi_h, T_h, rv_h = self.get_fields_host()
        np.savez_compressed(
            path,
            phi=phi_h,
            T=T_h,
            rho_v=rv_h,
            step_count=self.step_count,
            time_s=self.time_s,
            total_diff_iters=self.total_diff_iters,
            total_heat_iters=self.total_heat_iters,
            initial_water_mass_kg=self.initial_water_mass_kg,
            cum_vapor_in_kg=self.cum_vapor_in_kg,
            cum_heat_top_J=self.cum_heat_top_J,
            cum_heat_bot_J=self.cum_heat_bot_J,
        )

    def load_checkpoint(self, path: Path | str) -> None:
        """Restore full simulation state from a checkpoint file."""
        d = np.load(path)
        self.phi = self.backend.asarray(d["phi"])
        self.T = self.backend.asarray(d["T"])
        self.rho_v = self.backend.asarray(d["rho_v"])
        self._last_k_bot = None
        self.step_count = int(d["step_count"])
        self.time_s = float(d["time_s"])
        self.total_diff_iters = int(d["total_diff_iters"])
        self.total_heat_iters = int(d["total_heat_iters"])
        self.initial_water_mass_kg = float(d["initial_water_mass_kg"])
        self.cum_vapor_in_kg = float(d["cum_vapor_in_kg"])
        self.cum_heat_top_J = float(d["cum_heat_top_J"])
        self.cum_heat_bot_J = float(d["cum_heat_bot_J"])

    def build_manifest(self) -> Dict[str, Any]:
        """Build a reproducible run manifest (version, git commit, config, environment, and memory stats)."""
        from . import __version__

        return {
            "frostdescent_version": __version__,
            "git_commit": _git_commit_short(),
            "device": self.backend.device_info(),
            "memory_bytes": self.backend.memory_info_bytes(),
            "grid_n_total": self.grid.n_total,
            "step_count": self.step_count,
            "time_s": self.time_s,
            "total_diff_iters": self.total_diff_iters,
            "total_heat_iters": self.total_heat_iters,
            "config": self.config.to_dict(),
        }

    def save_manifest(self, path: Path | str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.build_manifest(), f, indent=2, ensure_ascii=False)
