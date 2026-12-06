"""
frostdescent.solver
Backward-compatible GPUBoxFrostSolver facade delegating directly to FrostSimulation.
Preserves 100% API and numerical compatibility with legacy scripts, cases, and tests
while exposing backend='cpu'/'gpu' and linear_solver='matrix_free_pcg'/'csr_pcg'.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .backend import CUPY_AVAILABLE
from .config import BoundaryConfig, GridConfig, PhysicsConfig, SimulationConfig, SolverConfig
from .physics.kinetics import rho_v_sat_scalar
from .simulation import FrostSimulation


class GPUBoxFrostSolver(FrostSimulation):
    """Backward-compatible 3D regular-prismatic frost solver delegating to FrostSimulation."""

    def __init__(
        self,
        nx: int,
        ny: int,
        nz: int,
        dx: float,
        dy: float,
        dz: float,
        T_wall: float = 258.15,
        T_amb: float = 283.15,
        rh_amb: float = 0.80,
        h_conv: float = 25.0,
        h_mass: Optional[float] = None,
        top_heat_bc: str = "convection",
        top_vapor_bc: str = "robin",
        D_v: float = 2.5e-5,
        D_frost_ratio: float = 0.05,
        diffusion_model: str = "bruggeman",
        boundary_resistance_mode: str = "compensated",
        k_frost: float = 2.2,
        rho_frost: float = 917.0,
        cp_frost: float = 2100.0,
        k_gas: float = 0.026,
        rho_gas: float = 1.2,
        cp_gas: float = 1005.0,
        L_subl: float = 2.83e6,
        phase_model: str = "hertz_knudsen",
        accommodation_coeff: float = 0.05,
        kappa: float = 5.0,
        max_deposition_temperature: Optional[float] = 273.15,
        thermal_conductivity_mode: str = "emt",
        threshold_mode: str = "hermes",
        interface_xy_threshold: float = 0.05,
        interface_z_threshold: float = 0.05,
        hayashi_rho0: float = 650.0,
        hayashi_slope: float = 0.227,
        hayashi_rho_min: float = 30.0,
        hayashi_rho_max: float = 400.0,
        hayashi_xy_ratio: float = 1.0,
        hermes_rho_min: float = 25.0,
        hermes_rho_max: float = 400.0,
        grid_type: str = "cartesian",
        pcg_tol: float = 1e-6,
        pcg_max_iter: int = 800,
        pcg_check_every: int = 10,
        use_fused_kernels: bool = True,
        T_wall_map: Optional[np.ndarray] = None,
        backend: str = "gpu",
        linear_solver: str = "matrix_free_pcg",
        vapor_storage_mode: str = "apparent",
        surface_area_model: str = "legacy_cell",
        characteristic_length: Optional[float] = None,
        enable_latent_damping: bool = True,
        saturation_mode: str = "ice",
    ) -> None:
        cfg = SimulationConfig(
            grid=GridConfig(nx=nx, ny=ny, nz=nz, dx=dx, dy=dy, dz=dz, grid_type=grid_type),
            physics=PhysicsConfig(
                D_v=D_v,
                D_frost_ratio=D_frost_ratio,
                diffusion_model=diffusion_model,
                thermal_conductivity_mode=thermal_conductivity_mode,
                k_frost=k_frost,
                rho_frost=rho_frost,
                cp_frost=cp_frost,
                k_gas=k_gas,
                rho_gas=rho_gas,
                cp_gas=cp_gas,
                L_subl=L_subl,
                phase_model=phase_model,
                accommodation_coeff=accommodation_coeff,
                kappa=kappa,
                surface_area_model=surface_area_model,
                characteristic_length=characteristic_length,
                max_deposition_temperature=max_deposition_temperature,
                vapor_storage_mode=vapor_storage_mode,
                saturation_mode=saturation_mode,
                threshold_mode=threshold_mode,
                interface_xy_threshold=interface_xy_threshold,
                interface_z_threshold=interface_z_threshold,
                hayashi_rho0=hayashi_rho0,
                hayashi_slope=hayashi_slope,
                hayashi_rho_min=hayashi_rho_min,
                hayashi_rho_max=hayashi_rho_max,
                hayashi_xy_ratio=hayashi_xy_ratio,
                hermes_rho_min=hermes_rho_min,
                hermes_rho_max=hermes_rho_max,
            ),
            boundary=BoundaryConfig(
                T_wall=T_wall,
                T_amb=T_amb,
                rh_amb=rh_amb,
                h_conv=h_conv,
                h_mass=h_mass,
                top_heat_bc=top_heat_bc,
                top_vapor_bc=top_vapor_bc,
                boundary_resistance_mode=boundary_resistance_mode,
            ),
            solver=SolverConfig(
                backend=backend,
                linear_solver=linear_solver,
                use_fused_kernels=use_fused_kernels,
                pcg_tol=pcg_tol,
                pcg_max_iter=pcg_max_iter,
                pcg_check_every=pcg_check_every,
                enable_latent_damping=enable_latent_damping,
            ),
        )
        super().__init__(config=cfg, T_wall_map=T_wall_map)

        # Expose legacy geometry and physics attributes for 100% backward compatibility
        self.nx = self.grid.nx
        self.ny = self.grid.ny
        self.nz = self.grid.nz
        self.dx = self.grid.dx
        self.dy = self.grid.dy
        self.dz = self.grid.dz
        self.az = self.grid.az
        self.vol = self.grid.vol
        self.n_total = self.grid.n_total
        self.grid_type = self.grid.grid_type
        self.rho_frost = self.physics.rho_frost
        self.k_frost = self.physics.k_frost
        self.k_gas = self.physics.k_gas
        self.D_v = self.physics.D_v
        self.L_subl = self.physics.L_subl

    @staticmethod
    def _rho_v_sat_scalar(T: float) -> float:
        return rho_v_sat_scalar(T)

    def get_cell_centers(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.grid.get_cell_centers()
