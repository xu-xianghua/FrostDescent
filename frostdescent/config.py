"""
frostdescent.config
Structured dataclass configurations and TOML serialization for reproducible simulation workflows.
"""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


@dataclass
class GridConfig:
    nx: int = 30
    ny: int = 30
    nz: int = 24
    dx: float = 50.0e-6
    dy: float = 50.0e-6
    dz: float = 50.0e-6
    grid_type: str = "hex_prism"  # "cartesian" | "hex_prism" | "tri_prism"

    @classmethod
    def from_domain_mm(
        cls,
        lx_mm: float,
        ly_mm: float,
        lz_mm: float,
        dx_um: float,
        grid_type: str = "hex_prism",
    ) -> "GridConfig":
        """Build an equal-basal-area regular prismatic grid config from physical dimensions (mm) and nominal resolution (um)."""
        import math

        dz = dx_um * 1.0e-6
        gt = str(grid_type).lower()
        if gt == "hex_prism":
            d_cc = dz * math.sqrt(2.0 / math.sqrt(3.0))
            dy_row = 0.5 * math.sqrt(3.0) * d_cc
            nx = max(1, int(round((lx_mm * 1.0e-3) / d_cc)))
            ny = max(1, int(round((ly_mm * 1.0e-3) / dy_row)))
            nz = max(1, int(round((lz_mm * 1.0e-3) / dz)))
            return cls(nx=nx, ny=ny, nz=nz, dx=d_cc, dy=dy_row, dz=dz, grid_type=gt)
        if gt == "tri_prism":
            a_tri = dz * math.sqrt(4.0 / math.sqrt(3.0))
            dx_col = 0.5 * a_tri
            dy_row = 0.5 * math.sqrt(3.0) * a_tri
            nx = max(1, int(round((lx_mm * 1.0e-3) / dx_col)))
            ny = max(1, int(round((ly_mm * 1.0e-3) / dy_row)))
            nz = max(1, int(round((lz_mm * 1.0e-3) / dz)))
            return cls(nx=nx, ny=ny, nz=nz, dx=dx_col, dy=dy_row, dz=dz, grid_type=gt)
        nx = max(1, int(round((lx_mm * 1.0e-3) / dz)))
        ny = max(1, int(round((ly_mm * 1.0e-3) / dz)))
        nz = max(1, int(round((lz_mm * 1.0e-3) / dz)))
        return cls(nx=nx, ny=ny, nz=nz, dx=dz, dy=dz, dz=dz, grid_type="cartesian")


@dataclass
class PhysicsConfig:
    D_v: float = 2.5e-5
    D_frost_ratio: float = 0.05
    diffusion_model: str = "bruggeman"  # "bruggeman" | "linear"
    thermal_conductivity_mode: str = "vrh"  # "vrh" | "maxwell" | "emt" | "lee1994" | "linear"
    k_frost: float = 2.2
    rho_frost: float = 917.0
    cp_frost: float = 2100.0
    k_gas: float = 0.026
    rho_gas: float = 1.2
    cp_gas: float = 1005.0
    L_subl: float = 2.83e6
    phase_model: str = "hertz_knudsen"  # "hertz_knudsen" | "simple"
    accommodation_coeff: float = 0.05
    kappa: float = 5.0
    surface_area_model: str = "legacy_cell"  # "legacy_cell" | "fixed_length"
    characteristic_length: Optional[float] = None  # l_c (m) when surface_area_model == "fixed_length"
    max_deposition_temperature: Optional[float] = 273.15
    vapor_storage_mode: str = "apparent"  # "apparent" | "porous"
    saturation_mode: str = "ice"  # "ice" (default, Alduchov & Eskridge 1996) | "water" (legacy)
    threshold_mode: str = "hermes"  # "hermes" | "hermes_surface" | "hayashi" | "constant"
    interface_xy_threshold: float = 0.05
    interface_z_threshold: float = 0.05
    hayashi_rho0: float = 650.0
    hayashi_slope: float = 0.227
    hayashi_rho_min: float = 30.0
    hayashi_rho_max: float = 400.0
    hayashi_xy_ratio: float = 1.0
    hermes_rho_min: float = 25.0
    hermes_rho_max: float = 400.0


@dataclass
class BoundaryConfig:
    T_wall: float = 258.15
    T_amb: float = 278.15
    rh_amb: float = 0.75
    h_conv: float = 25.0
    h_mass: Optional[float] = None
    top_heat_bc: str = "convection"  # "convection" | "dirichlet"
    top_vapor_bc: str = "robin"  # "robin" | "dirichlet"
    boundary_resistance_mode: str = "compensated"  # "compensated" | "compensated_local" | "series"


@dataclass
class SolverConfig:
    backend: str = "auto"  # "gpu" | "cpu" | "auto"
    linear_solver: str = "matrix_free_pcg"  # "matrix_free_pcg" | "csr_pcg"
    use_fused_kernels: bool = True
    pcg_tol: float = 1.0e-6
    pcg_max_iter: int = 800
    pcg_check_every: int = 10
    enable_latent_damping: bool = True
    exact_active_set: bool = False  # Enable active-set re-solve for strict closed-domain bound enforcement
    max_front_cfl: Optional[float] = None  # Optional positive cap (e.g. 0.5) to check/limit front advancement CFL
    check_finite: bool = False


@dataclass
class RunConfig:
    dt: float = 0.5
    total_time: float = 60.0
    seed: int = 42
    nucleation_mode: str = "center_dot"  # "center_dot" | "poisson" | "uniform_layer"
    nucleation_density_per_mm2: float = 4.0
    seed_radius_mm: float = 0.045
    seed_phi: float = 0.25
    output_dir: str = "output/run"
    record_every_s: float = 10.0


@dataclass
class SimulationConfig:
    grid: GridConfig = field(default_factory=GridConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    boundary: BoundaryConfig = field(default_factory=BoundaryConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    run: RunConfig = field(default_factory=RunConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SimulationConfig":
        g_raw = dict(data.get("grid", {}))
        if "lx_mm" in g_raw and "dx_um" in g_raw:
            grid = GridConfig.from_domain_mm(
                lx_mm=float(g_raw["lx_mm"]),
                ly_mm=float(g_raw["ly_mm"]),
                lz_mm=float(g_raw["lz_mm"]),
                dx_um=float(g_raw["dx_um"]),
                grid_type=str(g_raw.get("grid_type", "hex_prism")),
            )
        else:
            grid = GridConfig(**g_raw)
        physics = PhysicsConfig(**data.get("physics", {}))
        boundary = BoundaryConfig(**data.get("boundary", {}))
        solver = SolverConfig(**data.get("solver", {}))
        run = RunConfig(**data.get("run", {}))
        return cls(grid=grid, physics=physics, boundary=boundary, solver=solver, run=run)

    @classmethod
    def from_toml(cls, path: Path | str) -> "SimulationConfig":
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        return cls.from_dict(raw)
