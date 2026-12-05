"""
frostdescent: Matrix-free GPU-accelerated 3D prismatic finite-volume framework
for mesoscale-to-macroscale frost growth simulations.
"""

__version__ = "1.0.0-rc3"

from .backend import ArrayBackend, CUPY_AVAILABLE, get_backend
from .config import (
    BoundaryConfig,
    GridConfig,
    PhysicsConfig,
    RunConfig,
    SimulationConfig,
    SolverConfig,
)
from .grid import PrismaticGrid
from .physics import (
    list_conductivity_models,
    list_diffusivity_models,
    list_surface_area_models,
    register_conductivity_model,
    register_diffusivity_model,
    register_surface_area_model,
)
from .postprocess import (
    export_hex_prism_vtk,
    export_structured_vtk,
    export_tri_prism_vtk,
    plot_3d_engineering_curves,
    plot_3d_slices_and_height,
    save_history_csv,
)
from .simulation import FrostSimulation
from .solver import GPUBoxFrostSolver

__all__ = [
    "__version__",
    "ArrayBackend",
    "CUPY_AVAILABLE",
    "get_backend",
    "GridConfig",
    "PhysicsConfig",
    "BoundaryConfig",
    "SolverConfig",
    "RunConfig",
    "SimulationConfig",
    "PrismaticGrid",
    "FrostSimulation",
    "GPUBoxFrostSolver",
    "register_conductivity_model",
    "list_conductivity_models",
    "register_diffusivity_model",
    "list_diffusivity_models",
    "register_surface_area_model",
    "list_surface_area_models",
    "save_history_csv",
    "export_structured_vtk",
    "export_hex_prism_vtk",
    "export_tri_prism_vtk",
    "plot_3d_slices_and_height",
    "plot_3d_engineering_curves",
]
