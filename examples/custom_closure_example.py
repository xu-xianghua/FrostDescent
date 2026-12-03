#!/usr/bin/env python3
"""
Minimal extensibility example: register a custom thermal conductivity closure
without modifying any finite-volume stencil or CUDA kernel.
"""

from frostdescent import FrostSimulation, GridConfig, PhysicsConfig, SimulationConfig, SolverConfig
from frostdescent import register_conductivity_model


def custom_weighted_vrh(phi, k_frost, k_gas, rho_frost, xp):
    """Example custom closure: 0.35 * Voigt + 0.65 * Reuss."""
    k_par = phi * k_frost + (1.0 - phi) * k_gas
    k_ser = 1.0 / xp.maximum(phi / k_frost + (1.0 - phi) / k_gas, 1e-30)
    return 0.35 * k_par + 0.65 * k_ser


def main():
    register_conductivity_model("weighted_vrh_35", custom_weighted_vrh)
    cfg = SimulationConfig(
        grid=GridConfig.from_domain_mm(1.0, 1.0, 1.0, dx_um=100.0, grid_type="hex_prism"),
        physics=PhysicsConfig(thermal_conductivity_mode="weighted_vrh_35"),
        solver=SolverConfig(backend="auto"),
    )
    sim = FrostSimulation(cfg)
    sim.seed_from_run_config()
    for _ in range(20):
        sim.step(0.5)
    m = sim.compute_metrics()
    print(f"Custom closure run OK ({sim.backend.name}): h_avg={m['mean_thickness_mm']:.4f} mm, q_w={m['q_wall_W_m2']:.1f} W/m²")


if __name__ == "__main__":
    main()
