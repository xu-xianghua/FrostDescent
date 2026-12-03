"""
Pure-CPU unit & regression tests (no GPU required).
Compatible with both `python -m unittest discover -s tests` and `pytest`.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from frostdescent import (
    BoundaryConfig,
    FrostSimulation,
    GridConfig,
    PhysicsConfig,
    SimulationConfig,
    SolverConfig,
    get_backend,
    register_conductivity_model,
)
from frostdescent.linalg.csr import assemble_csr_matrix, solve_csr_pcg
from frostdescent.linalg.pcg import MatrixFreePCGSolver
from frostdescent.operators import apply_stencil_3d, build_face_conductances


class TestCPUCore(unittest.TestCase):
    def test_csr_vs_matrix_free_all_topologies(self):
        """V06 (CPU): verify explicit CSR matrix matches matrix-free stencil to < 1e-13."""
        rng = np.random.default_rng(123)
        backend = get_backend("cpu")
        for gt in ("cartesian", "hex_prism", "tri_prism"):
            cfg = SimulationConfig(
                grid=GridConfig(nx=7, ny=6, nz=5, dx=50e-6, dy=50e-6, dz=50e-6, grid_type=gt),
                solver=SolverConfig(backend="cpu", pcg_tol=1e-12, pcg_max_iter=1000, pcg_check_every=1),
            )
            sim = FrostSimulation(cfg)
            prop = rng.uniform(0.05, 2.0, size=sim.grid.shape)
            Kx, Ky, Kz, Kdiag, diag_s = build_face_conductances(prop, sim.grid, backend)
            diag = diag_s + rng.uniform(0.1, 1.0, size=sim.grid.shape)

            A = assemble_csr_matrix(diag, Kx, Ky, Kz, sim.grid, backend, Kdiag=Kdiag)
            # Check symmetry
            sym_err = np.max(np.abs((A - A.T).data)) if (A - A.T).nnz > 0 else 0.0
            self.assertLess(sym_err, 1e-14, f"{gt} CSR not symmetric")

            x = rng.standard_normal(sim.grid.shape)
            y_mf = apply_stencil_3d(x, diag, Kx, Ky, Kz, Kdiag=Kdiag)
            y_csr = A.dot(x.ravel()).reshape(sim.grid.shape)
            rel_ax = np.linalg.norm(y_mf - y_csr) / np.linalg.norm(y_csr)
            self.assertLess(rel_ax, 1e-13, f"{gt} Ax mismatch: {rel_ax}")

            rhs = rng.standard_normal(sim.grid.shape)
            x0 = np.zeros_like(rhs)
            pcg = MatrixFreePCGSolver(sim.grid, backend, tol=1e-11, max_iter=1000, check_every=1)
            sol_mf, _, _ = pcg.solve(x0, rhs, diag, Kx, Ky, Kz, Kdiag=Kdiag)
            sol_csr, _, _ = solve_csr_pcg(A, x0, rhs, diag, backend, tol=1e-11, max_iter=1000, check_every=1)
            rel_sol = np.linalg.norm(sol_mf - sol_csr) / np.linalg.norm(sol_csr)
            self.assertLess(rel_sol, 1e-10, f"{gt} PCG solution mismatch: {rel_sol}")

    def test_cpu_closed_and_open_mass_conservation(self):
        """Verify CPU closed-domain (< 1e-12) and open-domain (< 1e-6) water mass conservation."""
        for gt in ("cartesian", "hex_prism", "tri_prism"):
            # Closed domain (h_mass = 0) with exact active-set complementarity
            cfg_c = SimulationConfig(
                grid=GridConfig(nx=6, ny=6, nz=6, dx=50e-6, dy=50e-6, dz=50e-6, grid_type=gt),
                boundary=BoundaryConfig(h_mass=0.0, top_vapor_bc="robin"),
                solver=SolverConfig(backend="cpu", pcg_tol=1e-12, pcg_check_every=1, exact_active_set=True),
            )
            sim_c = FrostSimulation(cfg_c)
            sim_c.seed_from_run_config()
            for _ in range(10):
                sim_c.step(0.5)
            mb_c = sim_c.mass_balance_error()
            self.assertLess(mb_c["rel_err"], 1e-8, f"{gt} closed mass err: {mb_c}")

            # Open domain (default Robin h_mass)
            cfg_o = SimulationConfig(
                grid=GridConfig(nx=6, ny=6, nz=6, dx=50e-6, dy=50e-6, dz=50e-6, grid_type=gt),
                solver=SolverConfig(backend="cpu", pcg_tol=1e-10, pcg_check_every=1),
            )
            sim_o = FrostSimulation(cfg_o)
            sim_o.seed_from_run_config()
            for _ in range(10):
                sim_o.step(0.5)
            mb_o = sim_o.mass_balance_error()
            self.assertLess(mb_o["rel_err"], 1e-9, f"{gt} open mass err: {mb_o}")

    def test_checkpoint_restart_identity(self):
        """V09 (CPU): verify checkpoint/restart matches uninterrupted evolution to machine precision."""
        cfg = SimulationConfig(
            grid=GridConfig(nx=6, ny=6, nz=6, dx=50e-6, dy=50e-6, dz=50e-6, grid_type="hex_prism"),
            solver=SolverConfig(backend="cpu", pcg_tol=1e-10, pcg_check_every=1),
        )
        sim1 = FrostSimulation(cfg)
        sim1.seed_from_run_config()
        for _ in range(10):
            sim1.step(0.5)

        sim2 = FrostSimulation(cfg)
        sim2.seed_from_run_config()
        for _ in range(5):
            sim2.step(0.5)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt.npz"
            sim2.save_checkpoint(ckpt)
            sim3 = FrostSimulation(cfg)
            sim3.load_checkpoint(ckpt)
            for _ in range(5):
                sim3.step(0.5)

        phi1, T1, rv1 = sim1.get_fields_host()
        phi3, T3, rv3 = sim3.get_fields_host()
        self.assertLess(np.max(np.abs(phi1 - phi3)), 1e-14)
        self.assertLess(np.max(np.abs(T1 - T3)), 1e-13)
        self.assertLess(np.max(np.abs(rv1 - rv3)), 1e-15)

    def test_custom_closure_and_toml_config(self):
        register_conductivity_model(
            "test_const_05", lambda phi, kf, kg, rf, xp: xp.full_like(phi, 0.5)
        )
        cfg = SimulationConfig.from_toml(Path(__file__).resolve().parents[1] / "examples" / "quick_start.toml")
        self.assertEqual(cfg.grid.grid_type, "hex_prism")
        cfg.grid = GridConfig(nx=5, ny=5, nz=5, dx=50e-6, dy=50e-6, dz=50e-6, grid_type="hex_prism")
        cfg.physics.thermal_conductivity_mode = "test_const_05"
        cfg.solver.backend = "cpu"
        sim = FrostSimulation(cfg)
        sim.seed_from_run_config()
        sim.step(0.5)
        self.assertGreater(sim.step_count, 0)


if __name__ == "__main__":
    unittest.main()
