"""
frostdescent.cli
Command-line interface: run simulations from TOML configs and export manifests and history curves.
Examples:
    python -m frostdescent run examples/quick_start.toml
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import List, Optional

from .config import SimulationConfig
from .simulation import FrostSimulation


def _cmd_run(config_path: str, backend_override: Optional[str] = None) -> None:
    cfg = SimulationConfig.from_toml(config_path)
    if backend_override is not None:
        cfg.solver.backend = backend_override

    sim = FrostSimulation(cfg)
    sim.seed_from_run_config()

    out_dir = Path(cfg.run.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_steps = max(1, int(round(cfg.run.total_time / cfg.run.dt)))
    rec_every = max(1, int(round(cfg.run.record_every_s / cfg.run.dt)))

    print(
        f"[FrostDescent] backend={sim.backend.name}, linear_solver={sim.linear_solver_mode}, "
        f"grid={sim.grid.grid_type} ({sim.grid.nx}x{sim.grid.ny}x{sim.grid.nz} = {sim.grid.n_total:,} cells)",
        flush=True,
    )

    history = []
    sim.backend.synchronize()
    t0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        sim.step(cfg.run.dt)
        if step % rec_every == 0 or step == n_steps:
            sim.backend.synchronize()
            elapsed = time.perf_counter() - t0
            m = sim.compute_metrics()
            mb = sim.mass_balance_error()
            row = {
                "step": step,
                "time_s": round(sim.time_s, 3),
                "elapsed_s": round(elapsed, 2),
                "h_avg_mm": round(m["mean_thickness_mm"], 4),
                "h_max_mm": round(m["max_thickness_mm"], 4),
                "cov_pct": round(m["coverage_pct"], 2),
                "rho_eff_kg_m3": round(m["mean_frost_density_kg_m3"], 2),
                "m_g_m2": round(m["mass_per_area_kg_m2"] * 1000.0, 3),
                "q_wall_W_m2": round(m["q_wall_W_m2"], 2),
                "mass_rel_err": mb["rel_err"],
            }
            history.append(row)
            print(
                f"  t={row['time_s']:6.1f}s ({row['elapsed_s']:5.1f}s) | "
                f"h={row['h_avg_mm']:.3f}mm, cov={row['cov_pct']:5.1f}%, "
                f"m={row['m_g_m2']:.2f}g/m², q={row['q_wall_W_m2']:.1f}W/m²",
                flush=True,
            )

    csv_path = out_dir / "history.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)
    sim.save_manifest(out_dir / "manifest.json")
    print(f"[FrostDescent] Done. Outputs written to {out_dir}", flush=True)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="frostdescent", description="FrostDescent mesoscale 3D frost simulation CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a simulation from a TOML configuration file")
    p_run.add_argument("config", help="Path to TOML configuration file")
    p_run.add_argument("--backend", choices=["cpu", "gpu", "auto"], default=None, help="Override compute backend")

    args = parser.parse_args(argv)
    if args.command == "run":
        _cmd_run(args.config, backend_override=args.backend)


if __name__ == "__main__":
    main()
