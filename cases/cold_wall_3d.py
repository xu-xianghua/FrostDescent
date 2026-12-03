#!/usr/bin/env python3
"""
cold_wall_3d.py
3D 冷壁面多核结霜标准 GPU 算例入口

示例：
    python cases/cold_wall_3d.py --dx-um 20 --threshold-mode hayashi --total-time 300 --export-vtk
"""

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cupy as cp
import numpy as np

from frostdescent import (
    GPUBoxFrostSolver,
    export_hex_prism_vtk,
    export_structured_vtk,
    export_tri_prism_vtk,
    plot_3d_engineering_curves,
    plot_3d_slices_and_height,
    save_history_csv,
)


@dataclass
class ColdWall3DConfig:
    output_dir: str = "./output/cold_wall_3d"
    grid_type: str = "cartesian"
    lx_mm: float = 1.50
    ly_mm: float = 1.50
    lz_mm: float = 1.20
    dx_um: float = 20.0
    T_wall_C: float = -15.0
    T_amb_C: float = 10.0
    rh_amb: float = 0.80
    h_conv: float = 25.0
    nuclei_grid_n: int = 3
    seed_radius_mm: float = 0.055
    seed_phi: float = 0.12
    seed_random_seed: int = 42
    accommodation_coeff: float = 0.05
    thermal_conductivity_mode: str = "emt"
    threshold_mode: str = "hermes"
    interface_xy_threshold: float = 0.04
    interface_z_threshold: float = 0.06
    dt: float = 0.25
    total_time: float = 300.0
    export_vtk: bool = False
    snapshot_times: Optional[List[float]] = None

    def __post_init__(self):
        if self.snapshot_times is None:
            self.snapshot_times = [round(self.total_time * f, 2) for f in (0.2, 0.5, 1.0)]


def build_initial_phi(
    cfg: ColdWall3DConfig,
    nx: int,
    ny: int,
    nz: int,
    dx: float,
    centers_xyz_m: Optional[tuple] = None,
) -> np.ndarray:
    rng = np.random.default_rng(cfg.seed_random_seed)
    n = cfg.nuclei_grid_n
    mx = 0.16 * cfg.lx_mm
    my = 0.16 * cfg.ly_mm
    gx = np.linspace(mx, cfg.lx_mm - mx, n)
    gy = np.linspace(my, cfg.ly_mm - my, n)
    jitter = 0.25 * (gx[1] - gx[0]) if n > 1 else 0.0

    centers = []
    for xc in gx:
        for yc in gy:
            centers.append((
                float(xc + rng.uniform(-jitter, jitter)),
                float(yc + rng.uniform(-jitter, jitter)),
                float(cfg.seed_phi * rng.uniform(0.85, 1.15)),
            ))

    if centers_xyz_m is not None:
        X = centers_xyz_m[0] * 1000.0
        Y = centers_xyz_m[1] * 1000.0
        Z = centers_xyz_m[2] * 1000.0
    else:
        xs = (np.arange(nx) + 0.5) * dx * 1000.0
        ys = (np.arange(ny) + 0.5) * dx * 1000.0
        zs = (np.arange(nz) + 0.5) * dx * 1000.0
        Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")

    phi0 = np.zeros((nz, ny, nx), dtype=np.float64)
    for xc, yc, phi_val in centers:
        dist = np.sqrt((X - xc) ** 2 + (Y - yc) ** 2 + Z ** 2)
        mask = dist <= cfg.seed_radius_mm
        phi0[mask] = np.maximum(phi0[mask], phi_val)
    return phi0


def run_case(cfg: ColdWall3DConfig) -> dict:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "config.json").open("w", encoding="utf-8") as fp:
        json.dump(asdict(cfg), fp, indent=2, ensure_ascii=False)

    dz = cfg.dx_um * 1e-6
    if cfg.grid_type == "hex_prism":
        # 等截面积六棱柱: A_hex = (sqrt(3)/2) * d_cc^2 = dx^2 -> d_cc = sqrt(2/sqrt(3)) * dx
        d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
        dy_row = 0.5 * np.sqrt(3.0) * d_cc
        nx = int(round((cfg.lx_mm * 1e-3) / d_cc))
        ny = int(round((cfg.ly_mm * 1e-3) / dy_row))
        nz = int(round((cfg.lz_mm * 1e-3) / dz))
        dx_solver, dy_solver = d_cc, dy_row
    elif cfg.grid_type == "tri_prism":
        # 等截面积正三棱柱: A_tri = (sqrt(3)/4) * a^2 = dx^2 -> a = 2 / 3^(1/4) * dx
        a_tri = dz * (2.0 / (3.0 ** 0.25))
        dy_row = 0.5 * np.sqrt(3.0) * a_tri
        nx = int(round((cfg.lx_mm * 1e-3) / (0.5 * a_tri)))
        ny = int(round((cfg.ly_mm * 1e-3) / dy_row))
        nz = int(round((cfg.lz_mm * 1e-3) / dz))
        dx_solver, dy_solver = a_tri, dy_row
    else:
        dx_solver = dz
        dy_solver = dz
        nx = int(round((cfg.lx_mm * 1e-3) / dz))
        ny = int(round((cfg.ly_mm * 1e-3) / dz))
        nz = int(round((cfg.lz_mm * 1e-3) / dz))
    n_cells = nx * ny * nz

    solver = GPUBoxFrostSolver(
        nx=nx,
        ny=ny,
        nz=nz,
        dx=dx_solver,
        dy=dy_solver,
        dz=dz,
        T_wall=cfg.T_wall_C + 273.15,
        T_amb=cfg.T_amb_C + 273.15,
        rh_amb=cfg.rh_amb,
        h_conv=cfg.h_conv,
        accommodation_coeff=cfg.accommodation_coeff,
        max_deposition_temperature=273.15,
        thermal_conductivity_mode=cfg.thermal_conductivity_mode,
        threshold_mode=cfg.threshold_mode,
        interface_xy_threshold=cfg.interface_xy_threshold,
        interface_z_threshold=cfg.interface_z_threshold,
        grid_type=cfg.grid_type,
    )
    phi0 = build_initial_phi(cfg, nx, ny, nz, dx_solver, centers_xyz_m=solver.get_cell_centers())
    solver.set_initial_phi(phi0)

    n_steps = int(round(cfg.total_time / cfg.dt))
    snap_steps = sorted({int(round(ts / cfg.dt)) for ts in cfg.snapshot_times if 0 < ts <= cfg.total_time})
    if n_steps not in snap_steps:
        snap_steps.append(n_steps)
    rec_interval = max(1, n_steps // 60)

    print(
        f"GPU 3D 冷壁面结霜: {nx}x{ny}x{nz} = {n_cells:,} cells ({cfg.dx_um:.0f} μm), "
        f"T_wall={cfg.T_wall_C:.1f}°C, threshold={cfg.threshold_mode}, dt={cfg.dt}s, {n_steps} 步"
    )

    history = []
    snapshots = []
    m0 = solver.compute_metrics()
    history.append({"step": 0, "t": 0.0, **{k: v for k, v in m0.items() if not isinstance(v, np.ndarray)}})

    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()

    final_m = m0
    for step in range(1, n_steps + 1):
        solver.step(cfg.dt)
        t_cur = step * cfg.dt
        if step % rec_interval == 0 or step in snap_steps:
            m = solver.compute_metrics()
            history.append({"step": step, "t": t_cur, **{k: v for k, v in m.items() if not isinstance(v, np.ndarray)}})
            if step in snap_steps:
                snapshots.append({"step": step, "t": t_cur, **m})
                cp.cuda.Stream.null.synchronize()
                elapsed = time.perf_counter() - t0
                print(
                    f"  [t={t_cur:5.0f}s | wall={elapsed:6.2f}s | {step/max(elapsed,1e-9):5.1f} steps/s] "
                    f"h_avg={m['mean_thickness_mm']:.3f} mm, h_max={m['max_thickness_mm']:.3f} mm, "
                    f"ρ_f={m['mean_frost_density_kg_m3']:.1f} kg/m³, "
                    f"m={m['mass_per_area_kg_m2']*1000:.2f} g/m², q_w={m['q_wall_W_m2']:.1f} W/m²"
                )
            if step == n_steps:
                final_m = m

    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0
    print(f"完成！总耗时 {wall_s:.2f} s ({n_steps/wall_s:.1f} steps/s, {wall_s/n_steps*1000:.2f} ms/step)")

    phi_h, T_h, rho_h = solver.get_fields_host()
    save_history_csv(history, out_dir / "frost_history.csv")
    np.savez_compressed(
        out_dir / "final_fields_3d.npz",
        phi=phi_h,
        T=T_h,
        rho_v=rho_h,
        density_profile_z=final_m["density_profile_z"],
    )
    if cfg.export_vtk:
        if cfg.grid_type == "hex_prism":
            export_hex_prism_vtk(out_dir / "final_fields_3d_hex.vtk", phi_h, T_h, rho_h, dx_solver, dz, phi_cutoff=0.01)
        elif cfg.grid_type == "tri_prism":
            export_tri_prism_vtk(out_dir / "final_fields_3d_tri.vtk", phi_h, T_h, rho_h, dx_solver, dz, phi_cutoff=0.01)
        else:
            export_structured_vtk(out_dir / "final_fields_3d.vtk", phi_h, T_h, rho_h, dx_solver, dy_solver, dz)

    plot_3d_slices_and_height(
        out_dir / "morphology_slices.png",
        phi_h,
        T_h,
        dx_solver,
        dy_solver,
        dz,
        final_m,
        title=f"frostdescent 3D [{cfg.grid_type}] ({nx}×{ny}×{nz} = {n_cells:,} cells, {cfg.threshold_mode}, {wall_s:.1f}s)",
    )
    plot_3d_engineering_curves(
        out_dir / "engineering_curves.png",
        history,
        snapshots,
        dz,
        nz,
        title=f"3D Cold-Wall Frost Metrics [{cfg.grid_type}] ({cfg.dx_um:.0f} μm, T_wall={cfg.T_wall_C:.0f}°C, {cfg.threshold_mode})",
    )
    print(f"结果已保存至: {out_dir.resolve()}")
    return {"metrics": final_m, "wall_s": wall_s}


def main():
    parser = argparse.ArgumentParser(description="frostdescent 3D 冷壁面多核结霜算例")
    parser.add_argument("--grid-type", type=str, default="cartesian", choices=["cartesian", "hex_prism", "tri_prism"])
    parser.add_argument("--lx-mm", type=float, default=1.50)
    parser.add_argument("--ly-mm", type=float, default=1.50)
    parser.add_argument("--lz-mm", type=float, default=1.20)
    parser.add_argument("--dx-um", type=float, default=20.0)
    parser.add_argument("--T-wall-C", type=float, default=-15.0)
    parser.add_argument("--T-amb-C", type=float, default=10.0)
    parser.add_argument("--rh-amb", type=float, default=0.80)
    parser.add_argument("--h-conv", type=float, default=25.0)
    parser.add_argument("--nuclei-grid-n", type=int, default=3)
    parser.add_argument("--threshold-mode", type=str, default="hermes", choices=["hermes", "hayashi", "constant"])
    parser.add_argument("--xy-thresh", type=float, default=0.04)
    parser.add_argument("--z-thresh", type=float, default=0.06)
    parser.add_argument("--dt", type=float, default=0.25)
    parser.add_argument("--total-time", type=float, default=300.0)
    parser.add_argument("--export-vtk", action="store_true")
    parser.add_argument("--output-dir", type=str, default="./output/cold_wall_3d")
    args = parser.parse_args()

    cfg = ColdWall3DConfig(
        output_dir=args.output_dir,
        grid_type=args.grid_type,
        lx_mm=args.lx_mm,
        ly_mm=args.ly_mm,
        lz_mm=args.lz_mm,
        dx_um=args.dx_um,
        T_wall_C=args.T_wall_C,
        T_amb_C=args.T_amb_C,
        rh_amb=args.rh_amb,
        h_conv=args.h_conv,
        nuclei_grid_n=args.nuclei_grid_n,
        threshold_mode=args.threshold_mode,
        interface_xy_threshold=args.xy_thresh,
        interface_z_threshold=args.z_thresh,
        dt=args.dt,
        total_time=args.total_time,
        export_vtk=args.export_vtk,
    )
    run_case(cfg)


if __name__ == "__main__":
    main()
