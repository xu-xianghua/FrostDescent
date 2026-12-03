#!/usr/bin/env python3
"""
cold_wall_2d.py
基于 GPUBoxFrostSolver (ny=1) 的 2D 竖直截面 (x-z) 冷壁面多核结霜算例入口

示例：
    python cases/cold_wall_2d.py --dx-um 50 --T-wall-C -15 --total-time 600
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from frostdescent import GPUBoxFrostSolver, save_history_csv


@dataclass
class ColdWall2DConfig:
    output_dir: str = "./output/cold_wall_2d"
    lx_mm: float = 6.0
    lz_mm: float = 2.4
    dx_um: float = 50.0
    T_wall_C: float = -15.0
    T_amb_C: float = 10.0
    rh_amb: float = 0.80
    h_conv: float = 25.0
    n_nuclei: int = 12
    seed_phi: float = 0.12
    seed_random_seed: int = 42
    accommodation_coeff: float = 0.05
    thermal_conductivity_mode: str = "emt"
    threshold_mode: str = "constant"
    interface_xy_threshold: float = 0.04
    interface_z_threshold: float = 0.06
    dt: float = 0.25
    total_time: float = 600.0
    snapshot_times: Optional[List[float]] = None

    def __post_init__(self):
        if self.snapshot_times is None:
            self.snapshot_times = [round(self.total_time * f, 2) for f in (0.1, 0.25, 0.5, 0.75, 1.0)]


def build_2d_random_nuclei(cfg: ColdWall2DConfig, nx: int, nz: int) -> np.ndarray:
    """在冷壁面底层 (iz=0) 布置非均匀随机冰核，返回 (nz, 1, nx) 初始场。"""
    rng = np.random.default_rng(cfg.seed_random_seed)
    margin = max(2, nx // 20)
    base_positions = np.linspace(margin, nx - 1 - margin, cfg.n_nuclei)
    jitter_span = max(1.0, 0.32 * (nx - 2 * margin) / max(cfg.n_nuclei, 1))
    nuclei_ix = []
    for pos in base_positions:
        ix = int(np.clip(round(pos + rng.uniform(-jitter_span, jitter_span)), margin, nx - 1 - margin))
        if ix not in nuclei_ix:
            nuclei_ix.append(ix)

    phi0 = np.zeros((nz, 1, nx), dtype=np.float64)
    for ix in nuclei_ix:
        phi0[0, 0, ix] = cfg.seed_phi * rng.uniform(0.85, 1.15)
        if rng.random() < 0.35 and nz > 1:
            phi0[1, 0, ix] = cfg.seed_phi * rng.uniform(0.4, 0.7)
    return phi0


def plot_2d_evolution(snapshots: list, lx_mm: float, lz_mm: float, out_path: Path) -> None:
    n = len(snapshots)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.2), sharey=True, constrained_layout=True)
    if n == 1:
        axes = [axes]
    extent = [0.0, lx_mm, 0.0, lz_mm]
    im = None
    for ax, snap in zip(axes, snapshots):
        im = ax.imshow(snap["phi_2d"], origin="lower", extent=extent, aspect="equal", cmap="Blues", vmin=0.0, vmax=0.5, interpolation="nearest")
        ax.set_title(f"t={snap['t']:.0f}s\nh={snap['mean_thickness_mm']:.2f}mm, ρ={snap['mean_frost_density_kg_m3']:.0f}", fontsize=9)
        ax.set_xlabel("x (mm)")
    axes[0].set_ylabel("z (mm)")
    fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02, label="φ (clipped 0.5)")
    fig.suptitle("2D Cold-Wall Multi-Nuclei Frost Growth (frostdescent)", fontsize=11)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_2d_multiphysics(final_snap: dict, lx_mm: float, lz_mm: float, out_path: Path) -> None:
    extent = [0.0, lx_mm, 0.0, lz_mm]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6), sharey=True, constrained_layout=True)

    im0 = axes[0].imshow(final_snap["phi_2d"], origin="lower", extent=extent, aspect="equal", cmap="Blues", vmin=0.0, vmax=0.5)
    axes[0].set_title(f"Frost Volume Fraction φ (t={final_snap['t']:.0f} s)")
    axes[0].set_xlabel("x (mm)")
    axes[0].set_ylabel("z (mm)")
    fig.colorbar(im0, ax=axes[0], shrink=0.82, label="φ")

    im1 = axes[1].imshow(final_snap["T_2d"] - 273.15, origin="lower", extent=extent, aspect="equal", cmap="coolwarm")
    axes[1].set_title("Temperature T (°C)")
    axes[1].set_xlabel("x (mm)")
    fig.colorbar(im1, ax=axes[1], shrink=0.82, label="°C")

    im2 = axes[2].imshow(final_snap["rho_v_2d"] * 1000.0, origin="lower", extent=extent, aspect="equal", cmap="viridis")
    axes[2].set_title("Vapor Density ρ_v (g/m³)")
    axes[2].set_xlabel("x (mm)")
    fig.colorbar(im2, ax=axes[2], shrink=0.82, label="g/m³")

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_2d_case(cfg: ColdWall2DConfig, custom_phi0: Optional[np.ndarray] = None) -> dict:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "config.json").open("w", encoding="utf-8") as fp:
        json.dump(asdict(cfg), fp, indent=2, ensure_ascii=False)

    dx = cfg.dx_um * 1e-6
    nx = int(round((cfg.lx_mm * 1e-3) / dx))
    nz = int(round((cfg.lz_mm * 1e-3) / dx))

    solver = GPUBoxFrostSolver(
        nx=nx, ny=1, nz=nz,
        dx=dx, dy=dx, dz=dx,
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
    )
    phi0 = custom_phi0 if custom_phi0 is not None else build_2d_random_nuclei(cfg, nx, nz)
    solver.set_initial_phi(phi0)

    n_steps = int(round(cfg.total_time / cfg.dt))
    snap_steps = sorted({int(round(ts / cfg.dt)) for ts in cfg.snapshot_times if 0 < ts <= cfg.total_time})
    if n_steps not in snap_steps:
        snap_steps.append(n_steps)
    rec_interval = max(1, n_steps // 100)

    history = []
    snapshots = []
    m0 = solver.compute_metrics()
    history.append({"step": 0, "t": 0.0, **{k: v for k, v in m0.items() if not isinstance(v, np.ndarray)}})

    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()

    for step in range(1, n_steps + 1):
        solver.step(cfg.dt)
        t_cur = step * cfg.dt
        if step % rec_interval == 0 or step in snap_steps:
            m = solver.compute_metrics()
            history.append({"step": step, "t": t_cur, **{k: v for k, v in m.items() if not isinstance(v, np.ndarray)}})
            if step in snap_steps:
                phi_h, T_h, rho_h = solver.get_fields_host()
                snapshots.append({
                    "step": step, "t": t_cur, **m,
                    "phi_2d": phi_h[:, 0, :],
                    "T_2d": T_h[:, 0, :],
                    "rho_v_2d": rho_h[:, 0, :],
                })

    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0
    final_snap = snapshots[-1]

    save_history_csv(history, out_dir / "frost_history.csv")
    zs_mm = (np.arange(nz) + 0.5) * dx * 1000.0
    xs_mm = (np.arange(nx) + 0.5) * dx * 1000.0
    np.savez_compressed(
        out_dir / "final_fields_2d.npz",
        xs_mm=xs_mm, zs_mm=zs_mm,
        phi_2d=final_snap["phi_2d"], T_2d=final_snap["T_2d"], rho_v_2d=final_snap["rho_v_2d"],
        density_profile_z=final_snap["density_profile_z"],
    )
    plot_2d_evolution(snapshots, cfg.lx_mm, cfg.lz_mm, out_dir / "frost_evolution.png")
    plot_2d_multiphysics(final_snap, cfg.lx_mm, cfg.lz_mm, out_dir / "final_multiphysics.png")

    print(
        f"  [2D GPU {nx}x{nz}, dx={cfg.dx_um:.0f}μm, T_w={cfg.T_wall_C:.0f}°C, {wall_s:.2f}s] "
        f"h_avg={final_snap['mean_thickness_mm']:.3f}mm, h_max={final_snap['max_thickness_mm']:.3f}mm, "
        f"ρ_eff={final_snap['mean_frost_density_kg_m3']:.1f} kg/m³, "
        f"m={final_snap['mass_per_area_kg_m2']*1000:.2f} g/m², q_w={final_snap['q_wall_W_m2']:.1f} W/m²"
    )
    return {
        "cfg": cfg, "xs_mm": xs_mm, "zs_mm": zs_mm,
        "history": history, "snapshots": snapshots, "wall_s": wall_s,
    }


def main():
    parser = argparse.ArgumentParser(description="frostdescent 2D 竖直截面冷壁面多核结霜算例")
    parser.add_argument("--lx-mm", type=float, default=6.0)
    parser.add_argument("--lz-mm", type=float, default=2.4)
    parser.add_argument("--dx-um", type=float, default=50.0)
    parser.add_argument("--T-wall-C", type=float, default=-15.0)
    parser.add_argument("--T-amb-C", type=float, default=10.0)
    parser.add_argument("--rh-amb", type=float, default=0.80)
    parser.add_argument("--h-conv", type=float, default=25.0)
    parser.add_argument("--n-nuclei", type=int, default=12)
    parser.add_argument("--threshold-mode", type=str, default="constant", choices=["hermes", "hayashi", "constant"])
    parser.add_argument("--xy-thresh", type=float, default=0.04)
    parser.add_argument("--z-thresh", type=float, default=0.06)
    parser.add_argument("--dt", type=float, default=0.25)
    parser.add_argument("--total-time", type=float, default=600.0)
    parser.add_argument("--output-dir", type=str, default="./output/cold_wall_2d")
    args = parser.parse_args()

    cfg = ColdWall2DConfig(
        output_dir=args.output_dir,
        lx_mm=args.lx_mm, lz_mm=args.lz_mm, dx_um=args.dx_um,
        T_wall_C=args.T_wall_C, T_amb_C=args.T_amb_C, rh_amb=args.rh_amb, h_conv=args.h_conv,
        n_nuclei=args.n_nuclei, threshold_mode=args.threshold_mode,
        interface_xy_threshold=args.xy_thresh, interface_z_threshold=args.z_thresh,
        dt=args.dt, total_time=args.total_time,
    )
    run_2d_case(cfg)


if __name__ == "__main__":
    main()
