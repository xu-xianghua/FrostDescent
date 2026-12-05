"""
postprocess.py
3D cold-wall frost post-processing: CSV/VTK export and height-map, slice, and metric plotting.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_history_csv(history: List[Dict], path: Path) -> None:
    """Save a list of time-series metric dicts to CSV."""
    if not history:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def export_structured_vtk(
    path: Path,
    phi: np.ndarray,
    T: np.ndarray,
    rho_v: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
) -> None:
    """Export Legacy VTK STRUCTURED_POINTS file for 3D volume/isosurface rendering in ParaView.

    All input arrays have shape (nz, ny, nx).
    """
    nz, ny, nx = phi.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    # VTK STRUCTURED_POINTS orders x fastest, y next, z slowest, matching C-order (nz, ny, nx).ravel()
    phi_flat = np.ascontiguousarray(phi, dtype=np.float32).ravel()
    T_flat = np.ascontiguousarray(T - 273.15, dtype=np.float32).ravel()
    rho_flat = np.ascontiguousarray(rho_v * 1000.0, dtype=np.float32).ravel()

    with path.open("w", encoding="ascii") as fp:
        fp.write("# vtk DataFile Version 3.0\n")
        fp.write("frostdescent 3D cold-wall frost simulation\n")
        fp.write("ASCII\n")
        fp.write("DATASET STRUCTURED_POINTS\n")
        fp.write(f"DIMENSIONS {nx} {ny} {nz}\n")
        fp.write(f"ORIGIN {0.5*dx:.8e} {0.5*dy:.8e} {0.5*dz:.8e}\n")
        fp.write(f"SPACING {dx:.8e} {dy:.8e} {dz:.8e}\n")
        fp.write(f"POINT_DATA {nx * ny * nz}\n")

        fp.write("SCALARS phi float 1\nLOOKUP_TABLE default\n")
        np.savetxt(fp, phi_flat, fmt="%.5g")
        fp.write("SCALARS T_C float 1\nLOOKUP_TABLE default\n")
        np.savetxt(fp, T_flat, fmt="%.5g")
        fp.write("SCALARS rho_v_g_m3 float 1\nLOOKUP_TABLE default\n")
        np.savetxt(fp, rho_flat, fmt="%.5g")


def export_hex_prism_vtk(
    path: Path,
    phi: np.ndarray,
    T: np.ndarray,
    rho_v: np.ndarray,
    d_cc: float,
    dz: float,
    phi_cutoff: float = 0.0,
) -> None:
    """Export true 3D hexagonal-prism (VTK_HEXAGONAL_PRISM, cell type 16) unstructured VTK file for ParaView.

    Parameters
    ----------
    d_cc : float
        Lateral center-to-center pitch between adjacent hexagons (m); edge length a = d_cc / sqrt(3).
    phi_cutoff : float
        Optional cutoff (>0 exports only cells with phi >= phi_cutoff to reduce file size).
    """
    nz, ny, nx = phi.shape
    path.parent.mkdir(parents=True, exist_ok=True)

    dy = 0.5 * np.sqrt(3.0) * d_cc
    a = d_cc / np.sqrt(3.0)
    angles = np.deg2rad(30.0 + 60.0 * np.arange(6, dtype=np.float64))
    vx = a * np.cos(angles)
    vy = a * np.sin(angles)

    if phi_cutoff > 0.0:
        ks, js, is_ = np.nonzero(phi >= phi_cutoff)
    else:
        ks, js, is_ = np.indices((nz, ny, nx))
        ks, js, is_ = ks.ravel(), js.ravel(), is_.ravel()

    n_cells = int(ks.size)
    if n_cells == 0:
        return

    cx = (is_ + 0.5 + 0.5 * (js % 2)) * d_cc
    cy = (js + 0.5) * dy
    z0 = ks * dz
    z1 = (ks + 1.0) * dz

    # 12 vertices per hexagonal prism: 6 bottom + 6 top
    pts = np.empty((n_cells, 12, 3), dtype=np.float32)
    pts[:, 0:6, 0] = cx[:, None] + vx[None, :]
    pts[:, 0:6, 1] = cy[:, None] + vy[None, :]
    pts[:, 0:6, 2] = z0[:, None]
    pts[:, 6:12, 0] = pts[:, 0:6, 0]
    pts[:, 6:12, 1] = pts[:, 0:6, 1]
    pts[:, 6:12, 2] = z1[:, None]
    pts_flat = pts.reshape(-1, 3)

    cell_idx = np.arange(n_cells, dtype=np.int64)[:, None] * 12 + np.arange(12, dtype=np.int64)[None, :]
    cells_arr = np.hstack([np.full((n_cells, 1), 12, dtype=np.int64), cell_idx])
    cell_types = np.full(n_cells, 16, dtype=np.int32)  # VTK_HEXAGONAL_PRISM = 16

    phi_sel = phi[ks, js, is_].astype(np.float32)
    T_sel = (T[ks, js, is_] - 273.15).astype(np.float32)
    rho_sel = (rho_v[ks, js, is_] * 1000.0).astype(np.float32)

    with path.open("w", encoding="ascii") as fp:
        fp.write("# vtk DataFile Version 3.0\n")
        fp.write("frostdescent 3D hexagonal-prism frost simulation\n")
        fp.write("ASCII\n")
        fp.write("DATASET UNSTRUCTURED_GRID\n")
        fp.write(f"POINTS {pts_flat.shape[0]} float\n")
        np.savetxt(fp, pts_flat, fmt="%.6e")
        fp.write(f"CELLS {n_cells} {n_cells * 13}\n")
        np.savetxt(fp, cells_arr, fmt="%d")
        fp.write(f"CELL_TYPES {n_cells}\n")
        np.savetxt(fp, cell_types, fmt="%d")
        fp.write(f"CELL_DATA {n_cells}\n")
        fp.write("SCALARS phi float 1\nLOOKUP_TABLE default\n")
        np.savetxt(fp, phi_sel, fmt="%.5g")
        fp.write("SCALARS T_C float 1\nLOOKUP_TABLE default\n")
        np.savetxt(fp, T_sel, fmt="%.5g")
        fp.write("SCALARS rho_v_g_m3 float 1\nLOOKUP_TABLE default\n")
        np.savetxt(fp, rho_sel, fmt="%.5g")


def export_tri_prism_vtk(
    path: Path,
    phi: np.ndarray,
    T: np.ndarray,
    rho_v: np.ndarray,
    tri_side: float,
    dz: float,
    phi_cutoff: float = 0.0,
) -> None:
    """Export true 3D triangular-prism (VTK_WEDGE, cell type 13) unstructured VTK file for ParaView."""
    nz, ny, nx = phi.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    h_t = 0.5 * np.sqrt(3.0) * tri_side

    if phi_cutoff > 0.0:
        ks, js, is_ = np.nonzero(phi >= phi_cutoff)
    else:
        ks, js, is_ = np.indices((nz, ny, nx))
        ks, js, is_ = ks.ravel(), js.ravel(), is_.ravel()

    n_cells = int(ks.size)
    if n_cells == 0:
        return

    is_down = ((js + is_) & 1) == 1
    x_left = is_ * (0.5 * tri_side)
    x_mid = (is_ + 1.0) * (0.5 * tri_side)
    x_right = (is_ + 2.0) * (0.5 * tri_side)
    y_bot = js * h_t
    y_top = (js + 1.0) * h_t
    z0 = ks * dz
    z1 = (ks + 1.0) * dz

    # Upright triangle: (x_left, y_bot), (x_right, y_bot), (x_mid, y_top)
    # Inverted triangle: (x_mid, y_bot), (x_right, y_top), (x_left, y_top)
    pts = np.empty((n_cells, 6, 3), dtype=np.float32)
    pts[:, 0, 0] = np.where(is_down, x_mid, x_left)
    pts[:, 0, 1] = y_bot
    pts[:, 1, 0] = x_right
    pts[:, 1, 1] = np.where(is_down, y_top, y_bot)
    pts[:, 2, 0] = np.where(is_down, x_left, x_mid)
    pts[:, 2, 1] = y_top
    pts[:, 0:3, 2] = z0[:, None]
    pts[:, 3:6, 0] = pts[:, 0:3, 0]
    pts[:, 3:6, 1] = pts[:, 0:3, 1]
    pts[:, 3:6, 2] = z1[:, None]
    pts_flat = pts.reshape(-1, 3)

    cell_idx = np.arange(n_cells, dtype=np.int64)[:, None] * 6 + np.arange(6, dtype=np.int64)[None, :]
    cells_arr = np.hstack([np.full((n_cells, 1), 6, dtype=np.int64), cell_idx])
    cell_types = np.full(n_cells, 13, dtype=np.int32)  # VTK_WEDGE = 13

    phi_sel = phi[ks, js, is_].astype(np.float32)
    T_sel = (T[ks, js, is_] - 273.15).astype(np.float32)
    rho_sel = (rho_v[ks, js, is_] * 1000.0).astype(np.float32)

    with path.open("w", encoding="ascii") as fp:
        fp.write("# vtk DataFile Version 3.0\n")
        fp.write("frostdescent 3D triangular-prism frost simulation\n")
        fp.write("ASCII\n")
        fp.write("DATASET UNSTRUCTURED_GRID\n")
        fp.write(f"POINTS {pts_flat.shape[0]} float\n")
        np.savetxt(fp, pts_flat, fmt="%.6e")
        fp.write(f"CELLS {n_cells} {n_cells * 7}\n")
        np.savetxt(fp, cells_arr, fmt="%d")
        fp.write(f"CELL_TYPES {n_cells}\n")
        np.savetxt(fp, cell_types, fmt="%d")
        fp.write(f"CELL_DATA {n_cells}\n")
        fp.write("SCALARS phi float 1\nLOOKUP_TABLE default\n")
        np.savetxt(fp, phi_sel, fmt="%.5g")
        fp.write("SCALARS T_C float 1\nLOOKUP_TABLE default\n")
        np.savetxt(fp, T_sel, fmt="%.5g")
        fp.write("SCALARS rho_v_g_m3 float 1\nLOOKUP_TABLE default\n")
        np.savetxt(fp, rho_sel, fmt="%.5g")


def plot_3d_slices_and_height(
    out_path: Path,
    phi: np.ndarray,
    T: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    metrics: Dict,
    title: str,
) -> None:
    """Plot top-view height map h(x, y) and x-z cross-sections of phi and T through the tallest frost peak."""
    nz, ny, nx = phi.shape
    lx_mm, ly_mm, lz_mm = nx * dx * 1000.0, ny * dy * 1000.0, nz * dz * 1000.0

    mask = phi >= 0.02
    any_f = np.any(mask, axis=0)
    rev_idx = np.argmax(mask[::-1, :, :], axis=0)
    h_map = np.where(any_f, (nz - 1 - rev_idx + 1) * dz * 1000.0, 0.0)
    peak_iy, _ = np.unravel_index(np.argmax(h_map), h_map.shape)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    im0 = axes[0].imshow(h_map, origin="lower", extent=[0, lx_mm, 0, ly_mm], aspect="equal", cmap="viridis")
    axes[0].axhline((peak_iy + 0.5) * dy * 1000.0, color="w", ls="--", lw=1.0)
    axes[0].set_title(
        f"Top-Down Height h(x,y)\nh_avg={metrics['mean_thickness_mm']:.3f} mm, h_max={metrics['max_thickness_mm']:.3f} mm"
    )
    axes[0].set_xlabel("x (mm)")
    axes[0].set_ylabel("y (mm)")
    fig.colorbar(im0, ax=axes[0], shrink=0.82, label="mm")

    im1 = axes[1].imshow(phi[:, peak_iy, :], origin="lower", extent=[0, lx_mm, 0, lz_mm], aspect="equal", cmap="Blues", vmin=0.0, vmax=0.5)
    axes[1].set_title(f"x-z Slice at y={(peak_iy+0.5)*dy*1000:.2f} mm\nρ_eff={metrics['mean_frost_density_kg_m3']:.1f} kg/m³")
    axes[1].set_xlabel("x (mm)")
    axes[1].set_ylabel("z (mm)")
    fig.colorbar(im1, ax=axes[1], shrink=0.82, label="φ")

    im2 = axes[2].imshow(T[:, peak_iy, :] - 273.15, origin="lower", extent=[0, lx_mm, 0, lz_mm], aspect="equal", cmap="coolwarm")
    axes[2].set_title("Temperature T (°C) Slice")
    axes[2].set_xlabel("x (mm)")
    axes[2].set_ylabel("z (mm)")
    fig.colorbar(im2, ax=axes[2], shrink=0.82, label="°C")

    fig.suptitle(title, fontsize=11)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_3d_engineering_curves(
    out_path: Path,
    history: List[Dict],
    snapshots: List[Dict],
    dz: float,
    nz: int,
    title: str = "3D Cold-Wall Frosting Engineering Metrics",
) -> None:
    """Plot 2x2 summary of frost thickness, effective density, accumulated mass/wall heat flux, and vertical density profile."""
    t = np.array([h["t"] for h in history])
    h_avg = np.array([h["mean_thickness_mm"] for h in history])
    h_max = np.array([h["max_thickness_mm"] for h in history])
    rho_eff = np.array([h["mean_frost_density_kg_m3"] for h in history])
    mass = np.array([h["mass_per_area_kg_m2"] * 1000.0 for h in history])
    q_wall = np.array([h["q_wall_W_m2"] for h in history])
    zs_mm = (np.arange(nz) + 0.5) * dz * 1000.0

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.4), constrained_layout=True)

    axes[0, 0].plot(t, h_avg, lw=2.0, label="Mean thickness")
    axes[0, 0].plot(t, h_max, "--", lw=1.6, label="Max tip height")
    axes[0, 0].set_title("Frost Thickness Evolution")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Thickness (mm)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    axes[0, 1].plot(t, rho_eff, lw=2.0, color="tab:orange", label="Effective density")
    axes[0, 1].set_title("Effective Frost Density Evolution")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Density (kg/m³)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    ax = axes[1, 0]
    ax.plot(t, mass, lw=2.0, color="tab:blue")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mass per area (g/m²)", color="tab:blue")
    ax.tick_params(axis="y", labelcolor="tab:blue")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(t, q_wall, "--", lw=1.8, color="tab:red")
    ax2.set_ylabel("Cold-wall heat flux (W/m²)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax.set_title("Accumulated Mass & Wall Heat Flux")

    for snap in snapshots:
        axes[1, 1].plot(snap["density_profile_z"], zs_mm, lw=1.8, label=f"t = {snap['t']:.0f} s")
    axes[1, 1].set_title("Vertical Density Profile ρ_f(z, t)")
    axes[1, 1].set_xlabel("Horizontal-average density (kg/m³)")
    axes[1, 1].set_ylabel("Height z (mm)")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()

    fig.suptitle(title, fontsize=12)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
