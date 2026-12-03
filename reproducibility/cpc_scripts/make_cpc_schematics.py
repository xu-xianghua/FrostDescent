#!/usr/bin/env python3
"""
paper/cpc/scripts/make_cpc_schematics.py
生成 CPC 论文所需的架构与数值方法示意图：
  - paper/cpc/figures/fig_01_grids_and_architecture.png:
      (a) 三类规则棱柱网格（cartesian / hex_prism odd-r / tri_prism）邻域索引与面因子示意
      (b) FrostDescent 分层软件架构与 CPU/GPU 统一后端数据流
  - paper/cpc/figures/fig_02_timestep_workflow.png:
      单时间步半隐式耦合推进与融合 CUDA-PCG 流程图
"""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
REPO_ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = REPO_ROOT / "paper" / "cpc" / "figures"

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4), dpi=220, gridspec_kw={"width_ratios": [1.05, 1.0]})

    # (a) Odd-r hex_prism neighbor indexing schematic
    ax1.set_aspect("equal")
    d = 1.0
    dy = np.sqrt(3) / 2.0 * d
    R = d / np.sqrt(3)
    for j in range(4):
        for i in range(4):
            cx = i * d + (0.5 * d if j % 2 == 1 else 0.0)
            cy = j * dy
            angs = np.deg2rad(np.arange(30, 390, 60))
            pts = np.column_stack([cx + R * np.cos(angs), cy + R * np.sin(angs)])
            is_center = (i == 1 and j == 1)
            is_nbr = (j == 1 and i in (0, 2)) or (j in (0, 2) and i in (1, 2))
            fc = "#d6e9ff" if is_center else ("#e8f6e8" if is_nbr else "#f7f9fc")
            ec = "#1f77b4" if is_center else ("#2ca02c" if is_nbr else "#8899aa")
            lw = 2.2 if is_center else (1.5 if is_nbr else 0.9)
            ax1.add_patch(patches.Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=lw))
            ax1.text(cx, cy, f"({j},{i})", ha="center", va="center", fontsize=8.5,
                     fontweight="bold" if is_center else "normal",
                     color="#0b3d91" if is_center else "#223344")

    # Draw arrows from (1,1) to its 6 odd-row neighbors
    cx0, cy0 = 1.5 * d, 1.0 * dy
    nbrs = [
        (0.5 * d, 1.0 * dy, "Ke"),
        (2.5 * d, 1.0 * dy, "Ke"),
        (1.0 * d, 0.0 * dy, "Kn_same"),
        (2.0 * d, 0.0 * dy, "Kn_diag"),
        (1.0 * d, 2.0 * dy, "Kn_same"),
        (2.0 * d, 2.0 * dy, "Kn_diag"),
    ]
    for nx, ny, lbl in nbrs:
        ax1.annotate("", xy=(0.75 * nx + 0.25 * cx0, 0.75 * ny + 0.25 * cy0),
                     xytext=(cx0, cy0), arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.4))
    ax1.text(0.0, -0.78, "odd-r hex_prism: 6 lateral neighbors (g_hex = Δz/√3) + 2 vertical (±z)\n"
                         "Even j: diag -> (j±1, i-1)  |  Odd j: diag -> (j±1, i+1)",
             fontsize=8.8, color="#222222", bbox=dict(boxstyle="round,pad=0.35", fc="#fff8e6", ec="#d4a017"))
    ax1.set_xlim(-0.7, 4.2)
    ax1.set_ylim(-1.15, 3.35)
    ax1.axis("off")
    ax1.set_title("(a) Structured odd-r Hexagonal-Prism Stencil Layout", fontsize=11.5, fontweight="bold")

    # (b) Layered Software Architecture
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    layers = [
        (8.3, 1.2, "#e8f1fb", "#1f77b4", "Application & CLI Layer", "TOML Config (config.py)  |  CLI (frostdescent run)  |  Manifest & Checkpoints (io/simulation.py)"),
        (6.6, 1.2, "#eaf7ea", "#2ca02c", "Mesoscale Physics Layer (Pluggable Registries)", "conductivity (VRH/EMT/Maxwell)  |  diffusivity (Bruggeman)  |  kinetics (a_iv)  |  front (Hermes)  |  boundary"),
        (4.9, 1.2, "#fff3e0", "#e67e22", "Time-Stepping & Conservation Engine (simulation.py)", "Semi-Implicit Diffusion -> Phase Clipping / Active-Set -> Latent-Damped Heat -> Mass/Energy Budget"),
        (3.2, 1.2, "#f3e8ff", "#7b2cbf", "Finite-Volume Operators & Linear Solvers", "PrismaticGrid (cart/hex/tri)  |  Matrix-Free Jacobi-PCG (pcg.py)  |  Explicit CSR-PCG (csr.py)"),
        (1.3, 1.4, "#fdecea", "#c0392b", "Unified Compute Backend (backend.py & kernels.py)", "CPU: NumPy / SciPy CSR (Ver A, A+)    <== Same Discretization ==>    GPU: cuSPARSE (B) / CuPy (C) / Fused CUDA RawKernel (D)"),
    ]
    for y, h, fc, ec, title, desc in layers:
        ax2.add_patch(patches.FancyBboxPatch((0.3, y), 9.4, h, boxstyle="round,pad=0.12", facecolor=fc, edgecolor=ec, lw=1.8))
        ax2.text(5.0, y + h * 0.67, title, ha="center", va="center", fontsize=10.2, fontweight="bold", color="#111111")
        ax2.text(5.0, y + h * 0.26, desc, ha="center", va="center", fontsize=7.9, color="#333333")
    for y_arr in (8.3, 6.6, 4.9, 3.2):
        ax2.annotate("", xy=(5.0, y_arr - 0.5), xytext=(5.0, y_arr),
                     arrowprops=dict(arrowstyle="->", color="#555555", lw=1.6))
    ax2.set_title("(b) FrostDescent Modular Software Architecture", fontsize=11.5, fontweight="bold")

    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig_01_grids_and_architecture.png", dpi=220)
    plt.close(fig)
    print("Saved fig_01_grids_and_architecture.png")


if __name__ == "__main__":
    make_fig1()
