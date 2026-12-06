#!/usr/bin/env python3
"""
paper/cpc/scripts/make_cpc_schematics.py
Generate standalone publication-quality schematic figures for the FrostDescent CPC manuscript:
  - paper/cpc/figures/fig_01_prismatic_grids.png:
      (a) Cartesian 4-neighbor planar stencil (Kx, Ky)
      (b) odd-r hexagonal-prism 6-neighbor planar stencil (Ke, Kn_same, Kn_diag)
  - paper/cpc/figures/fig_02_software_architecture.png:
      FrostDescent layered modular software architecture & unified CPU/GPU compute backend
"""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
_SCRIPT_DIR = Path(__file__).resolve().parent
if _SCRIPT_DIR.name == "cpc_scripts":
    REPO_ROOT = _SCRIPT_DIR.parents[1]
    FIG_DIR = REPO_ROOT / "reproducibility" / "figures"
else:
    REPO_ROOT = _SCRIPT_DIR.parents[2]
    FIG_DIR = REPO_ROOT / "paper" / "cpc" / "figures"

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def make_fig1_grids():
    """Fig. 1: Side-by-side Cartesian vs. odd-r hex_prism planar stencil layouts."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.6), dpi=240,
        gridspec_kw={"width_ratios": [0.92, 1.08], "wspace": 0.12},
    )

    # ------------------------------------------------------------------
    # (a) Cartesian 4-neighbor planar stencil
    # ------------------------------------------------------------------
    ax1.set_aspect("equal")
    for j in range(4):
        for i in range(4):
            is_center = (i == 1 and j == 1)
            is_nbr = (j == 1 and i in (0, 2)) or (i == 1 and j in (0, 2))
            fc = "#d6e9ff" if is_center else ("#e8f6e8" if is_nbr else "#f7f9fc")
            ec = "#1f77b4" if is_center else ("#2ca02c" if is_nbr else "#9aa8b8")
            lw = 2.4 if is_center else (1.7 if is_nbr else 1.0)
            ax1.add_patch(patches.Rectangle((i, j), 1.0, 1.0, facecolor=fc, edgecolor=ec, lw=lw))
            ax1.text(
                i + 0.5, j + 0.5, f"({j},{i})", ha="center", va="center",
                fontsize=10.5, fontweight="bold" if is_center else "medium",
                color="#0b3d91" if is_center else "#1f2d3d",
            )

    cx0, cy0 = 1.5, 1.5
    cart_nbrs = [
        (0.5, 1.5, None, (0.0, 0.0)),
        (2.5, 1.5, "Kx", (0.0, 0.17)),
        (1.5, 0.5, None, (0.0, 0.0)),
        (1.5, 2.5, "Ky", (0.24, 0.0)),
    ]
    for nx, ny, lbl, (ox, oy) in cart_nbrs:
        sx, sy = 0.26 * nx + 0.74 * cx0, 0.26 * ny + 0.74 * cy0
        ex, ey = 0.68 * nx + 0.32 * cx0, 0.68 * ny + 0.32 * cy0
        ax1.annotate(
            "", xy=(ex, ey), xytext=(sx, sy),
            arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=1.8, mutation_scale=12),
        )
        if lbl is not None:
            mx, my = 0.50 * (sx + ex) + ox, 0.50 * (sy + ey) + oy
            ax1.text(
                mx, my, lbl, ha="center", va="center", fontsize=9.0,
                fontweight="bold", color="#922b21",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#e6b0aa", lw=0.8, alpha=0.94),
            )

    for j in range(4):
        ax1.text(-0.18, j + 0.5, f"j={j}", ha="right", va="center", fontsize=9.2, color="#4a5568", fontweight="bold")
    ax1.set_xlim(-0.60, 4.15)
    ax1.set_ylim(-0.20, 4.20)
    ax1.axis("off")
    ax1.set_title("(a) Cartesian Planar Stencil (4 lateral + 2 vertical)", fontsize=11.6, fontweight="bold", pad=10)

    # ------------------------------------------------------------------
    # (b) Odd-r hex_prism 6-neighbor planar stencil
    # ------------------------------------------------------------------
    ax2.set_aspect("equal")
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
            ec = "#1f77b4" if is_center else ("#2ca02c" if is_nbr else "#9aa8b8")
            lw = 2.4 if is_center else (1.7 if is_nbr else 1.0)
            ax2.add_patch(patches.Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=lw))
            ax2.text(
                cx, cy, f"({j},{i})", ha="center", va="center",
                fontsize=10.5, fontweight="bold" if is_center else "medium",
                color="#0b3d91" if is_center else "#1f2d3d",
            )

    cx0, cy0 = 1.5 * d, 1.0 * dy
    hex_nbrs = [
        (0.5 * d, 1.0 * dy, None, (0.0, 0.0)),
        (2.5 * d, 1.0 * dy, "Ke", (0.0, 0.16)),
        (1.0 * d, 0.0 * dy, None, (0.0, 0.0)),
        (2.0 * d, 0.0 * dy, None, (0.0, 0.0)),
        (1.0 * d, 2.0 * dy, "Kn_same", (-0.36, 0.05)),
        (2.0 * d, 2.0 * dy, "Kn_diag", (0.36, 0.05)),
    ]
    for nx, ny, lbl, (ox, oy) in hex_nbrs:
        sx, sy = 0.25 * nx + 0.75 * cx0, 0.25 * ny + 0.75 * cy0
        ex, ey = 0.68 * nx + 0.32 * cx0, 0.68 * ny + 0.32 * cy0
        ax2.annotate(
            "", xy=(ex, ey), xytext=(sx, sy),
            arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=1.8, mutation_scale=12),
        )
        if lbl is not None:
            mx, my = 0.50 * (sx + ex) + ox, 0.50 * (sy + ey) + oy
            ax2.text(
                mx, my, lbl, ha="center", va="center", fontsize=8.8,
                fontweight="bold", color="#922b21",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#e6b0aa", lw=0.8, alpha=0.94),
            )

    for j in range(4):
        ax2.text(-0.62, j * dy, f"j={j}", ha="right", va="center", fontsize=9.2, color="#4a5568", fontweight="bold")
    ax2.set_xlim(-1.05, 4.15)
    ax2.set_ylim(-0.68, 3.30)
    ax2.axis("off")
    ax2.set_title("(b) odd-r Hexagonal-Prism Stencil (6 lateral + 2 vertical)", fontsize=11.6, fontweight="bold", pad=10)

    fig.subplots_adjust(left=0.03, right=0.985, top=0.90, bottom=0.03)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "fig_01_prismatic_grids.png"
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_fig2_architecture():
    """Fig. 2: Standalone FrostDescent layered modular software architecture."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(10.2, 7.3), dpi=240)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 11.15)
    ax.axis("off")

    top_layers = [
        (
            9.45, 1.32, "#e8f1fb", "#1f77b4",
            "Application, Configuration & CLI Layer",
            "TOML config (config.py)  |  CLI (frostdescent run)\nRun manifests, checkpoints & post-processing (simulation.py, postprocess.py)",
        ),
        (
            7.35, 1.32, "#eaf7ea", "#2ca02c",
            "Mesoscale Physics Layer (Pluggable Registries — physics/)",
            "conductivity (VRH / EMT / Maxwell)  |  diffusivity (Bruggeman)\nkinetics (a_iv, water/ice sat.)  |  front (Hermes)  |  boundary (headspace)",
        ),
        (
            5.25, 1.32, "#fff4e5", "#e67e22",
            "Time-Stepping & Conservation Engine (simulation.py)",
            "Semi-implicit vapor diffusion  ->  phase clipping / optional active-set\nLatent-damped heat conduction  ->  global water mass accounting",
        ),
        (
            3.15, 1.32, "#f3e8ff", "#7b2cbf",
            "Finite-Volume Operators & Linear Solvers (grid.py, operators.py, linalg/)",
            "PrismaticGrid (cartesian / hex_prism / tri_prism)\nMatrix-free Jacobi-PCG (pcg.py)  |  Explicit CSR-PCG (csr.py)",
        ),
    ]

    for y, h, fc, ec, title, desc in top_layers:
        ax.add_patch(
            patches.FancyBboxPatch(
                (0.25, y), 9.50, h,
                boxstyle="round,pad=0.08,rounding_size=0.14",
                facecolor=fc, edgecolor=ec, lw=1.9,
            )
        )
        ax.text(5.0, y + h * 0.76, title, ha="center", va="center", fontsize=11.0, fontweight="bold", color="#111827")
        ax.text(5.0, y + h * 0.29, desc, ha="center", va="center", fontsize=9.2, color="#2d3748", linespacing=1.34)

    # Bottom layer: Unified Compute Backend with side-by-side CPU & GPU cards
    y_bot, h_bot = 0.35, 2.02
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.25, y_bot), 9.50, h_bot,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor="#fdecea", edgecolor="#c0392b", lw=1.9,
        )
    )
    ax.text(5.0, y_bot + h_bot * 0.84, "Unified Compute Backend (backend.py & kernels.py)",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color="#111827")

    ax.add_patch(
        patches.FancyBboxPatch(
            (0.48, y_bot + 0.16), 3.65, 1.14,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor="#ffffff", edgecolor="#c0392b", lw=1.2,
        )
    )
    ax.text(2.305, y_bot + 0.96, "CPU Backend (NumPy / SciPy)", ha="center", va="center",
            fontsize=9.4, fontweight="bold", color="#7b241c")
    ax.text(2.305, y_bot + 0.48, "SciPy CSR-PCG (A)\nNumPy Matrix-Free (A+)", ha="center", va="center",
            fontsize=8.9, color="#333333", linespacing=1.30)

    ax.add_patch(
        patches.FancyBboxPatch(
            (5.87, y_bot + 0.16), 3.65, 1.14,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor="#ffffff", edgecolor="#c0392b", lw=1.2,
        )
    )
    ax.text(7.695, y_bot + 0.96, "GPU Backend (CuPy / CUDA)", ha="center", va="center",
            fontsize=9.4, fontweight="bold", color="#7b241c")
    ax.text(7.695, y_bot + 0.48, "cuSPARSE CSR (B, B_dev) | Unfused (C)\nFused CUDA RawKernel (D)", ha="center", va="center",
            fontsize=8.9, color="#333333", linespacing=1.30)

    ax.annotate(
        "", xy=(5.80, y_bot + 0.72), xytext=(4.20, y_bot + 0.72),
        arrowprops=dict(arrowstyle="<->", color="#922b21", lw=1.6, mutation_scale=11),
    )
    ax.text(5.0, y_bot + 1.02, "Identical\nDiscretization", ha="center", va="center",
            fontsize=8.4, fontweight="bold", color="#922b21", linespacing=1.14)

    for y_start, y_end in [(9.33, 8.79), (7.23, 6.69), (5.13, 4.59), (3.03, 2.49)]:
        ax.annotate(
            "", xy=(5.0, y_end), xytext=(5.0, y_start),
            arrowprops=dict(arrowstyle="-|>", color="#4a5568", lw=2.0, mutation_scale=14),
        )

    ax.set_title("FrostDescent Layered Modular Software Architecture", fontsize=12.4, fontweight="bold", pad=10)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.02)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "fig_03_software_architecture.png"
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_fig2_workflow():
    """Fig. 2: Complete semi-implicit coupled time-stepping flowchart (including optional active-set loop)."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=240)
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, title, desc=None, title_fs=9.6, desc_fs=8.3):
        ax.add_patch(
            patches.FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.06,rounding_size=0.14",
                facecolor=fc, edgecolor=ec, lw=1.8,
            )
        )
        if desc:
            ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
                    fontsize=title_fs, fontweight="bold", color="#111827")
            ax.text(x + w / 2, y + h * 0.28, desc, ha="center", va="center",
                    fontsize=desc_fs, color="#2d3748", linespacing=1.26)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=title_fs, fontweight="bold", color="#111827")

    def arrow(x1, y1, x2, y2, color="#4a5568", lw=1.7):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=12),
        )

    # Top row (left -> right): Steps 0, 1, 2
    box(0.25, 4.95, 2.55, 1.25, "#e8f1fb", "#1f77b4",
        "0. Initialize ($t = 0$)",
        r"PrismaticGrid, seeds $\phi^0$," + "\n" + r"steady $T^0$, ambient $\rho_v^0$")
    box(3.35, 4.95, 3.85, 1.25, "#eaf7ea", "#2ca02c",
        r"1. Explicit State & Closures (at $t^n$)",
        r"Headspace $l_{\mathrm{gap}}^n$, active front mask," + "\n" + r"$D_{\mathrm{eff}}^n,\, k_{\mathrm{eff}}^n,\, c_i^n,\, \rho_{\mathrm{sat}}(T^n)$")
    box(7.75, 4.95, 3.95, 1.25, "#fff4e5", "#e67e22",
        "2. Implicit Vapor Solve (PCG)",
        r"Assemble SPD $\mathbf{A}_v^n(c_i^n)$, RHS $\mathbf{b}_v^n$" + "\n" + r"Solve $\mathbf{A}_v^n \rho_v^{n+1} = \mathbf{b}_v^n$")

    arrow(2.88, 5.57, 3.28, 5.57)
    arrow(7.28, 5.57, 7.68, 5.57)

    # Middle-right: Optional active-set decision diamond
    cx, cy, dw, dh = 9.72, 3.42, 1.85, 0.72
    diamond = patches.Polygon(
        [(cx, cy + dh), (cx + dw, cy), (cx, cy - dh), (cx - dw, cy)],
        closed=True, facecolor="#fdecea", edgecolor="#c0392b", lw=1.8,
    )
    ax.add_patch(diamond)
    ax.text(cx, cy, "exact_active_set\n& bound violation?", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="#7b241c", linespacing=1.18)

    arrow(9.72, 4.88, 9.72, 4.18)

    # Active-set feedback loop (Yes branch -> left box -> back up to Step 2)
    box(4.25, 2.86, 3.15, 1.12, "#fdf2f2", "#c0392b",
        r"Active-Set Pass ($\leq 5$)",
        r"Set $c_i = 0$ on violating cells," + "\n" + r"fix feasible $\dot{m}_i$, update $\mathbf{A}_v / \mathbf{b}_v$",
        title_fs=9.1, desc_fs=8.2)
    arrow(7.84, 3.42, 7.47, 3.42, color="#c0392b")
    ax.text(7.66, 3.60, "Yes", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#c0392b")

    # Orthogonal connector from Active-Set Pass back up to Step 2
    ax.plot([5.82, 5.82, 8.65, 8.65], [4.04, 4.52, 4.52, 4.88], color="#c0392b", lw=1.6)
    ax.annotate("", xy=(8.65, 4.90), xytext=(8.65, 4.78),
                arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=1.6, mutation_scale=11))

    # Bottom row (right -> left): Steps 3, 4, 5
    box(7.75, 0.65, 3.95, 1.32, "#f3e8ff", "#7b2cbf",
        "3. Bounded Phase Rate & Damping",
        r"Clip $\dot{m}_i \rightarrow S_{T,i} = \dot{m}_i L_{\mathrm{subl}}$," + "\n" + r"$\Delta\phi_i$, and latent damping $d_{T,i}^n$")
    arrow(9.72, 2.68, 9.72, 2.04)
    ax.text(9.92, 2.38, "No (or default False)", ha="left", va="center", fontsize=8.3, fontweight="bold", color="#2d3748")

    box(3.35, 0.65, 3.85, 1.32, "#fff4e5", "#e67e22",
        "4. Implicit Heat Solve (PCG)",
        r"Assemble SPD $\mathbf{A}_T^n(d_T^n,\, K_{\mathrm{bnd}}^n)$" + "\n" + r"Solve $\mathbf{A}_T^n T^{n+1} = \mathbf{b}_T^n$")
    arrow(7.68, 1.31, 7.28, 1.31)

    box(0.25, 0.65, 2.55, 1.32, "#e8f1fb", "#1f77b4",
        "5. Advance & Record",
        r"$\phi^{n+1} = \mathrm{clip}(\phi^n + \Delta\phi)$" + "\n" + r"Mass/heat budget, $t \leftarrow t + \Delta t$")
    arrow(3.28, 1.31, 2.88, 1.31)

    # Time-loop arrow from Step 5 back up to Step 1
    ax.plot([1.52, 1.52, 3.08, 3.08, 3.30], [2.04, 3.42, 3.42, 5.20, 5.20], color="#1f77b4", lw=1.7, ls="--")
    ax.annotate("", xy=(3.31, 5.20), xytext=(3.18, 5.20),
                arrowprops=dict(arrowstyle="-|>", color="#1f77b4", lw=1.7, mutation_scale=12))
    ax.text(1.65, 3.56, "Next step\n" + r"($t < t_{\mathrm{end}}$)", ha="left", va="bottom",
            fontsize=8.6, fontweight="bold", color="#1f77b4", linespacing=1.18)

    ax.set_title("FrostDescent Semi-Implicit Coupled Time-Stepping Flowchart", fontsize=12.4, fontweight="bold", pad=8)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.02)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "fig_02_timestep_workflow.png"
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_front_activation_schematic():
    """Schematic of mesoscale front-advancement active-cell classification on odd-r hex_prism."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax, ax_leg) = plt.subplots(
        1, 2, figsize=(13.2, 5.8), dpi=240,
        gridspec_kw={"width_ratios": [1.38, 1.0], "wspace": 0.04},
    )

    ny, nx = 5, 6
    phi_crit = 0.05
    eps = 1e-6

    # Representative 2D planar slice (j=0..4, i=0..5) illustrating all 6 cell states
    phi = np.zeros((ny, nx), dtype=float)
    # pure_frost core (phi >= 1 - eps)
    phi[0, 0] = 1.00
    phi[0, 1] = 1.00
    phi[1, 0] = 1.00
    phi[2, 0] = 1.00  # touches pure_gas (3,0) -> active pure_frost
    # mature is_mixed (phi >= phi_crit) -> active & activates neighbor pure_gas
    phi[0, 2] = 0.25
    phi[1, 1] = 0.35
    phi[1, 2] = 0.12
    phi[2, 1] = 0.20
    phi[2, 2] = 0.08
    # immature is_mixed (eps < phi < phi_crit) -> active, but CANNOT activate neighbor pure_gas
    phi[0, 3] = 0.02
    phi[1, 3] = 0.03
    phi[2, 3] = 0.01

    def hex_neighbors(j, i):
        if j % 2 == 0:
            cand = [(j, i - 1), (j, i + 1), (j - 1, i), (j + 1, i), (j - 1, i - 1), (j + 1, i - 1)]
        else:
            cand = [(j, i - 1), (j, i + 1), (j - 1, i), (j + 1, i), (j - 1, i + 1), (j + 1, i + 1)]
        return [(nj, ni) for nj, ni in cand if 0 <= nj < ny and 0 <= ni < nx]

    # Exact classification matching frostdescent/physics/front.py line 154:
    # mask = is_mixed | (pure_gas & has_src) | (pure_frost & has_gas)
    pure_gas = phi <= eps
    pure_frost = phi >= 1.0 - eps
    is_mixed = (~pure_gas) & (~pure_frost)
    is_src = phi >= phi_crit

    has_src = np.zeros((ny, nx), dtype=bool)
    has_gas = np.zeros((ny, nx), dtype=bool)
    for j in range(ny):
        for i in range(nx):
            nbrs = hex_neighbors(j, i)
            has_src[j, i] = any(is_src[nj, ni] for nj, ni in nbrs)
            has_gas[j, i] = any(pure_gas[nj, ni] for nj, ni in nbrs)

    active = is_mixed | (pure_gas & has_src) | (pure_frost & has_gas)

    d = 1.0
    dy = np.sqrt(3) / 2.0 * d
    R = d / np.sqrt(3)

    def center(j, i):
        return i * d + (0.5 * d if j % 2 == 1 else 0.0), j * dy

    ax.set_aspect("equal")
    angs = np.deg2rad(np.arange(30, 390, 60))

    for j in range(ny):
        for i in range(nx):
            cx, cy = center(j, i)
            pts = np.column_stack([cx + R * np.cos(angs), cy + R * np.sin(angs)])
            val = phi[j, i]
            is_act = active[j, i]

            if pure_frost[j, i]:
                fc = "#2f6da8"
                txt_col = "white"
                sub = "Active" if is_act else "Inactive"
            elif is_mixed[j, i] and val >= phi_crit:
                fc = "#7bb7e8"
                txt_col = "#0b2545"
                sub = r"$\geq \phi_{\mathrm{crit}}$"
            elif is_mixed[j, i]:
                fc = "#d2eafc"
                txt_col = "#0b3d91"
                sub = r"$< \phi_{\mathrm{crit}}$"
            elif is_act:
                fc = "#ffe299"
                txt_col = "#7a3b00"
                sub = "Active"
            else:
                fc = "#f4f6f9"
                txt_col = "#5c6b7a"
                sub = "Inactive"

            ec = "#d62728" if is_act else "#9aa8b8"
            lw = 2.5 if is_act else 1.0
            zord = 3 if is_act else 1

            ax.add_patch(patches.Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=lw, zorder=zord))
            # Subtle inner dashed ring for immature mixed cells (< phi_crit)
            if is_mixed[j, i] and val < phi_crit:
                pts_in = np.column_stack([cx + 0.80 * R * np.cos(angs), cy + 0.80 * R * np.sin(angs)])
                ax.add_patch(patches.Polygon(pts_in, closed=True, facecolor="none", edgecolor="#2b6cb0", lw=1.0, ls="--", zorder=zord + 0.2))

            ax.text(
                cx, cy + 0.11, f"{val:.2f}", ha="center", va="center",
                fontsize=9.6, fontweight="bold", color=txt_col, zorder=zord + 1,
            )
            ax.text(
                cx, cy - 0.17, sub, ha="center", va="center",
                fontsize=7.3, fontweight="bold" if is_act else "normal",
                color=txt_col, zorder=zord + 1,
            )

    # Mechanism callout arrows
    def draw_arrow(p1, p2, color, ls="-", blocked=False):
        x1, y1 = center(*p1)
        x2, y2 = center(*p2)
        sx, sy = 0.30 * x2 + 0.70 * x1, 0.30 * y2 + 0.70 * y1
        ex, ey = 0.70 * x2 + 0.30 * x1, 0.70 * y2 + 0.30 * y1
        ax.annotate(
            "", xy=(ex, ey), xytext=(sx, sy),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=2.0, ls=ls, mutation_scale=13),
            zorder=8,
        )
        if blocked:
            mx, my = 0.50 * (sx + ex), 0.50 * (sy + ey)
            ax.text(
                mx, my, "✕", ha="center", va="center", fontsize=11.5, fontweight="bold",
                color="#c0392b", zorder=9,
                bbox=dict(boxstyle="circle,pad=0.05", fc="white", ec="none", alpha=0.85),
            )

    # Activation from pure_frost (2,0) -> (3,0) and mature mixed (2,1) -> (3,1)
    draw_arrow((2, 0), (3, 0), "#1e8449")
    draw_arrow((2, 1), (3, 1), "#1e8449")
    draw_arrow((2, 2), (3, 2), "#1e8449")
    # Blocked propagation from immature mixed (< phi_crit) -> pure_gas
    draw_arrow((1, 3), (1, 4), "#7f8c8d", ls="--", blocked=True)
    draw_arrow((2, 3), (3, 3), "#7f8c8d", ls="--", blocked=True)

    # Row labels (uniformly left-aligned)
    for j in range(ny):
        ax.text(-0.68, j * dy, f"j={j}", ha="right", va="center", fontsize=8.4, color="#4a5568", fontweight="bold")

    ax.set_xlim(-1.05, 6.20)
    ax.set_ylim(-0.78, (ny - 1) * dy + 0.78)
    ax.axis("off")
    ax.set_title(
        r"Odd-r hex_prism Slice (Example $\phi_{\mathrm{crit}} = 0.05$; numbers show $\phi^n$)",
        fontsize=11.0, fontweight="bold", pad=8,
    )

    # ------------------------------------------------------------------
    # Right panel: Clean Legend Only (rules detailed in Section 2.2 text)
    # ------------------------------------------------------------------
    ax_leg.set_xlim(0, 10)
    ax_leg.set_ylim(0, 10)
    ax_leg.axis("off")

    ax_leg.add_patch(patches.FancyBboxPatch(
        (0.15, 0.75), 9.65, 8.55, boxstyle="round,pad=0.15,rounding_size=0.22",
        facecolor="#fbfcfe", edgecolor="#cbd5e0", lw=1.1,
    ))
    ax_leg.text(0.48, 8.92, "Cell State & Active Legend", fontsize=10.6, fontweight="bold", color="#1a202c")

    legend_items = [
        ("#2f6da8", "#9aa8b8", 1.1, False, "pure_frost (Inactive)", r"$\phi \geq 1-10^{-6}$, no pure_gas neighbor"),
        ("#2f6da8", "#d62728", 2.4, False, "pure_frost (Active)", r"$\phi \geq 1-10^{-6}$, $\geq 1$ pure_gas neighbor"),
        ("#7bb7e8", "#d62728", 2.4, False, r"is_mixed, $\phi \geq \phi_{\mathrm{crit}}$ (Active)", r"Densifies & triggers adjacent pure_gas"),
        ("#d2eafc", "#d62728", 2.4, True,  r"is_mixed, $\phi < \phi_{\mathrm{crit}}$ (Active)", r"Densifies; cannot trigger adjacent pure_gas"),
        ("#ffe299", "#d62728", 2.4, False, "pure_gas (Active front)", r"$\phi \leq 10^{-6}$, $\geq 1$ nbr has $\phi \geq \phi_{\mathrm{crit}}$"),
        ("#f4f6f9", "#9aa8b8", 1.1, False, "pure_gas (Inactive)", r"$\phi \leq 10^{-6}$, all nbrs have $\phi < \phi_{\mathrm{crit}}$"),
    ]

    r_leg = 0.36
    y_top = 8.10
    y_step = 0.96
    for idx, (fc, ec, lw, dashed_in, title, desc) in enumerate(legend_items):
        yc = y_top - idx * y_step
        xc = 0.85
        pts_l = np.column_stack([xc + r_leg * np.cos(angs), yc + r_leg * np.sin(angs)])
        ax_leg.add_patch(patches.Polygon(pts_l, closed=True, facecolor=fc, edgecolor=ec, lw=lw))
        if dashed_in:
            pts_li = np.column_stack([xc + 0.76 * r_leg * np.cos(angs), yc + 0.76 * r_leg * np.sin(angs)])
            ax_leg.add_patch(patches.Polygon(pts_li, closed=True, facecolor="none", edgecolor="#2b6cb0", lw=0.9, ls="--"))
        ax_leg.text(1.48, yc + 0.16, title, ha="left", va="center", fontsize=9.0, fontweight="bold", color="#1a202c")
        ax_leg.text(1.48, yc - 0.20, desc, ha="left", va="center", fontsize=8.0, color="#4a5568")

    # Divider line + compact symbol legend
    ax_leg.plot([0.45, 9.50], [2.72, 2.72], color="#cbd5e0", lw=0.9)

    # Red outline indicator
    ax_leg.plot([0.52, 1.18], [2.20, 2.20], color="#d62728", lw=2.6)
    ax_leg.text(1.48, 2.20, r"Red outline: active cell ($c_i > 0$)", ha="left", va="center", fontsize=8.4, fontweight="bold", color="#1a202c")

    # Green activation arrow indicator
    ax_leg.annotate(
        "", xy=(1.22, 1.62), xytext=(0.50, 1.62),
        arrowprops=dict(arrowstyle="-|>", color="#1e8449", lw=2.0, mutation_scale=12),
    )
    ax_leg.text(1.48, 1.62, r"Front activation ($\phi \geq \phi_{\mathrm{crit}}$)", ha="left", va="center", fontsize=8.4, color="#2d3748")

    # Blocked arrow indicator
    ax_leg.annotate(
        "", xy=(1.22, 1.08), xytext=(0.50, 1.08),
        arrowprops=dict(arrowstyle="-|>", color="#7f8c8d", lw=1.8, ls="--", mutation_scale=11),
    )
    ax_leg.text(0.84, 1.08, "✕", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#c0392b",
                bbox=dict(boxstyle="circle,pad=0.04", fc="#fbfcfe", ec="none"))
    ax_leg.text(1.48, 1.08, r"Activation blocked ($\phi < \phi_{\mathrm{crit}}$)", ha="left", va="center", fontsize=8.4, color="#2d3748")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.03)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "fig_front_activation_hex.png"
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    make_fig1_grids()
    make_fig2_workflow()
    make_fig2_architecture()
    make_front_activation_schematic()
