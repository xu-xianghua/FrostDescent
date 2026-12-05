#!/usr/bin/env python3
"""
paper/cpc/scripts/replot_cpc_figures.py
CPU-only figure regeneration from archived JSON/CSV results (requires no GPU):
  - Fig. 6 (fig_verification_v10_v11.png): 3-panel V10 interior MMS + V10b steady-boundary MMS + V11 resolution sensitivity
  - Fig. 9 (fig_phase_d_performance.png): Multi-backend performance, memory scaling & model-based effective stencil bandwidth
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
if _SCRIPT_DIR.name == "cpc_scripts":
    # Running inside exported public repo (reproducibility/cpc_scripts/)
    REPO_ROOT = _SCRIPT_DIR.parents[1]
    RES_DIR = REPO_ROOT / "reproducibility" / "results"
    FIG_DIR = REPO_ROOT / "reproducibility" / "figures"
else:
    REPO_ROOT = _SCRIPT_DIR.parents[2]
    RES_DIR = REPO_ROOT / "paper" / "cpc" / "results"
    FIG_DIR = REPO_ROOT / "paper" / "cpc" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def replot_fig6_v10_v10b_v11():
    with open(RES_DIR / "verification_v10_v11.json", encoding="utf-8") as f:
        d10 = json.load(f)
    with open(RES_DIR / "verification_v3_supplemental.json", encoding="utf-8") as f:
        dsup = json.load(f)

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.8), dpi=240)

    # (a) V10 Interior 3D Variable-Coeff MMS
    ax = axes[0]
    for gt, mk, col, lbl in [
        ("cartesian", "o-", "#1f77b4", "cartesian (p = 1.90)"),
        ("hex_prism", "s--", "#d62728", "hex_prism (p = 1.90)"),
    ]:
        rows = d10["V10_mms_3d"][gt]["rows"]
        dxs = [r["dx_um"] for r in rows]
        errs = [r["rel_l2"] for r in rows]
        ax.loglog(dxs, errs, mk, color=col, lw=2.0, ms=6.2, label=lbl)
    xref = np.array([31.25, 125.0])
    ax.loglog(xref, 7.65e-4 * (xref / 31.25) ** 2, "k:", lw=1.4, label=r"$O(\Delta x^2)$ ref.")
    ax.set_xlabel(r"Nominal spacing $\Delta x$ ($\mu$m)")
    ax.set_ylabel(r"Interior relative $L_2$ error")
    ax.set_title("(a) V10: Interior 3D Variable-Coeff MMS", fontsize=10.2, fontweight="bold")
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(fontsize=8.2)

    # (b) V10b Steady-Boundary 3D MMS (Bulk L2 & Cold-Wall q_w)
    ax = axes[1]
    v10b = dsup["V10b_production_boundary_mms"]
    hs_c = [r["h_char"] for r in v10b["cartesian"]]
    ax.loglog(hs_c, [r["bulk_L2_rel"] for r in v10b["cartesian"]], "o-", color="#1f77b4", lw=2.0, ms=5.8, label=r"cart bulk $L_2$ (p=2.00)")
    ax.loglog(hs_c, [r["q_w_rel_err"] for r in v10b["cartesian"]], "^--", color="#1f77b4", lw=1.8, ms=5.8, label=r"cart wall $q_w$ (p=1.99)")
    hs_h = [r["h_char"] for r in v10b["hex_prism"]]
    ax.loglog(hs_h, [r["bulk_L2_rel"] for r in v10b["hex_prism"]], "s-", color="#d62728", lw=2.0, ms=5.8, label=r"hex bulk $L_2$ (p=1.06)")
    ax.loglog(hs_h, [r["q_w_rel_err"] for r in v10b["hex_prism"]], "d--", color="#d62728", lw=1.8, ms=5.8, label=r"hex wall $q_w$ (p=1.85)")
    href = np.array([0.015625, 0.0625])
    ax.loglog(href, 1.8e-3 * (href / 0.015625) ** 1, "k-.", lw=1.1, alpha=0.7, label=r"$O(h)$ / $O(h^2)$ ref.")
    ax.loglog(href, 3.0e-5 * (href / 0.015625) ** 2, "k:", lw=1.2, alpha=0.7)
    ax.set_xlabel(r"Normalized mesh size $h = 1/n_z$")
    ax.set_ylabel("Relative error")
    ax.set_title(r"(b) V10b: Steady-Boundary 3D MMS ($L_2$ & $q_w$)", fontsize=10.2, fontweight="bold")
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(fontsize=7.5, loc="lower right")

    # (c) V11 Planar Growth Resolution Sensitivity
    ax = axes[2]
    v11_rows = d10["V11_planar_front"]["rows"]
    leg_rows = [r for r in v11_rows if r["surface_area_model"] == "legacy_cell"]
    fix_rows = [r for r in v11_rows if r["surface_area_model"] == "fixed_length"]
    x_dx = [r["dx_um"] for r in leg_rows]
    ax.plot(x_dx, [r["m_g_m2"] for r in leg_rows], "o-", color="#1f77b4", lw=2.0, ms=6.2, label=r"Mass: cell-size $a_{iv}$")
    ax.plot(x_dx, [r["m_g_m2"] for r in fix_rows], "s--", color="#2ca02c", lw=1.8, ms=5.8, label=r"Mass: fixed-length $a_{iv}$")
    ax.set_xlabel(r"Grid spacing $\Delta x$ ($\mu$m, proportional $\Delta t$)")
    ax.set_ylabel(r"Final frost mass $m$ (g/m$^2$)", color="#1f77b4")
    ax.invert_xaxis()
    ax.set_ylim(12.6, 13.3)
    ax.grid(True, ls=":", alpha=0.45)

    ax_r = ax.twinx()
    ax_r.plot(x_dx, [r["h_avg_mm"] for r in leg_rows], "^:", color="#d62728", lw=1.8, ms=6.0, label="Thickness h: cell-size")
    ax_r.plot(x_dx, [r["h_avg_mm"] for r in fix_rows], "v:", color="#ff7f0e", lw=1.8, ms=6.0, label="Thickness h: fixed-length")
    ax_r.set_ylabel("Final thickness h (mm)", color="#d62728")
    ax_r.set_ylim(0.11, 0.19)
    ax.set_title("(c) V11: Planar Growth Resolution Sensitivity", fontsize=10.2, fontweight="bold")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="lower left")

    fig.subplots_adjust(left=0.055, right=0.945, top=0.89, bottom=0.14, wspace=0.28)
    out = FIG_DIR / "fig_verification_v10_v11.png"
    fig.savefig(out, dpi=240)
    plt.close(fig)
    print(f"Saved {out}")


def replot_fig9_performance():
    with open(RES_DIR / "phase_d_performance.json", encoding="utf-8") as f:
        d = json.load(f)

    perf_table = d["expanding_domain_20um"]
    bw_rows = d["stencil_bandwidth_gpu"]
    refine_rows = d["fixed_domain_refinement_1p5mm"]

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=200)

    ax = axes[0, 0]
    styles = {
        "A_cpu_csr": ("s--", "#7f7f7f", "A: CPU CSR-PCG"),
        "Ap_cpu_mf": ("^--", "#8c564b", "A+: CPU Matrix-Free"),
        "B_gpu_csr": ("d-", "#ff7f0e", "B: GPU CSR (host-asm.)"),
        "C_gpu_mf_unfused": ("v-", "#2ca02c", "C: GPU MF Unfused"),
        "D_gpu_mf_fused": ("o-", "#d62728", "D: GPU MF Fused CUDA"),
    }
    for v_name, (mk, col, lbl) in styles.items():
        xs, ys = [], []
        for row in perf_table:
            vr = row["variants"].get(v_name, {})
            if vr.get("status") == "ok":
                xs.append(row["n_cells"] / 1e6)
                ys.append(vr["step_ms_median"])
        if xs:
            ax.loglog(xs, ys, mk, color=col, lw=2.0, ms=6, label=lbl)
    ax.set_xlabel("Control volumes (millions)")
    ax.set_ylabel("Median time per coupled step (ms)")
    ax.set_title("(a) Coupled Step Time Across Backends", fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.2)

    ax = axes[0, 1]
    for v_name, (mk, col, lbl) in [
        ("B_gpu_csr", ("d-", "#ff7f0e", "B: GPU CSR")),
        ("C_gpu_mf_unfused", ("v-", "#2ca02c", "C: GPU MF Unfused")),
        ("D_gpu_mf_fused", ("o-", "#d62728", "D: GPU MF Fused")),
    ]:
        xs, ys = [], []
        for row in perf_table:
            vr = row["variants"].get(v_name, {})
            if vr.get("status") == "ok":
                xs.append(row["n_cells"] / 1e6)
                ys.append(vr["vram_reserved_gib"])
        if xs:
            ax.loglog(xs, ys, mk, color=col, lw=2.0, ms=6, label=lbl)
    ax.axhline(24.0, color="k", ls=":", lw=1.6, label="RTX 4090 24 GiB limit")
    ax.set_xlabel("Control volumes (millions)")
    ax.set_ylabel("End-of-run CuPy pool reserved (GiB)")
    ax.set_title("(b) GPU Memory Footprint vs. Problem Size", fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1, 0]
    ax.semilogx(
        [r["n_cells"] / 1e6 for r in bw_rows],
        [r["eff_bandwidth_gbs_56B_model"] for r in bw_rows],
        "o-", color="#1f77b4", lw=2.2, ms=6, label="Effective BW (56 B/cell traffic model)",
    )
    ax.axhline(1008.0, color="k", ls=":", lw=1.5, label="RTX 4090 theoretical 1,008 GB/s")
    ax.set_xlabel("Control volumes (millions)")
    ax.set_ylabel("Model-based effective stencil BW (GB/s)")
    ax.set_title("(c) Model-based Effective Stencil Bandwidth", fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1, 1]
    dxs = [r["dx_um"] for r in refine_rows]
    ax.plot(dxs, [r["diff_iters"] for r in refine_rows], "o-", lw=2, label="Diffusion PCG iters/step")
    ax.plot(dxs, [r["heat_iters"] for r in refine_rows], "s--", lw=2, label="Heat PCG iters/step")
    ax.invert_xaxis()
    ax.set_xlabel("Nominal grid spacing Δx (μm) [fixed 1.5×1.5×2.0 mm domain]")
    ax.set_ylabel("Mean PCG iterations per step")
    ax.set_title("(d) Fixed-Domain Mesh Refinement: PCG Iteration Growth", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.suptitle(
        "FrostDescent Multi-Backend Performance, Memory Scaling & Effective Stencil Bandwidth",
        fontsize=12.5, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = FIG_DIR / "fig_phase_d_performance.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    replot_fig6_v10_v10b_v11()
    replot_fig9_performance()
