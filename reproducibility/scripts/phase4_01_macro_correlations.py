#!/usr/bin/env python3
"""
phase4_01_macro_correlations.py
论文 P1 零 GPU 耗时理论升华分析：
汇集 Phase 3A (8 组热力学图谱) 与 Phase 3C (2500 万单元) 的全部稳态 3D 宏观反算有效导热数据，
建立 3D 宏观有效导热系数 k_macro(ρ_eff) 与 Yonko-Sepsy (1967) 关联式的定量映射及 R² 评估，
同时拟合 3D 霜层整体等效热阻 R_frost 与无量纲驱动参数的回归规律。

输出固定写入：
- paper/figures/phase4_01_macro_correlations.png
- paper/results/phase4_01_regression.json
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = REPO_ROOT / "paper"


def yonko_sepsy_k(rho):
    return 0.02422 + 7.214e-4 * rho + 1.1797e-6 * (rho ** 2)


def main():
    res_dir = PAPER_DIR / "results"
    fig_dir = PAPER_DIR / "figures"

    with (res_dir / "phase3_02_summary.json").open("r", encoding="utf-8") as fp:
        p3a = json.load(fp)
    with (res_dir / "phase3_04_summary.json").open("r", encoding="utf-8") as fp:
        p3c = json.load(fp)
    with (res_dir / "phase3_03_summary.json").open("r", encoding="utf-8") as fp:
        p3b = json.load(fp)

    # 汇总 3A + 3C (共 9 组 t=900 s 数据点)
    pts = list(p3a) + [{
        "case_id": "Phase3C_10mm_25M",
        "T_wall_C": p3c["T_wall_C"],
        "T_amb_C": p3c["T_amb_C"],
        "rh_amb": p3c["rh_amb"],
        "h_conv_W_m2K": p3c["h_conv"],
        "h_avg_mm": p3c["final"]["h_avg_mm"],
        "rho_eff_kg_m3": p3c["final"]["rho_eff_kg_m3"],
        "q_w_final_W_m2": p3c["final"]["q_w_W_m2"],
        "R_frost_m2K_W": (p3c["final"]["Ts_C"] - p3c["T_wall_C"]) / p3c["final"]["q_w_W_m2"],
        "k_macro_W_mK": p3c["final"]["k_macro_W_mK"],
    }]

    rhos = np.array([p["rho_eff_kg_m3"] for p in pts])
    ks = np.array([p["k_macro_W_mK"] for p in pts])
    k_ys = yonko_sepsy_k(rhos)

    # 二次多项式回归与单比例 Yonko-Sepsy 修正拟合
    c_scale = float(np.dot(k_ys, ks) / np.dot(k_ys, k_ys))
    k_scaled = c_scale * k_ys
    r2_ys = float(1.0 - np.sum((ks - k_ys) ** 2) / np.sum((ks - np.mean(ks)) ** 2))
    r2_scaled = float(1.0 - np.sum((ks - k_scaled) ** 2) / np.sum((ks - np.mean(ks)) ** 2))
    mape_ys = float(np.mean(np.abs(ks - k_ys) / k_ys) * 100.0)
    mape_scaled = float(np.mean(np.abs(ks - k_scaled) / ks) * 100.0)

    # 直接二次回归 k_3D = a + b*rho
    coef_lin = np.polyfit(rhos, ks, 1)
    k_lin = np.polyval(coef_lin, rhos)
    r2_lin = float(1.0 - np.sum((ks - k_lin) ** 2) / np.sum((ks - np.mean(ks)) ** 2))

    # 3B-dry N0 抑霜指数汇总
    s_3b = [r for r in p3b if r["regime"] == "strong" and r["N0_per_mm2"] != "inf"]
    n0_s = np.array([r["N0_per_mm2"] for r in s_3b])
    dm_s = np.array([r["dm_vs_1d_pct"] for r in s_3b])

    out_summary = {
        "n_points_900s": len(pts),
        "yonko_sepsy_direct_R2": round(r2_ys, 4),
        "yonko_sepsy_direct_MAPE_pct": round(mape_ys, 2),
        "scale_factor_over_YS67": round(c_scale, 4),
        "scaled_YS67_R2": round(r2_scaled, 4),
        "scaled_YS67_MAPE_pct": round(mape_scaled, 2),
        "linear_fit_slope": round(float(coef_lin[0]), 6),
        "linear_fit_intercept": round(float(coef_lin[1]), 5),
        "linear_fit_R2": round(r2_lin, 4),
    }
    with (res_dir / "phase4_01_regression.json").open("w", encoding="utf-8") as fp:
        json.dump(out_summary, fp, indent=2, ensure_ascii=False)

    print("=== Phase 4.1 (P1): 全量 3D 宏观有效导热与热阻关联式回归 ===")
    print(f"  1) vs Yonko & Sepsy (1967) 直接对比: R²={r2_ys:.4f}, MAPE={mape_ys:.2f}%")
    print(f"  2) k_3D ≈ {c_scale:.3f} * k_YS67(ρ): R²={r2_scaled:.4f}, MAPE={mape_scaled:.2f}%")
    print(f"  3) 线性拟合 k_3D = {coef_lin[1]:.5f} + {coef_lin[0]:.5e} * ρ_eff: R²={r2_lin:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8), constrained_layout=True)

    rho_grid = np.linspace(38.0, 90.0, 100)
    axes[0].plot(rho_grid, yonko_sepsy_k(rho_grid), "k--", lw=1.8, label="Yonko & Sepsy (1967)")
    axes[0].plot(rho_grid, c_scale * yonko_sepsy_k(rho_grid), "b-", lw=2.0, label=f"{c_scale:.3f} × k_YS67 (R²={r2_scaled:.3f}, MAPE={mape_scaled:.1f}%)")
    axes[0].plot(rho_grid, np.polyval(coef_lin, rho_grid), "r:", lw=2.0, label=f"Linear Fit (R²={r2_lin:.3f})")
    axes[0].scatter(rhos[:-1], ks[:-1], s=75, color="tab:orange", zorder=5, label="Phase 3A (1.5mm, 8 cases)")
    axes[0].scatter([rhos[-1]], [ks[-1]], s=120, marker="*", color="tab:green", zorder=6, label="Phase 3C (10mm, 25M cells)")
    axes[0].set_title("(a) 3D Effective Conductivity Scaling Law k_macro(ρ_eff)")
    axes[0].set_xlabel("Effective Frost Density ρ_eff (kg/m³)")
    axes[0].set_ylabel("Macroscopic Conductivity k_macro (W/(m·K))")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.0)

    # (b) 相对热阻对比: 3D 表面热阻 R_frost vs 无量纲驱动指标 (h_avg / rho_eff)
    r_vals = np.array([p["R_frost_m2K_W"] * 1000.0 for p in pts])  # K·m²/kW or 1e-3 m²K/W
    h_over_k_lin = (np.array([p["h_avg_mm"] * 1e-3 for p in pts]) / np.polyval(coef_lin, rhos)) * 1000.0
    lim = max(float(np.max(r_vals)), float(np.max(h_over_k_lin))) * 1.1
    xs = np.linspace(0, lim, 50)
    axes[1].plot(xs, xs, "k--", lw=1.2, label="1:1 Parity")
    axes[1].fill_between(xs, 0.9 * xs, 1.1 * xs, color="lightgreen", alpha=0.3, label="±10% Band")
    axes[1].scatter(h_over_k_lin, r_vals, s=80, color="tab:blue", zorder=5, label="3D Simulation R_frost")
    axes[1].set_title("(b) Frost Thermal Resistance Prediction: R_frost vs. h_avg / k_fit")
    axes[1].set_xlabel("Predicted h_avg / k_fit (10⁻³ m²·K/W)")
    axes[1].set_ylabel("3D Simulated R_frost (10⁻³ m²·K/W)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.2)

    fig.suptitle("Phase 4.1: Unified Macroscopic Conductivity & Thermal Resistance Scaling Across All 3D Dry-Growth Runs", fontsize=11.5)
    out_png = fig_dir / "phase4_01_macro_correlations.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Phase 4.1 图件已保存至: {out_png}", flush=True)


if __name__ == "__main__":
    main()
