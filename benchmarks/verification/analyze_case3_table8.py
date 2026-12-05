#!/usr/bin/env python3
"""
benchmarks/verification/analyze_case3_table8.py
Unified analysis script regenerating Table 8 from the two archived Case 3 history CSVs
(dt = 0.50 s vs. dt = 0.25 s), reporting both the 5%-90% coverage-threshold Avrami fit
and the common-timestamp [60, 90, 120, 150 s] Avrami fit.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve(rel_primary: str, rel_fallback: str) -> Path:
    p = REPO_ROOT / rel_primary
    return p if p.exists() else REPO_ROOT / rel_fallback


def _load_history(path: Path):
    rows = list(csv.DictReader(path.open("r", encoding="utf-8")))
    t = np.array([float(r["t_s"]) for r in rows])
    cov = np.array([float(r["cov_pct"]) for r in rows]) / 100.0
    h = np.array([float(r["h_avg_mm"]) for r in rows])
    m = np.array([float(r["m_g_m2"]) for r in rows])
    q = np.array([float(r["q_w_W_m2"]) for r in rows])
    res = np.array([float(r["mass_rel_err"]) for r in rows]) if "mass_rel_err" in rows[0] else None
    return t, cov, h, m, q, res


def _avrami_fit(t: np.ndarray, cov: np.ndarray, mask: np.ndarray):
    x = np.log(t[mask])
    y = np.log(-np.log(1.0 - cov[mask]))
    n_av, b_av = np.polyfit(x, y, 1)
    y_hat = n_av * x + b_av
    r2 = 1.0 - np.sum((y - y_hat) ** 2) / np.sum((y - y.mean()) ** 2)
    return {
        "n_pts": int(np.sum(mask)),
        "t_pts_s": [float(v) for v in t[mask]],
        "avrami_n": round(float(n_av), 3),
        "r2": round(float(r2), 4),
    }


def analyze_run(path: Path):
    t, cov, h, m, q, res = _load_history(path)
    r_eq_um = np.sqrt(cov * 400.0 / (5.0 * np.pi)) * 1000.0
    m30_90 = (t >= 30.0) & (t <= 90.0)
    v_eq, _ = np.polyfit(t[m30_90], r_eq_um[m30_90], 1)

    mask_thresh = (cov >= 0.05) & (cov <= 0.90) & (t > 0.0)
    mask_common = np.isin(np.round(t, 1), [60.0, 90.0, 120.0, 150.0])

    out = {
        "file": str(path.relative_to(REPO_ROOT)),
        "cov_30s_pct": round(float(cov[np.argmin(np.abs(t - 30.0))] * 100.0), 2),
        "cov_150s_pct": round(float(cov[np.argmin(np.abs(t - 150.0))] * 100.0), 2),
        "cov_180s_pct": round(float(cov[np.argmin(np.abs(t - 180.0))] * 100.0), 2),
        "cov_240s_pct": round(float(cov[np.argmin(np.abs(t - 240.0))] * 100.0), 2),
        "v_eq_30_90_um_s": round(float(v_eq), 2),
        "avrami_5_90_threshold": _avrami_fit(t, cov, mask_thresh),
        "avrami_common_60_150s": _avrami_fit(t, cov, mask_common),
        "h_avg_900s_mm": round(float(h[-1]), 4),
        "m_900s_g_m2": round(float(m[-1]), 2),
        "q_w_900s_W_m2": round(float(q[-1]), 1),
    }
    if res is not None:
        out["mass_rel_err_end"] = float(res[-1])
        out["mass_rel_err_max"] = float(np.max(res))
        out["mass_rel_err_max_t_s"] = float(t[int(np.argmax(res))])
    return out


def main():
    p50 = _resolve("paper/results/phase3_08_history.csv", "reproducibility/results/phase3_08_history.csv")
    p25 = _resolve("paper/cpc/results/case2_100M_dt025_history.csv", "reproducibility/results/case2_100M_dt025_history.csv")
    r50 = analyze_run(p50)
    r25 = analyze_run(p25)
    summary = {"dt_0p50": r50, "dt_0p25": r25}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
