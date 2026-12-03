#!/usr/bin/env python3
"""
test_gpu_solver.py
frostdescent 回归验证套件：
1. 封闭绝湿域严格质量守恒校验（rel_err < 1e-10）
2. 50 μm 3D 冷壁面基线与 CPU FrostSolver 参考值对标（< 0.5% 偏差）
3. Hayashi 温度相关前沿闭合与 0°C 结霜截断校验
"""

import os
import sys
import numpy as np

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cupy as cp
from frostdescent import GPUBoxFrostSolver
from cases.cold_wall_3d import ColdWall3DConfig, build_initial_phi


def test_closed_domain_mass_conservation():
    print("\n=== 1. 封闭绝湿域严格质量守恒测试 ===")
    # h_mass = 0.0 -> 顶面水汽零通量，等温绝热封闭系统（无温度梯度单向截断）
    solver = GPUBoxFrostSolver(
        nx=12, ny=12, nz=12,
        dx=1e-4, dy=1e-4, dz=1e-4,
        T_wall=263.15, T_amb=263.15, rh_amb=1.50,
        h_conv=0.0, h_mass=0.0,
        top_heat_bc="convection",
        top_vapor_bc="robin",
        accommodation_coeff=0.1,
        pcg_tol=1e-12,
    )
    phi0 = np.zeros((12, 12, 12), dtype=np.float64)
    phi0[0, 5:7, 5:7] = 0.15
    solver.set_initial_phi(phi0)

    m0 = float(cp.sum(solver.rho_v + solver.rho_frost * solver.phi).item()) * solver.vol
    for _ in range(20):
        solver.step(dt=0.1)
    m1 = float(cp.sum(solver.rho_v + solver.rho_frost * solver.phi).item()) * solver.vol
    rel_err = abs(m1 - m0) / m0
    print(f"  m0={m0:.6e}, m1={m1:.6e}, rel_err={rel_err:.3e}, phi_max={float(cp.max(solver.phi).item()):.4f}")
    assert rel_err < 1e-10, f"封闭域质量不守恒: rel_err={rel_err}"


def test_cpu_reference_50um_3d():
    print("\n=== 2. 50 μm 3D 基线与 CPU FrostSolver 参考值回归校验 ===")
    # CPU FrostSolver (30x30x24 = 21,600 cells, t=300s) 已验证参考值：
    # h_avg=0.227 mm, h_max=0.500 mm, rho_eff=88.065 kg/m³, m=19.966 g/m², q_w=483.832 W/m²
    cfg = ColdWall3DConfig(dx_um=50.0, threshold_mode="constant", total_time=300.0, dt=0.25)
    dx = cfg.dx_um * 1e-6
    nx, ny, nz = 30, 30, 24
    solver = GPUBoxFrostSolver(
        nx=nx, ny=ny, nz=nz, dx=dx, dy=dx, dz=dx,
        T_wall=cfg.T_wall_C + 273.15, T_amb=cfg.T_amb_C + 273.15,
        rh_amb=cfg.rh_amb, h_conv=cfg.h_conv,
        threshold_mode="constant",
        interface_xy_threshold=0.04, interface_z_threshold=0.06,
        diffusion_model="linear",
        boundary_resistance_mode="series",
    )
    solver.set_initial_phi(build_initial_phi(cfg, nx, ny, nz, dx))
    for _ in range(1200):
        solver.step(0.25)

    m = solver.compute_metrics()
    refs = {
        "mean_thickness_mm": 0.227,
        "max_thickness_mm": 0.500,
        "mean_frost_density_kg_m3": 88.065,
        "mass_per_area_kg_m2": 0.019966,
        "q_wall_W_m2": 483.832,
    }
    for k, ref_val in refs.items():
        err_pct = abs(m[k] - ref_val) / ref_val * 100.0
        print(f"  {k:26s}: GPU={m[k]:.5f}, CPU_ref={ref_val:.5f}, err={err_pct:.3f}%")
        assert err_pct < 0.5, f"{k} 相对 CPU 参考值偏差超过 0.5%: {err_pct:.3f}%"


def test_hayashi_closure_and_zero_c_cutoff():
    print("\n=== 3. Hayashi(T) 闭合与 0°C 结霜截断测试 ===")
    solver = GPUBoxFrostSolver(
        nx=16, ny=16, nz=16,
        dx=50e-6, dy=50e-6, dz=50e-6,
        T_wall=274.15, T_amb=283.15, rh_amb=0.90,  # 全场 > 0°C，禁止凝华
        threshold_mode="hayashi",
        max_deposition_temperature=273.15,
    )
    phi0 = np.zeros((16, 16, 16), dtype=np.float64)
    phi0[0, 7:9, 7:9] = 0.10
    solver.set_initial_phi(phi0)
    phi_sum0 = float(cp.sum(solver.phi).item())
    for _ in range(10):
        solver.step(0.25)
    phi_sum1 = float(cp.sum(solver.phi).item())
    print(f"  T > 0°C 工况: phi_sum0={phi_sum0:.6f}, phi_sum1={phi_sum1:.6f} (无新增结冰)")
    assert phi_sum1 <= phi_sum0 + 1e-12, "0°C 以上发生了非物理结冰"


def test_hermes_isotropic_closure():
    print("\n=== 4. Hermes(2009) 零调参各向同性闭合温度趋势校验 ===")
    densities = {}
    for T_w_C in (-5.0, -25.0):
        solver = GPUBoxFrostSolver(
            nx=16, ny=16, nz=16,
            dx=50e-6, dy=50e-6, dz=50e-6,
            T_wall=T_w_C + 273.15, T_amb=283.15, rh_amb=0.80,
            h_conv=25.0,
            threshold_mode="hermes",
        )
        phi0 = np.zeros((16, 16, 16), dtype=np.float64)
        phi0[0, 7:9, 7:9] = 0.12
        solver.set_initial_phi(phi0)
        for _ in range(80):
            solver.step(0.25)
        m = solver.compute_metrics()
        densities[T_w_C] = m["mean_frost_density_kg_m3"]
        print(f"  T_wall={T_w_C:5.1f}°C: h_avg={m['mean_thickness_mm']:.4f}mm, rho_eff={densities[T_w_C]:.1f} kg/m³")
    assert densities[-5.0] > densities[-25.0], "Hermes 闭合应满足低温更蓬松 (rho(-5°C) > rho(-25°C))"


def test_hex_prism_mass_conservation_and_fused_equivalence():
    print("\n=== 5. 六棱柱网格 (hex_prism) 质量守恒与融合 CUDA Kernel 等价性校验 ===")
    # 5a. 封闭域严格质量守恒
    s_closed = GPUBoxFrostSolver(
        nx=12, ny=13, nz=12,
        dx=1e-4, dy=1e-4, dz=1e-4,
        T_wall=263.15, T_amb=263.15, rh_amb=1.50,
        h_conv=0.0, h_mass=0.0,
        top_heat_bc="convection", top_vapor_bc="robin",
        accommodation_coeff=0.1, pcg_tol=1e-12,
        grid_type="hex_prism",
    )
    phi0 = np.zeros((12, 13, 12), dtype=np.float64)
    phi0[0, 5:8, 5:7] = 0.15
    s_closed.set_initial_phi(phi0)
    m0 = float(cp.sum(s_closed.rho_v + s_closed.rho_frost * s_closed.phi).item()) * s_closed.vol
    for _ in range(20):
        s_closed.step(dt=0.1)
    m1 = float(cp.sum(s_closed.rho_v + s_closed.rho_frost * s_closed.phi).item()) * s_closed.vol
    rel_err = abs(m1 - m0) / m0
    print(f"  封闭域质量守恒: rel_err={rel_err:.3e}")
    assert rel_err < 1e-10, f"六棱柱封闭域质量不守恒: rel_err={rel_err}"

    # 5b. 融合 CUDA Kernel vs 纯 CuPy 未融合切片机器精度等价
    results = {}
    for fused in (True, False):
        s = GPUBoxFrostSolver(
            nx=16, ny=17, nz=14,
            dx=50e-6, dy=50e-6, dz=50e-6,
            T_wall=258.15, T_amb=283.15, rh_amb=0.80, h_conv=25.0,
            threshold_mode="hermes", pcg_tol=1e-12,
            use_fused_kernels=fused, grid_type="hex_prism",
        )
        p0 = np.zeros((14, 17, 16), dtype=np.float64)
        p0[0, 7:10, 7:9] = 0.12
        s.set_initial_phi(p0)
        for _ in range(30):
            s.step(0.25)
        results[fused] = s.get_fields_host()

    for name, idx in (("phi", 0), ("T", 1), ("rho_v", 2)):
        a, b = results[True][idx], results[False][idx]
        diff = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)
        print(f"  fused vs unfused ({name:5s}): rel_L2={diff:.3e}")
        assert diff < 1e-10, f"六棱柱融合 kernel 与未融合版本存在偏差 ({name}): {diff}"


def test_tri_prism_mass_conservation_and_fused_equivalence():
    print("\n=== 6. 正三棱柱网格 (tri_prism) 质量守恒与融合 CUDA Kernel 等价性校验 ===")
    s_closed = GPUBoxFrostSolver(
        nx=16, ny=10, nz=12,
        dx=1.5e-4, dy=1.5e-4, dz=1e-4,
        T_wall=263.15, T_amb=263.15, rh_amb=1.50,
        h_conv=0.0, h_mass=0.0,
        top_heat_bc="convection", top_vapor_bc="robin",
        accommodation_coeff=0.1, pcg_tol=1e-12,
        grid_type="tri_prism",
    )
    phi0 = np.zeros((12, 10, 16), dtype=np.float64)
    phi0[0, 4:6, 6:10] = 0.15
    s_closed.set_initial_phi(phi0)
    m0 = float(cp.sum(s_closed.rho_v + s_closed.rho_frost * s_closed.phi).item()) * s_closed.vol
    for _ in range(20):
        s_closed.step(dt=0.1)
    m1 = float(cp.sum(s_closed.rho_v + s_closed.rho_frost * s_closed.phi).item()) * s_closed.vol
    rel_err = abs(m1 - m0) / m0
    print(f"  封闭域质量守恒: rel_err={rel_err:.3e}")
    assert rel_err < 1e-10, f"三棱柱封闭域质量不守恒: rel_err={rel_err}"

    results = {}
    for fused in (True, False):
        s = GPUBoxFrostSolver(
            nx=20, ny=12, nz=14,
            dx=75e-6, dy=75e-6, dz=50e-6,
            T_wall=258.15, T_amb=283.15, rh_amb=0.80, h_conv=25.0,
            threshold_mode="hermes", pcg_tol=1e-12,
            use_fused_kernels=fused, grid_type="tri_prism",
        )
        p0 = np.zeros((14, 12, 20), dtype=np.float64)
        p0[0, 5:7, 8:12] = 0.12
        s.set_initial_phi(p0)
        for _ in range(30):
            s.step(0.25)
        results[fused] = s.get_fields_host()

    for name, idx in (("phi", 0), ("T", 1), ("rho_v", 2)):
        a, b = results[True][idx], results[False][idx]
        diff = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)
        print(f"  fused vs unfused ({name:5s}): rel_L2={diff:.3e}")
        assert diff < 1e-10, f"三棱柱融合 kernel 与未融合版本存在偏差 ({name}): {diff}"


def test_boundary_layer_compensation_and_lz_invariance():
    print("\n=== 7. 边界层热阻自洽补偿与计算域高度 Lz 无关性校验 ===")
    # 7a. 裸壁纯气相稳态热流应精确等于 h_conv * (T_amb - T_wall) = 25 * 25 = 625 W/m²
    q_target = 25.0 * 25.0
    for lz_mm in (1.5, 2.5):
        nz = int(round((lz_mm * 1e-3) / 50e-6))
        s = GPUBoxFrostSolver(
            nx=6, ny=6, nz=nz, dx=50e-6, dy=50e-6, dz=50e-6,
            T_wall=258.15, T_amb=283.15, rh_amb=0.10, h_conv=25.0,
            diffusion_model="bruggeman", boundary_resistance_mode="compensated",
        )
        for _ in range(20):
            s.step(0.5)
        q_bare = s.compute_metrics()["q_wall_W_m2"]
        err_pct = abs(q_bare - q_target) / q_target * 100.0
        print(f"  裸壁 Lz={lz_mm:.1f}mm: q_w={q_bare:.2f} W/m² (理论={q_target:.1f}, err={err_pct:.2f}%)")
        assert err_pct < 1.0, f"裸壁热流与 h_conv*(T_amb-T_w) 偏差过大: {err_pct:.2f}%"

    # 7b. 结霜态 Lz=1.5mm vs Lz=2.5mm 宏观结果应高度一致（消除气层高度依赖）
    res = {}
    for lz_mm in (1.5, 2.5):
        dz = 50e-6
        d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
        dy = 0.5 * np.sqrt(3.0) * d_cc
        nx, ny, nz = 18, 20, int(round((lz_mm * 1e-3) / dz))
        s = GPUBoxFrostSolver(
            nx=nx, ny=ny, nz=nz, dx=d_cc, dy=dy, dz=dz,
            T_wall=258.15, T_amb=283.15, rh_amb=0.80, h_conv=25.0,
            threshold_mode="hermes", grid_type="hex_prism",
            diffusion_model="bruggeman", boundary_resistance_mode="compensated",
        )
        p0 = np.zeros((nz, ny, nx), dtype=np.float64)
        p0[0, 8:12, 7:11] = 0.12
        s.set_initial_phi(p0)
        for _ in range(240):
            s.step(0.5)
        res[lz_mm] = s.compute_metrics()
        m = res[lz_mm]
        print(
            f"  结霜 Lz={lz_mm:.1f}mm (t=120s): h_avg={m['mean_thickness_mm']:.3f}mm, "
            f"rho={m['mean_frost_density_kg_m3']:.1f} kg/m³, m={m['mass_per_area_kg_m2']*1000:.2f} g/m², "
            f"q_w={m['q_wall_W_m2']:.1f} W/m²"
        )

    for k in ("mean_thickness_mm", "mass_per_area_kg_m2", "q_wall_W_m2"):
        diff_pct = abs(res[2.5][k] - res[1.5][k]) / res[1.5][k] * 100.0
        assert diff_pct < 5.0, f"Lz=1.5 vs 2.5 mm 的 {k} 偏差超过 5%: {diff_pct:.2f}%"


if __name__ == "__main__":
    test_closed_domain_mass_conservation()
    test_cpu_reference_50um_3d()
    test_hayashi_closure_and_zero_c_cutoff()
    test_hermes_isotropic_closure()
    test_hex_prism_mass_conservation_and_fused_equivalence()
    test_tri_prism_mass_conservation_and_fused_equivalence()
    test_boundary_layer_compensation_and_lz_invariance()
    print("\n所有 frostdescent 回归测试通过!")
