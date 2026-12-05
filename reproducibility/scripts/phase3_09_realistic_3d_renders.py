#!/usr/bin/env python3
"""
phase3_09_realistic_3d_renders.py
严格按真实 1:1:1 人眼物理比例（零 z 轴夸大）渲染方案 A 与方案 C 的四联 3D 图：
  - 左侧两幅（早期 t=60s, t=150s）：来自 1 亿单元 20×20 mm 全板高分辨率高度场，
    清晰呈现全板尺度的“霜冠环/干区”与五朵“冬日窗花”多级分枝细节；
  - 右侧两幅（后期 t=900s）：针对成熟厚霜层（h ≈ 0.8–1.2 mm），放弃会产生“光滑圆锥/空壳边缘”
    伪影的 2D 高度场蒙皮，改为在相同 20 μm hex_prism 同工况下直接提取 **真三维体数据 φ(z, y, x)**
    的局部微距域（3.5×3.5 mm 与 4.0×4.0 mm），通过 VTK 真三维体等值面（含封闭实体剖切面）
    完整展现成熟霜柱的多级三维侧枝、悬挑孔隙与实心断面！

输出：
  - paper/figures/phase3_09_100M_realistic_3d_views.png
  - output/phase3_09_local_3d_volumes.npz（缓存真 3D 体数据，重绘仅需 5 秒）
"""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = REPO_ROOT / "paper"
OUT_DIR = REPO_ROOT / "output"
sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from scipy.ndimage import gaussian_filter

pv.OFF_SCREEN = True


def compute_frost_rgb(h_mm: np.ndarray) -> np.ndarray:
    """将早期 2D 霜层高度场映射为接近真实人眼观测的 RGB 颜色（深色冷板 + 冰蓝薄霜 + 雪白厚霜 + 凹谷 AO）。"""
    h_smooth = gaussian_filter(h_mm.astype(np.float32), sigma=6.0)
    ao = np.clip((h_mm - h_smooth) / 0.25, -1.0, 1.0)

    base_rgb = np.array([26.0, 32.0, 42.0], dtype=np.float32)
    thin_rgb = np.array([182.0, 206.0, 228.0], dtype=np.float32)
    snow_rgb = np.array([246.0, 249.0, 253.0], dtype=np.float32)
    valley_tint = np.array([162.0, 185.0, 212.0], dtype=np.float32)

    ny, nx = h_mm.shape
    rgb = np.empty((ny, nx, 3), dtype=np.float32)
    rgb[:] = base_rgb

    frost_mask = h_mm > 0.005
    if np.any(frost_mask):
        hf = h_mm[frost_mask]
        w_thick = np.clip((hf - 0.02) / 0.28, 0.0, 1.0)[:, None]
        w_cov = np.clip((hf - 0.005) / 0.035, 0.0, 1.0)[:, None]
        frost_col = thin_rgb * (1.0 - w_thick) + snow_rgb * w_thick

        valley_w = np.clip(-ao[frost_mask], 0.0, 1.0)[:, None] * 0.42
        frost_col = frost_col * (1.0 - valley_w) + valley_tint * valley_w

        tip_boost = np.clip(ao[frost_mask], 0.0, 1.0)[:, None] * 10.0
        frost_col = np.clip(frost_col + tip_boost, 0.0, 255.0)
        rgb[frost_mask] = base_rgb * (1.0 - w_cov) + frost_col * w_cov

    return np.clip(rgb, 0, 255).astype(np.uint8)


def render_early_2d_plate(
    h_mm: np.ndarray,
    lx_mm: float = 20.0,
    ly_mm: float = 20.0,
    cam_pos=None,
    cam_focal=None,
    window_size=(1400, 1000),
    plate_thickness_mm: float = 1.0,
) -> np.ndarray:
    """渲染早期薄霜（t=60s, t=150s）20×20 mm 全板 1:1 真实比例 3D 图。"""
    ny, nx = h_mm.shape
    xs = np.linspace(0.0, lx_mm, nx, dtype=np.float32)
    ys = np.linspace(0.0, ly_mm, ny, dtype=np.float32)

    h_vis = gaussian_filter(h_mm.astype(np.float32), sigma=0.45)
    h_vis = np.where(h_mm > 0.005, h_vis, 0.0)
    rgb = compute_frost_rgb(h_mm)

    X, Y = np.meshgrid(xs, ys)
    grid = pv.StructuredGrid(X, Y, h_vis)
    grid.point_data["RGB"] = rgb.reshape(-1, 3, order="F")
    plate = pv.Box(bounds=(0.0, lx_mm, 0.0, ly_mm, -plate_thickness_mm, -0.002))

    cx, cy = 0.5 * lx_mm, 0.5 * ly_mm
    span = max(lx_mm, ly_mm)

    plotter = pv.Plotter(off_screen=True, window_size=window_size, lighting="none")
    plotter.set_background("#151920", top="#232a35")

    plotter.add_light(pv.Light(position=(cx - 1.3 * span, cy - 0.9 * span, 0.65 * span),
                               focal_point=(cx, cy, 0.2), color=(1.0, 0.98, 0.95), intensity=1.05))
    plotter.add_light(pv.Light(position=(cx + 1.2 * span, cy + 0.8 * span, 1.3 * span),
                               focal_point=(cx, cy, 0.2), color=(0.78, 0.88, 1.0), intensity=0.45))
    plotter.add_light(pv.Light(position=(cx + 0.3 * span, cy + 1.5 * span, 0.45 * span),
                               focal_point=(cx, cy, 0.2), color=(0.90, 0.95, 1.0), intensity=0.35))

    plotter.add_mesh(plate, color="#252c38", ambient=0.20, diffuse=0.55, specular=0.45, specular_power=35.0)
    plotter.add_mesh(grid, scalars="RGB", rgb=True, smooth_shading=True,
                     ambient=0.22, diffuse=0.82, specular=0.14, specular_power=18.0)

    plotter.camera_position = [cam_pos, cam_focal, (0.0, 0.0, 1.0)]
    plotter.camera.view_angle = 32.0
    img = plotter.screenshot(return_img=True)
    plotter.close()
    return img


def simulate_local_3d_volumes(cache_path: Path):
    """在同分辨率 (20 μm hex_prism) 同工况下运行两个局部真三维域至 t=900 s，获取完整 φ(z, y, x) 体数据。"""
    import cupy as cp
    from frostdescent import GPUBoxFrostSolver

    dz = 20.0e-6
    d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
    dy_row = 0.5 * np.sqrt(3.0) * d_cc
    nz = 75  # 1.5 mm 高（足够覆盖 1.2 mm 成熟霜尖，同时加速 25%）

    T_wall = -15.0 + 273.15
    T_amb = 5.0 + 273.15
    rh_amb, h_conv, dt, n_steps = 0.75, 25.0, 0.50, 1800

    # --- 局部体 1：Case I 双亲板 Zone 2 (牺牲条带) 与 Zone 3 (六边形圆点) 交界处 (4.5×3.5×1.5 mm) ---
    lx_a, ly_a = 4.5, 3.5
    nx_a = int(round((lx_a * 1e-3) / d_cc))
    ny_a = int(round((ly_a * 1e-3) / dy_row))
    xs_a = (np.arange(nx_a) + 0.5) * d_cc * 1000.0
    ys_a = (np.arange(ny_a) + 0.5) * dy_row * 1000.0
    Xa = xs_a[None, :] + ((np.arange(ny_a) % 2) * 0.5 * d_cc * 1000.0)[:, None]
    Ya = np.broadcast_to(ys_a[:, None], (ny_a, nx_a))
    phi0_a = np.zeros((ny_a, nx_a), dtype=np.float64)
    # 左侧：1 条纵向亲水牺牲条带 (x = 1.00 ± 0.12 mm)
    phi0_a[np.abs(Xa - 1.00) <= 0.12] = 0.30
    # 右侧：六边形点阵亲水圆点 (R=0.25 mm)，中心位于 (3.35, 1.75) 及上下相邻点
    for dx0, dy0 in [(3.35, 1.75), (3.35, -1.05), (3.35, 4.55)]:
        phi0_a[(Xa - dx0) ** 2 + (Ya - dy0) ** 2 <= 0.25 ** 2] = 0.30

    print(f"Simulating Local 3D Volume I (Case I Stripe/Hex-Dot Interface, {nx_a}x{ny_a}x{nz} = {nx_a*ny_a*nz:,} cells)...", flush=True)
    t0 = time.perf_counter()
    cp.get_default_memory_pool().free_all_blocks()
    sol_a = GPUBoxFrostSolver(
        nx=nx_a, ny=ny_a, nz=nz, dx=d_cc, dy=dy_row, dz=dz,
        T_wall=T_wall, T_amb=T_amb, rh_amb=rh_amb, h_conv=h_conv,
        threshold_mode="hermes", grid_type="hex_prism",
        thermal_conductivity_mode="vrh", diffusion_model="bruggeman",
        boundary_resistance_mode="compensated", pcg_tol=1e-6, pcg_check_every=10,
    )
    sol_a.phi[0, :, :] = cp.asarray(phi0_a)
    for _ in range(n_steps):
        sol_a.step(dt)
    cp.cuda.Stream.null.synchronize()
    phi_vol_a = cp.asnumpy(sol_a.phi).astype(np.float32)
    print(f"  Done Volume I in {time.perf_counter() - t0:.1f} s (max phi={phi_vol_a.max():.3f})", flush=True)
    del sol_a

    # --- 局部体 2：Case II 两朵稀疏霜花远距对角对撞形成深 Voronoi 缝合谷底 (4.5×3.5×1.5 mm) ---
    lx_c, ly_c = 4.5, 3.5
    nx_c, ny_c = nx_a, ny_a
    Xc, Yc = Xa, Ya
    phi0_c = np.zeros((ny_c, nx_c), dtype=np.float64)
    # 两颗对角孤立微核，间距 5.0 mm，确保在 t=900s 仍保留清晰斜向 Voronoi 碰撞缝合谷底
    for sx, sy in [(0.25, 0.25), (4.25, 3.25)]:
        phi0_c[(Xc - sx) ** 2 + (Yc - sy) ** 2 <= 0.045 ** 2] = 0.25

    print(f"Simulating Local 3D Volume II (Case II Voronoi Frost Suture, {nx_c}x{ny_c}x{nz} = {nx_c*ny_c*nz:,} cells)...", flush=True)
    t0 = time.perf_counter()
    cp.get_default_memory_pool().free_all_blocks()
    sol_c = GPUBoxFrostSolver(
        nx=nx_c, ny=ny_c, nz=nz, dx=d_cc, dy=dy_row, dz=dz,
        T_wall=T_wall, T_amb=T_amb, rh_amb=rh_amb, h_conv=h_conv,
        threshold_mode="hermes", grid_type="hex_prism",
        thermal_conductivity_mode="vrh", diffusion_model="bruggeman",
        boundary_resistance_mode="compensated", pcg_tol=1e-6, pcg_check_every=10,
    )
    sol_c.phi[0, :, :] = cp.asarray(phi0_c)
    for _ in range(n_steps):
        sol_c.step(dt)
    cp.cuda.Stream.null.synchronize()
    phi_vol_c = cp.asnumpy(sol_c.phi).astype(np.float32)
    print(f"  Done Volume C in {time.perf_counter() - t0:.1f} s (max phi={phi_vol_c.max():.3f})", flush=True)
    del sol_c

    np.savez_compressed(
        cache_path,
        phi_vol_a=phi_vol_a, lx_a=lx_a, ly_a=ly_a,
        phi_vol_c=phi_vol_c, lx_c=lx_c, ly_c=ly_c,
        d_cc_mm=d_cc * 1000.0, dy_row_mm=dy_row * 1000.0, dz_mm=dz * 1000.0,
    )
    return phi_vol_a, phi_vol_c, d_cc * 1000.0, dy_row * 1000.0, dz * 1000.0


def render_true_3d_volume(
    phi_zyx: np.ndarray,
    dx_mm: float,
    dy_mm: float,
    dz_mm: float,
    iso_val: float = 0.025,
    cam_pos=None,
    cam_focal=None,
    window_size=(1400, 1000),
    plate_thickness_mm: float = 0.35,
) -> np.ndarray:
    """
    真三维体数据 φ(z, y, x) 的 1:1:1 实体等值面渲染：
      - 六面外补一层零值体素，使 Marching Cubes 在所有剖切边界面自动生成**完全封闭的实心剖切面**，
        彻底消除“空心薄壳”伪影；
      - 完整保留三维多级分支、悬挑羽翼、孔隙空腔与底层致密冰壳结构；
      - 按真实三维高度 z 与局部固相率 φ 综合着色（底层/深缝呈冷冰蓝灰，上层悬挑霜羽呈纯洁粉雪白）。
    """
    nz, ny, nx = phi_zyx.shape
    # 极轻微平滑（sigma=0.18）保留最锐利的微米级霜枝棱角，避免圆润“奶油感”
    phi_s = gaussian_filter(phi_zyx.astype(np.float32), sigma=0.18)
    # 沿 x, y, z 六个外边界补 1 层 0，使剖切边自动闭合为实心截面！
    phi_pad = np.pad(phi_s, pad_width=1, mode="constant", constant_values=0.0)

    # PyVista ImageData 按 (nx, ny, nz) 排列
    vol_xyz = np.transpose(phi_pad, (2, 1, 0))  # (nx+2, ny+2, nz+2)
    grid = pv.ImageData(
        dimensions=vol_xyz.shape,
        spacing=(dx_mm, dy_mm, dz_mm),
        origin=(-dx_mm, -dy_mm, -dz_mm),
    )
    grid.point_data["phi"] = vol_xyz.ravel(order="F")

    # 双层嵌套真三维渲染：
    #   1) 内核骨架等值面 (phi = 0.048, ~44 kg/m³)：锐利分枝的冰晶主干与实体截面；
    #   2) 外层蓬松霜绒半透明晕层 (phi = 0.022, ~20 kg/m³)：模拟真实积霜边缘的微弱次表面散射与绒毛感
    surf_core = grid.contour(isosurfaces=[0.048], scalars="phi")
    surf_core = surf_core.compute_normals(point_normals=True, cell_normals=False, auto_orient_normals=True)
    surf_halo = grid.contour(isosurfaces=[iso_val], scalars="phi")
    surf_halo = surf_halo.compute_normals(point_normals=True, cell_normals=False, auto_orient_normals=True)

    phi_ao_field = gaussian_filter(phi_pad, sigma=3.5)

    def colorize_surface(mesh_s):
        pts = mesh_s.points
        z_pts = np.clip(pts[:, 2], 0.0, 1.5)
        ix = np.clip(np.round((pts[:, 0] + dx_mm) / dx_mm).astype(int), 0, nx + 1)
        iy = np.clip(np.round((pts[:, 1] + dy_mm) / dy_mm).astype(int), 0, ny + 1)
        iz = np.clip(np.round((pts[:, 2] + dz_mm) / dz_mm).astype(int), 0, nz + 1)
        local_occ = phi_ao_field[iz, iy, ix]
        w_z = np.clip((z_pts - 0.15) / 0.80, 0.0, 1.0)[:, None]
        w_z_vis = np.power(w_z, 1.60)
        w_occ = np.clip(local_occ / 0.13, 0.0, 1.0)[:, None]
        ice_base = np.array([105.0, 140.0, 182.0], dtype=np.float32)
        snow_top = np.array([250.0, 252.0, 255.0], dtype=np.float32)
        shadow_tint = np.array([92.0, 126.0, 168.0], dtype=np.float32)
        col = ice_base * (1.0 - w_z_vis) + snow_top * w_z_vis
        ao_w = 0.45 * w_occ * (1.0 - 0.55 * w_z_vis)
        col = col * (1.0 - ao_w) + shadow_tint * ao_w
        mesh_s.point_data["RGB"] = np.clip(col, 0, 255).astype(np.uint8)

    colorize_surface(surf_core)
    colorize_surface(surf_halo)

    lx_mm = (nx - 1) * dx_mm
    ly_mm = (ny - 1) * dy_mm
    cx, cy = 0.5 * lx_mm, 0.5 * ly_mm
    span = max(lx_mm, ly_mm)

    plate = pv.Box(bounds=(0.0, lx_mm, 0.0, ly_mm, -plate_thickness_mm, 0.0))

    plotter = pv.Plotter(off_screen=True, window_size=window_size, lighting="none")
    plotter.set_background("#151920", top="#232a35")

    plotter.add_light(pv.Light(position=(cx - 1.3 * span, cy - 1.0 * span, 0.85 * span),
                               focal_point=(cx, cy, 0.4), color=(1.0, 0.98, 0.94), intensity=1.08))
    plotter.add_light(pv.Light(position=(cx + 1.3 * span, cy + 0.7 * span, 1.4 * span),
                               focal_point=(cx, cy, 0.4), color=(0.76, 0.88, 1.0), intensity=0.48))
    plotter.add_light(pv.Light(position=(cx + 0.2 * span, cy + 1.6 * span, 0.6 * span),
                               focal_point=(cx, cy, 0.4), color=(0.92, 0.96, 1.0), intensity=0.35))

    plotter.add_mesh(plate, color="#252c38", ambient=0.20, diffuse=0.55, specular=0.45, specular_power=35.0)
    plotter.add_mesh(
        surf_core,
        scalars="RGB",
        rgb=True,
        smooth_shading=True,
        ambient=0.18,
        diffuse=0.86,
        specular=0.18,
        specular_power=24.0,
    )
    plotter.add_mesh(
        surf_halo,
        scalars="RGB",
        rgb=True,
        smooth_shading=True,
        opacity=0.28,
        ambient=0.22,
        diffuse=0.78,
        specular=0.06,
    )

    if cam_focal is None:
        cam_focal = (cx, cy, 0.35)
    if cam_pos is None:
        cam_pos = (cx - 0.95 * span, cy - 1.15 * span, 0.85 * span)

    plotter.camera_position = [cam_pos, cam_focal, (0.0, 0.0, 1.0)]
    plotter.camera.view_angle = 30.0
    img = plotter.screenshot(return_img=True)
    plotter.close()
    return img


def main():
    fig_dir = PAPER_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    vol_cache = OUT_DIR / "phase3_09_local_3d_volumes_v2.npz"
    if vol_cache.exists():
        print(f"Loading cached true-3D volumes from {vol_cache}...", flush=True)
        d = np.load(vol_cache)
        phi_vol_a = d["phi_vol_a"]
        phi_vol_c = d["phi_vol_c"]
        dx_mm, dy_mm, dz_mm = float(d["d_cc_mm"]), float(d["dy_row_mm"]), float(d["dz_mm"])
    else:
        phi_vol_a, phi_vol_c, dx_mm, dy_mm, dz_mm = simulate_local_3d_volumes(vol_cache)

    npz_a = np.load(OUT_DIR / "phase3_06_100M_snapshots.npz")
    npz_c = np.load(OUT_DIR / "phase3_08_100M_frost_wave_snapshots.npz")

    print("Rendering 4-panel 1:1 true-scale 3D figure (Case I & Case II)...", flush=True)
    # (a) Case I t=60s: 全板 20×20 mm 1:1 斜视
    img_a60 = render_early_2d_plate(
        npz_a["h_60"],
        cam_pos=(10.0, -16.0, 17.5), cam_focal=(10.0, 9.8, 0.1),
    )
    # (b) Case I t=900s: 4.5×3.5 mm 真三维体数据 φ(z,y,x) 1:1 高仰角(56°)微距（清晰呈现双峰霜堤+疏水沟道+圆点火山口）
    img_a900_3d = render_true_3d_volume(
        phi_vol_a, dx_mm, dy_mm, dz_mm, iso_val=0.024,
        cam_pos=(2.25, -2.4, 6.2), cam_focal=(2.25, 1.75, 0.40),
        plate_thickness_mm=0.28,
    )
    # (c) Case II t=150s: 全板 20×20 mm 1:1 斜视（五朵雪白窗花）
    img_c150 = render_early_2d_plate(
        npz_c["h_150"],
        cam_pos=(0.5, -18.0, 19.5), cam_focal=(10.0, 9.8, 0.1),
    )
    # (d) Case II t=900s: 4.5×3.5 mm 真三维体数据 φ(z,y,x) 1:1 较清晰高仰角微距（斜向 Voronoi 碰撞谷底）
    img_c900_3d = render_true_3d_volume(
        phi_vol_c, dx_mm, dy_mm, dz_mm, iso_val=0.024,
        cam_pos=(-1.2, -2.6, 5.0), cam_focal=(2.25, 1.75, 0.36),
        plate_thickness_mm=0.28,
    )

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.4), dpi=220, facecolor="#151920")
    panels = [
        (axes[0, 0], img_a60, "(a) Case 2 (Patterned Plate), t = 60 s: Full 20×20 mm Plate (1:1 Scale)"),
        (axes[0, 1], img_a900_3d, "(b) Case 2, t = 900 s: True-3D Stripe/Hex-Dot Interface (4.5×3.5 mm, 1:1)"),
        (axes[1, 0], img_c150, "(c) Case 3 (Sparse-Defect), t = 150 s: Full 20×20 mm Frost Flowers (1:1)"),
        (axes[1, 1], img_c900_3d, "(d) Case 3, t = 900 s: True-3D Voronoi Suture Valley (4.5×3.5 mm, 1:1)"),
    ]
    for ax, img, title in panels:
        ax.imshow(img)
        ax.set_title(title, color="#f0f4f8", fontsize=11.0, fontweight="bold", pad=8)
        ax.axis("off")

    fig.suptitle(
        "Photorealistic 3D Views at True 1:1:1 Physical Scale (Left: 100M-Cell Early Plates; Right: True-3D Volumetric Plumes at t = 900 s)",
        color="#ffffff", fontsize=12.8, fontweight="bold", y=0.985,
    )
    plt.subplots_adjust(left=0.015, right=0.985, top=0.935, bottom=0.015, wspace=0.03, hspace=0.08)
    out_path = fig_dir / "phase3_09_100M_realistic_3d_views.png"
    fig.savefig(out_path, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved upgraded true-3D figure: {out_path}", flush=True)


if __name__ == "__main__":
    main()
