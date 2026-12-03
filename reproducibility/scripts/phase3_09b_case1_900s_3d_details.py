#!/usr/bin/env python3
"""
phase3_09b_case1_900s_3d_details.py
专门针对 Case I（双亲图案板）t = 900 s 成熟态的多角度/多局部真三维（1:1:1 比例）细节渲染，
清晰揭示俯视 2D 图中可见但低仰角 3D 易被前景霜柱遮挡的三类核心微结构：
  (a) 6.0×6.0 mm 完整六边形点阵高仰角（~58°）立体显微视角：完整展现六边形 Voronoi 沟壑与中心圆环；
  (b) 3.2×3.2 mm 单颗亲水圆点中空“霜冠环”近景特写（~50° 仰角）；
  (c) 沿 y = 3.0 mm 穿过圆点中心与相邻六边形沟壑的真三维实体剖切面（~28° 侧视）；
  (d) 4.5×3.5 mm 条带/圆点交界区高仰角（~54°）视角：清晰对比双峰霜堤凹槽与疏水沟道。

输出：
  - paper/figures/phase3_09b_case1_900s_3d_details.png
  - output/phase3_09b_case1_hex6mm_vol.npz（缓存真 3D 体数据）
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


def simulate_hex6mm_volume(cache_path: Path):
    """运行 6.0×6.0×1.5 mm（20 μm hex_prism）完整六边形点阵至 t=900 s，保留完整 1 中心点 + 6 邻点。"""
    import cupy as cp
    from frostdescent import GPUBoxFrostSolver

    dz = 20.0e-6
    d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
    dy_row = 0.5 * np.sqrt(3.0) * d_cc
    lx = ly = 6.0
    nx = int(round((lx * 1e-3) / d_cc))
    ny = int(round((ly * 1e-3) / dy_row))
    nz = 75  # 1.5 mm

    xs = (np.arange(nx) + 0.5) * d_cc * 1000.0
    ys = (np.arange(ny) + 0.5) * dy_row * 1000.0
    X = xs[None, :] + ((np.arange(ny) % 2) * 0.5 * d_cc * 1000.0)[:, None]
    Y = np.broadcast_to(ys[:, None], (ny, nx))

    phi0 = np.zeros((ny, nx), dtype=np.float64)
    cx, cy = 3.0, 3.0
    pitch = 2.80
    r_dot = 0.25
    # 中心 1 点 + 6 个六边形近邻点 + 外围次近邻确保边界对称
    centers = [(cx, cy)]
    for k in range(6):
        ang = k * np.pi / 3.0
        centers.append((cx + pitch * np.cos(ang), cy + pitch * np.sin(ang)))
    for k in range(6):
        ang = (k + 0.5) * np.pi / 3.0
        centers.append((cx + np.sqrt(3.0) * pitch * np.cos(ang), cy + np.sqrt(3.0) * pitch * np.sin(ang)))

    for dx0, dy0 in centers:
        phi0[(X - dx0) ** 2 + (Y - dy0) ** 2 <= r_dot ** 2] = 0.30

    print(f"Simulating Case I 6×6 mm Hex-Dot 3D Volume ({nx}x{ny}x{nz} = {nx*ny*nz:,} cells)...", flush=True)
    t0 = time.perf_counter()
    cp.get_default_memory_pool().free_all_blocks()
    solver = GPUBoxFrostSolver(
        nx=nx, ny=ny, nz=nz, dx=d_cc, dy=dy_row, dz=dz,
        T_wall=-15.0 + 273.15, T_amb=5.0 + 273.15, rh_amb=0.75, h_conv=25.0,
        threshold_mode="hermes", grid_type="hex_prism",
        thermal_conductivity_mode="vrh", diffusion_model="bruggeman",
        boundary_resistance_mode="compensated", pcg_tol=1e-6, pcg_check_every=10,
    )
    solver.phi[0, :, :] = cp.asarray(phi0)
    for _ in range(1800):
        solver.step(0.50)
    cp.cuda.Stream.null.synchronize()
    phi_vol = cp.asnumpy(solver.phi).astype(np.float32)
    print(f"  Done in {time.perf_counter() - t0:.1f} s (max phi={phi_vol.max():.3f})", flush=True)

    np.savez_compressed(
        cache_path,
        phi_vol=phi_vol,
        d_cc_mm=d_cc * 1000.0,
        dy_row_mm=dy_row * 1000.0,
        dz_mm=dz * 1000.0,
    )
    return phi_vol, d_cc * 1000.0, dy_row * 1000.0, dz * 1000.0


def render_volume_detail(
    phi_zyx: np.ndarray,
    dx_mm: float,
    dy_mm: float,
    dz_mm: float,
    cam_pos,
    cam_focal,
    window_size=(1400, 1000),
    plate_thickness_mm: float = 0.32,
    groove_contrast: float = 1.0,
) -> np.ndarray:
    """真三维体数据双层等值面渲染，强化深沟壑/圆环内的真实冷蓝深度阴影对比，突出 1:1 三维凹凸层次。"""
    nz, ny, nx = phi_zyx.shape
    phi_s = gaussian_filter(phi_zyx.astype(np.float32), sigma=0.18)
    phi_pad = np.pad(phi_s, pad_width=1, mode="constant", constant_values=0.0)

    vol_xyz = np.transpose(phi_pad, (2, 1, 0))
    grid = pv.ImageData(
        dimensions=vol_xyz.shape,
        spacing=(dx_mm, dy_mm, dz_mm),
        origin=(-dx_mm, -dy_mm, -dz_mm),
    )
    grid.point_data["phi"] = vol_xyz.ravel(order="F")

    surf_core = grid.contour(isosurfaces=[0.048], scalars="phi")
    surf_core = surf_core.compute_normals(point_normals=True, cell_normals=False, auto_orient_normals=True)
    surf_halo = grid.contour(isosurfaces=[0.024], scalars="phi")
    surf_halo = surf_halo.compute_normals(point_normals=True, cell_normals=False, auto_orient_normals=True)

    phi_ao_field = gaussian_filter(phi_pad, sigma=3.5)

    def colorize(mesh_s):
        pts = mesh_s.points
        z_pts = np.clip(pts[:, 2], 0.0, 1.5)
        ix = np.clip(np.round((pts[:, 0] + dx_mm) / dx_mm).astype(int), 0, nx + 1)
        iy = np.clip(np.round((pts[:, 1] + dy_mm) / dy_mm).astype(int), 0, ny + 1)
        iz = np.clip(np.round((pts[:, 2] + dz_mm) / dz_mm).astype(int), 0, nz + 1)
        local_occ = phi_ao_field[iz, iy, ix]

        # 真实的光学深度渐变：沟底与中下层（z < 0.70 mm）呈较深的冷冰蓝影，
        # 高耸霜冠顶端（z > 0.85 mm）呈明亮雪白，自然呈现六边形沟壑与中空圆环立体深度
        w_z = np.clip((z_pts - 0.15) / 0.80, 0.0, 1.0)[:, None]
        # 幂次拉伸让 0.65 -> 1.00 mm 的顶面微弱高差在视觉上更具层次感（类似低角度自然光照阴影）
        w_z_vis = np.power(w_z, 1.0 + 0.55 * groove_contrast)
        w_occ = np.clip(local_occ / 0.13, 0.0, 1.0)[:, None]

        deep_valley = np.array([105.0, 140.0, 182.0], dtype=np.float32)
        snow_top = np.array([250.0, 252.0, 255.0], dtype=np.float32)
        shadow_tint = np.array([92.0, 126.0, 168.0], dtype=np.float32)

        col = deep_valley * (1.0 - w_z_vis) + snow_top * w_z_vis
        ao_w = 0.45 * w_occ * (1.0 - 0.55 * w_z_vis)
        col = col * (1.0 - ao_w) + shadow_tint * ao_w
        mesh_s.point_data["RGB"] = np.clip(col, 0, 255).astype(np.uint8)

    colorize(surf_core)
    colorize(surf_halo)

    lx_mm = (nx - 1) * dx_mm
    ly_mm = (ny - 1) * dy_mm
    cx, cy = 0.5 * lx_mm, 0.5 * ly_mm
    span = max(lx_mm, ly_mm)
    plate = pv.Box(bounds=(0.0, lx_mm, 0.0, ly_mm, -plate_thickness_mm, 0.0))

    plotter = pv.Plotter(off_screen=True, window_size=window_size, lighting="none")
    plotter.set_background("#151920", top="#232a35")

    # 侧向掠射主光（约 25° 仰角），让沟壑与圆环内部自然形成立体明暗
    plotter.add_light(pv.Light(position=(cx - 1.4 * span, cy - 0.9 * span, 0.70 * span),
                               focal_point=(cx, cy, 0.4), color=(1.0, 0.98, 0.94), intensity=1.10))
    plotter.add_light(pv.Light(position=(cx + 1.2 * span, cy + 0.8 * span, 1.4 * span),
                               focal_point=(cx, cy, 0.4), color=(0.74, 0.86, 1.0), intensity=0.42))
    plotter.add_light(pv.Light(position=(cx + 0.2 * span, cy + 1.6 * span, 0.55 * span),
                               focal_point=(cx, cy, 0.4), color=(0.90, 0.95, 1.0), intensity=0.32))

    plotter.add_mesh(plate, color="#252c38", ambient=0.20, diffuse=0.55, specular=0.45, specular_power=35.0)
    plotter.add_mesh(surf_core, scalars="RGB", rgb=True, smooth_shading=True,
                     ambient=0.16, diffuse=0.86, specular=0.18, specular_power=24.0)
    plotter.add_mesh(surf_halo, scalars="RGB", rgb=True, smooth_shading=True,
                     opacity=0.24, ambient=0.20, diffuse=0.78, specular=0.05)

    plotter.camera_position = [cam_pos, cam_focal, (0.0, 0.0, 1.0)]
    plotter.camera.view_angle = 30.0
    img = plotter.screenshot(return_img=True)
    plotter.close()
    return img


def main():
    fig_dir = PAPER_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    hex_cache = OUT_DIR / "phase3_09b_case1_hex6mm_vol.npz"
    if hex_cache.exists():
        print(f"Loading cached 6×6 mm Hex-Dot volume from {hex_cache}...", flush=True)
        d = np.load(hex_cache)
        phi_hex = d["phi_vol"]
        dx_mm, dy_mm, dz_mm = float(d["d_cc_mm"]), float(d["dy_row_mm"]), float(d["dz_mm"])
    else:
        phi_hex, dx_mm, dy_mm, dz_mm = simulate_hex6mm_volume(hex_cache)

    # 载入已缓存的 4.5×3.5 mm 条带/圆点交界区体数据
    d_if = np.load(OUT_DIR / "phase3_09_local_3d_volumes_v2.npz")
    phi_iface = d_if["phi_vol_a"]

    nz, ny, nx = phi_hex.shape
    lx = (nx - 1) * dx_mm
    ly = (ny - 1) * dy_mm

    print("Rendering 4 local 3D detail views of Case I at t = 900 s (1:1 scale)...", flush=True)
    # (a) 6.0×6.0 mm 完整六边形点阵：高仰角 ~58° 立体显微视角，清晰俯瞰六边形沟壑 + 中心圆环
    img_a = render_volume_detail(
        phi_hex, dx_mm, dy_mm, dz_mm,
        cam_pos=(3.0, -2.5, 9.2), cam_focal=(3.0, 3.0, 0.40),
        plate_thickness_mm=0.35, groove_contrast=1.15,
    )

    # (b) 中心 3.2×3.2 mm 单颗亲水圆点中空“霜冠环”近景特写（~52° 仰角）
    ix0, ix1 = int(round(1.4 / dx_mm)), int(round(4.6 / dx_mm))
    iy0, iy1 = int(round(1.4 / dy_mm)), int(round(4.6 / dy_mm))
    phi_crown = phi_hex[:, iy0:iy1, ix0:ix1]
    c_lx = (phi_crown.shape[2] - 1) * dx_mm
    c_ly = (phi_crown.shape[1] - 1) * dy_mm
    img_b = render_volume_detail(
        phi_crown, dx_mm, dy_mm, dz_mm,
        cam_pos=(0.5 * c_lx - 0.8, -2.1, 4.6), cam_focal=(0.5 * c_lx, 0.5 * c_ly, 0.42),
        plate_thickness_mm=0.25, groove_contrast=1.25,
    )

    # (c) 沿 y = 3.0 mm 居中纵切半块（保留 y >= 3.0 mm），~26° 侧视直穿圆点中空环心与左右六边形沟壑！
    iy_mid = ny // 2
    phi_cut = phi_hex[:, iy_mid:, :]
    cut_lx = (phi_cut.shape[2] - 1) * dx_mm
    cut_ly = (phi_cut.shape[1] - 1) * dy_mm
    img_c = render_volume_detail(
        phi_cut, dx_mm, dy_mm, dz_mm,
        cam_pos=(0.5 * cut_lx, -5.0, 3.0), cam_focal=(0.5 * cut_lx, 0.45 * cut_ly, 0.40),
        plate_thickness_mm=0.30, groove_contrast=1.0,
    )

    # (d) 4.5×3.5 mm 条带/圆点交界区：高仰角 ~56° 视角，无遮挡看清双峰霜堤凹槽 + 疏水沟道 + 圆点霜冠
    img_d = render_volume_detail(
        phi_iface, dx_mm, dy_mm, dz_mm,
        cam_pos=(2.25, -2.4, 6.2), cam_focal=(2.25, 1.75, 0.40),
        plate_thickness_mm=0.28, groove_contrast=1.15,
    )

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.4), dpi=220, facecolor="#151920")
    panels = [
        (axes[0, 0], img_a, "(a) 6.0×6.0 mm Hex-Dot Array (58° View): Hexagonal Grooves & Crown Rings"),
        (axes[0, 1], img_b, "(b) 3.2×3.2 mm Single Dot Close-Up (52° View): Hollow Frost-Crown Crater"),
        (axes[1, 0], img_c, "(c) 6.0×3.0 mm Mid-Plane Cutaway (26° View): Section Through Crown & Grooves"),
        (axes[1, 1], img_d, "(d) 4.5×3.5 mm Stripe/Hex-Dot Interface (56° View): Twin Ridges & Channel"),
    ]
    for ax, img, title in panels:
        ax.imshow(img)
        ax.set_title(title, color="#f0f4f8", fontsize=10.8, fontweight="bold", pad=8)
        ax.axis("off")

    fig.suptitle(
        "Case I (Biphilic Plate) at t = 900 s: True-3D Volumetric Micro-Structure Across Viewing Angles (True 1:1:1 Scale)",
        color="#ffffff", fontsize=12.8, fontweight="bold", y=0.985,
    )
    plt.subplots_adjust(left=0.015, right=0.985, top=0.935, bottom=0.015, wspace=0.03, hspace=0.08)
    out_path = fig_dir / "phase3_09b_case1_900s_3d_details.png"
    fig.savefig(out_path, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
