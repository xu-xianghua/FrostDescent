#!/usr/bin/env python3
"""
supp_01_frost_flower_animation.py
附加素材脚本（不编入论文正文）：
在 12.0 × 12.0 × 2.0 mm（20 μm hex_prism, 36.06M 单元，与 Scheme C 严格同分辨率同物理）上
实时演化 5 颗孤立微缺陷触发的“冬日窗花”霜波绽放、Voronoi 碰撞与三维增厚过程（t = 0 → 360 s），
每 3 s 抓取一帧（共 121 帧）并用 PyVista 按严格 1:1:1 真实人眼比例渲染左右双视窗动画：
  - 左：1:1 真实比例 3D 斜视微距渲染（深色冷板 + 雪白冰蓝微晶霜花）
  - 右：同步正俯视高对比度形貌图 + 实时物理指标（t, cov%, m）

输出至 output/（不污染论文主图与 Git 仓库体积）：
  - output/supp_01_frost_flower_bloom.mp4 (H.264 15 fps 高清视频)
  - output/supp_01_frost_flower_bloom.gif (轻量预览动图)
"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "output"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "paper" / "scripts"))

import cupy as cp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pyvista as pv
from scipy.ndimage import gaussian_filter

from frostdescent import GPUBoxFrostSolver
from phase3_09_realistic_3d_renders import compute_frost_rgb

pv.OFF_SCREEN = True


SEEDS_MM = [
    (2.7, 2.9),
    (9.1, 3.1),
    (6.2, 6.2),
    (3.0, 9.4),
    (9.5, 9.0),
]


def build_seeds_2d(nx: int, ny: int, d_cc: float, dy_row: float):
    xs_base = (np.arange(nx, dtype=np.float64) + 0.5) * d_cc * 1000.0
    ys = (np.arange(ny, dtype=np.float64) + 0.5) * dy_row * 1000.0
    row_shift = (np.arange(ny, dtype=np.float64) % 2) * (0.5 * d_cc * 1000.0)
    X2d = xs_base[None, :] + row_shift[:, None]
    Y2d = np.broadcast_to(ys[:, None], (ny, nx))

    phi0 = np.zeros((ny, nx), dtype=np.float64)
    r_seed = 0.045
    r_seed2 = r_seed ** 2
    for xc, yc in SEEDS_MM:
        i0 = max(0, int((xc - r_seed) / (d_cc * 1000.0)) - 2)
        i1 = min(nx, int((xc + r_seed) / (d_cc * 1000.0)) + 3)
        j0 = max(0, int((yc - r_seed) / (dy_row * 1000.0)) - 2)
        j1 = min(ny, int((yc + r_seed) / (dy_row * 1000.0)) + 3)
        sub_d2 = (X2d[j0:j1, i0:i1] - xc) ** 2 + (Y2d[j0:j1, i0:i1] - yc) ** 2
        phi0[j0:j1, i0:i1] = np.where(sub_d2 <= r_seed2, 0.25, phi0[j0:j1, i0:i1])
    return phi0


def extract_h_and_m(solver: GPUBoxFrostSolver):
    mask = solver.phi >= 0.02
    any_f = cp.any(mask, axis=0)
    rev_idx = cp.argmax(mask[::-1, :, :], axis=0)
    top_iz = cp.where(any_f, solver.nz - 1 - rev_idx, 0)
    h_map = cp.asnumpy(cp.where(any_f, (top_iz + 1) * solver.dz * 1000.0, 0.0)).astype(np.float32)
    m_avg = float(cp.mean(cp.sum(solver.phi, axis=0)).item() * solver.dz * solver.rho_frost * 1000.0)
    cov_pct = float(cp.mean(any_f).item() * 100.0)
    del mask, any_f, rev_idx, top_iz
    return h_map, cov_pct, m_avg


def render_frame_pair(
    h_mm: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    lx_mm: float,
    ly_mm: float,
    t_s: float,
    cov_pct: float,
    m_avg: float,
) -> Image.Image:
    """渲染单帧 1280×640 双视窗画面：左 1:1 真实 3D 斜视 + 右真实着色正俯视 + 底部信息条。"""
    h_vis = gaussian_filter(h_mm.astype(np.float32), sigma=0.45)
    h_vis = np.where(h_mm > 0.005, h_vis, 0.0)
    rgb = compute_frost_rgb(h_mm)

    X, Y = np.meshgrid(xs, ys)
    grid = pv.StructuredGrid(X, Y, h_vis)
    grid.point_data["RGB"] = rgb.reshape(-1, 3, order="F")
    plate = pv.Box(bounds=(0.0, lx_mm, 0.0, ly_mm, -0.75, -0.002))

    cx, cy = 0.5 * lx_mm, 0.5 * ly_mm
    span = lx_mm

    plotter = pv.Plotter(off_screen=True, window_size=(700, 580), lighting="none")
    plotter.set_background("#151920", top="#232a35")
    plotter.add_light(pv.Light(position=(cx - 1.3 * span, cy - 0.9 * span, 0.65 * span),
                               focal_point=(cx, cy, 0.15), color=(1.0, 0.98, 0.95), intensity=1.05))
    plotter.add_light(pv.Light(position=(cx + 1.2 * span, cy + 0.8 * span, 1.3 * span),
                               focal_point=(cx, cy, 0.15), color=(0.78, 0.88, 1.0), intensity=0.45))
    plotter.add_light(pv.Light(position=(cx + 0.3 * span, cy + 1.5 * span, 0.45 * span),
                               focal_point=(cx, cy, 0.15), color=(0.90, 0.95, 1.0), intensity=0.35))

    plotter.add_mesh(plate, color="#252c38", ambient=0.20, diffuse=0.55, specular=0.45, specular_power=35.0)
    plotter.add_mesh(grid, scalars="RGB", rgb=True, smooth_shading=True,
                     ambient=0.22, diffuse=0.82, specular=0.14, specular_power=18.0)
    plotter.camera_position = [(0.5, -10.5, 11.5), (cx, cy, 0.12), (0.0, 0.0, 1.0)]
    plotter.camera.view_angle = 32.0
    img_3d = Image.fromarray(plotter.screenshot(return_img=True))
    plotter.close()

    # 右侧：正俯视真实雪白/深蓝金属图（上下翻转使 y 向上），缩放至 540×540
    img_top = Image.fromarray(rgb[::-1, :, :]).resize((540, 540), Image.Resampling.BILINEAR)

    # 拼装 1280×640 高清画布
    canvas = Image.new("RGB", (1280, 640), (21, 25, 32))
    canvas.paste(img_3d, (10, 48))
    canvas.paste(img_top, (725, 68))

    draw = ImageDraw.Draw(canvas)
    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
        font_hud = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 18)
    except Exception:
        font_title = font_sub = font_hud = ImageFont.load_default()

    draw.text((22, 14), "3D Frost-Flower Wave Propagation (12×12 mm, 20 μm hex_prism, True 1:1 Scale)",
              fill=(242, 246, 250), font=font_title)
    draw.text((725, 42), "Top-Down View (12×12 mm)", fill=(195, 210, 226), font=font_sub)

    hud_text = f"t = {t_s:5.1f} s   |   Coverage = {cov_pct:5.1f}%   |   Frost Mass = {m_avg:5.2f} g/m²"
    draw.rectangle([(725, 610), (1265, 636)], fill=(30, 37, 48))
    draw.text((735, 613), hud_text, fill=(235, 245, 255), font=font_hud)
    return canvas


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames_dir = OUT_DIR / "_supp01_frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)

    lx_mm, ly_mm, lz_mm, dx_um = 12.0, 12.0, 2.0, 20.0
    T_wall_C, T_amb_C, rh_amb, h_conv = -15.0, 5.0, 0.75, 25.0
    total_time, dt = 360.0, 0.50
    frame_interval_s = 3.0

    dz = dx_um * 1e-6
    d_cc = dz * np.sqrt(2.0 / np.sqrt(3.0))
    dy_row = 0.5 * np.sqrt(3.0) * d_cc
    nx = int(round((lx_mm * 1e-3) / d_cc))
    ny = int(round((ly_mm * 1e-3) / dy_row))
    nz = int(round((lz_mm * 1e-3) / dz))
    n_cells = nx * ny * nz

    print(f"=== Supp 01: 霜花发展 3D 真实比例动画 ({lx_mm}×{ly_mm}×{lz_mm} mm, {n_cells:,} cells, t=0->{total_time}s) ===", flush=True)
    phi0_2d = build_seeds_2d(nx, ny, d_cc, dy_row)

    cp.get_default_memory_pool().free_all_blocks()
    solver = GPUBoxFrostSolver(
        nx=nx, ny=ny, nz=nz, dx=d_cc, dy=dy_row, dz=dz,
        T_wall=T_wall_C + 273.15, T_amb=T_amb_C + 273.15,
        rh_amb=rh_amb, h_conv=h_conv,
        threshold_mode="hermes", grid_type="hex_prism",
        thermal_conductivity_mode="vrh", diffusion_model="bruggeman",
        boundary_resistance_mode="compensated", pcg_tol=1e-6, pcg_check_every=10,
    )
    solver.phi[0, :, :] = cp.asarray(phi0_2d)
    del phi0_2d

    xs = np.linspace(0.0, lx_mm, nx, dtype=np.float32)
    ys = np.linspace(0.0, ly_mm, ny, dtype=np.float32)

    n_steps = int(round(total_time / dt))
    rec_every = int(round(frame_interval_s / dt))
    frame_idx = 0

    # 保存 t = 0 帧
    h0, cov0, m0 = extract_h_and_m(solver)
    img0 = render_frame_pair(h0, xs, ys, lx_mm, ly_mm, 0.0, cov0, m0)
    img0.save(frames_dir / f"frame_{frame_idx:04d}.png")
    frame_idx += 1

    cp.cuda.Stream.null.synchronize()
    t_start = time.perf_counter()

    for step in range(1, n_steps + 1):
        solver.step(dt)
        if step % rec_every == 0 or step == n_steps:
            cp.cuda.Stream.null.synchronize()
            t_sim = step * dt
            h_map, cov_pct, m_avg = extract_h_and_m(solver)
            img = render_frame_pair(h_map, xs, ys, lx_mm, ly_mm, t_sim, cov_pct, m_avg)
            img.save(frames_dir / f"frame_{frame_idx:04d}.png")
            frame_idx += 1
            if step % (rec_every * 10) == 0 or step == n_steps:
                el = time.perf_counter() - t_start
                print(f"  [t={t_sim:5.1f}s | frame {frame_idx:3d} | {el/60:4.1f}m] cov={cov_pct:5.1f}%, m={m_avg:5.2f} g/m²", flush=True)

    # 末帧停顿 24 帧（约 1.6 秒）便于观感定格
    last_png = frames_dir / f"frame_{frame_idx - 1:04d}.png"
    for k in range(24):
        shutil.copy2(last_png, frames_dir / f"frame_{frame_idx + k:04d}.png")

    mp4_path = OUT_DIR / "supp_01_frost_flower_bloom.mp4"
    gif_path = OUT_DIR / "supp_01_frost_flower_bloom.gif"

    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "15",
            "-i", str(frames_dir / "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
            str(mp4_path),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "12",
            "-i", str(frames_dir / "frame_%04d.png"),
            "-vf", "scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer",
            str(gif_path),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    shutil.rmtree(frames_dir)
    total_el = time.perf_counter() - t_start
    print(f"\n=== Supp 01 动画生成完成 ({total_el/60:.2f} min) ===", flush=True)
    print(f"  MP4: {mp4_path} ({mp4_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    print(f"  GIF: {gif_path} ({gif_path.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
