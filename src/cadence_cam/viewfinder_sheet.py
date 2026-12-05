"""0.3 秒纯 CPU 零 Pillow 依赖 5 宫格 2D 线框取景器接触表（Viewfinder Contact Sheet）。

设计亮点：
  1. 零重型依赖（仅 NumPy + 标准库 `zlib` & `struct` 直接编码真彩色 PNG），Win/macOS/Linux 秒跑；
  2. 在 5 个均匀采样关键帧上精确画出 3D 地面透视网格 + 彩色骨骼火柴人（头球+朝向鼻线、青色躯干、琥珀色手臂、翠绿双腿）；
  3. 9:16 竖屏自动叠加半透明「抖音顶部 13% / 右侧 14% / 底部 28% UI 遮挡安全框」，肉眼 1 秒验收构图是否出画或被字幕遮挡。
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from cadence_cam.composer_and_argue import parse_aspect_ratio
from cadence_cam.pmx_rig import read_pmx_rig_metrics
from cadence_cam.projection_and_shield import project_skeleton_ndc, vmd_cam_to_three_basis
from cadence_cam.skeleton_fk import FK_REQUIRED_BONES, reconstruct_skeleton_trajectory
from cadence_cam.vmd_io import read_vmd_bones, read_vmd_cameras, sample_camera_30fps

# 精简 5x7 ASCII 像素点阵字库（用于角标印制帧号/FOV/Roll，零字体文件依赖）
_FONT_5X7: dict[str, tuple[str, ...]] = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    "#": ("01010", "11111", "01010", "01010", "11111", "01010", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "V": ("10001", "10001", "10001", "10001", "01010", "01010", "00100"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


def _encode_png_rgb(rgb: np.ndarray) -> bytes:
    """用标准库 zlib + struct 将 `(H, W, 3) uint8` 数组编码为标准无损 PNG 字节流。"""
    h, w, _ = rgb.shape
    raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    compressed = zlib.compress(raw_rows, level=6)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", compressed) + _chunk(b"IEND", b"")


def _draw_line(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int], thick: int = 2) -> None:
    h, w, _ = img.shape
    # 防极近平面投影产生超大坐标导致 MemoryError
    lim = max(w, h) * 4
    if not all((-lim <= v <= lim) for v in (x0, y0, x1, y1)):
        x0 = max(-lim, min(lim, x0))
        y0 = max(-lim, min(lim, y0))
        x1 = max(-lim, min(lim, x1))
        y1 = max(-lim, min(lim, y1))
    steps = min(max(w, h) * 3, max(abs(x1 - x0), abs(y1 - y0), 1))
    xs = np.linspace(x0, x1, steps + 1).round().astype(np.int32)
    ys = np.linspace(y0, y1, steps + 1).round().astype(np.int32)
    r = max(0, thick // 2)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            px = xs + dx
            py = ys + dy
            m = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            img[py[m], px[m]] = color


def _draw_circle(img: np.ndarray, cx: int, cy: int, rad: int, color: tuple[int, int, int]) -> None:
    h, w, _ = img.shape
    y0, y1 = max(0, cy - rad), min(h, cy + rad + 1)
    x0, x1 = max(0, cx - rad), min(w, cx + rad + 1)
    if y1 <= y0 or x1 <= x0:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= rad * rad
    img[y0:y1, x0:x1][mask] = color


def _draw_text(img: np.ndarray, x: int, y: int, text: str, color: tuple[int, int, int], scale: int = 2) -> None:
    h, w, _ = img.shape
    cx = x
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for gy, row in enumerate(glyph):
            for gx, bit in enumerate(row):
                if bit == "1":
                    px0 = cx + gx * scale
                    py0 = y + gy * scale
                    if 0 <= py0 and py0 + scale <= h and 0 <= px0 and px0 + scale <= w:
                        img[py0 : py0 + scale, px0 : px0 + scale] = color
        cx += 6 * scale


def render_viewfinder_sheet(
    motion_vmd: Path | str,
    camera_vmd: Path | str,
    out_png: Path | str,
    *,
    pmx_path: Path | str | None = None,
    aspect: str | float = "9:16",
    start_frame: int | None = None,
    end_frame: int | None = None,
    panels: int = 5,
) -> dict[str, Any]:
    """0.3 秒纯 CPU 渲染 5 宫格 2D 线框取景器接触表 PNG（含抖音 9:16 UI 遮挡安全框）。"""
    rig = read_pmx_rig_metrics(pmx_path)
    bones = read_vmd_bones(motion_vmd, bone_filter=FK_REQUIRED_BONES)
    cams = read_vmd_cameras(camera_vmd)
    if not cams:
        raise ValueError(f"相机 VMD 无有效关键帧: {camera_vmd}")

    skel = reconstruct_skeleton_trajectory(bones, rig, start_frame=start_frame, end_frame=end_frame)
    sf, ef = skel["start_frame"], skel["end_frame"]
    n = skel["total_frames"]
    asp = parse_aspect_ratio(aspect)

    cam_s30, _ = sample_camera_30fps(cams, sf, ef)
    ndc = project_skeleton_ndc(skel, cam_s30, aspect=asp)
    cam_pos, _, fwd, cam_x, cam_y, fov = vmd_cam_to_three_basis(cam_s30)

    p_cnt = max(1, min(8, int(panels)))
    if asp < 0.9:
        pw, ph = 270, 480
    elif asp <= 1.1:
        pw, ph = 320, 320
    else:
        pw, ph = 384, 216
    gap = 6
    canvas = np.full((ph + 2 * gap, p_cnt * pw + (p_cnt + 1) * gap, 3), (10, 14, 22), dtype=np.uint8)
    sample_idxs = np.linspace(0, max(0, n - 1), p_cnt).round().astype(int)

    def _to_px(nx: float, ny: float) -> tuple[int, int]:
        return int(round((nx * 0.5 + 0.5) * pw)), int(round((0.5 - ny * 0.5) * ph))

    bone_edges = [
        ("hip", "chest", (56, 189, 248), 3),
        ("chest", "neck", (56, 189, 248), 3),
        ("neck", "face", (125, 211, 252), 2),
        ("l_sh", "r_sh", (56, 189, 248), 2),
        ("l_sh", "l_elbow", (251, 191, 36), 3),
        ("l_elbow", "l_hand", (251, 191, 36), 3),
        ("r_sh", "r_elbow", (251, 191, 36), 3),
        ("r_elbow", "r_hand", (251, 191, 36), 3),
        ("hip", "l_knee", (52, 211, 153), 3),
        ("l_knee", "l_foot", (52, 211, 153), 3),
        ("hip", "r_knee", (52, 211, 153), 3),
        ("r_knee", "r_foot", (52, 211, 153), 3),
    ]

    for pi, fi in enumerate(sample_idxs):
        tile = np.full((ph, pw, 3), (17, 24, 38), dtype=np.uint8)
        # 1. 画三分法暗辅助线
        for frac in (1 / 3, 2 / 3):
            gx, gy = int(pw * frac), int(ph * frac)
            tile[:, gx] = (28, 38, 56)
            tile[gy, :] = (28, 38, 56)

        # 2. 画简单 3D 地面网格（Y=0，在角色脚下 ±18 单位）
        tan_h = float(np.tan(np.radians(fov[fi] * 0.5)))
        cx0 = float(-skel["hip"][fi, 0])
        cz0 = float(skel["hip"][fi, 2])
        for g_off in range(-16, 17, 8):
            pts_a = np.array([[cx0 + g_off, 0.0, cz0 - 16.0], [cx0 + g_off, 0.0, cz0 + 16.0]])
            pts_b = np.array([[cx0 - 16.0, 0.0, cz0 + g_off], [cx0 + 16.0, 0.0, cz0 + g_off]])
            for seg_pts in (pts_a, pts_b):
                rel = seg_pts - cam_pos[fi]
                dp = rel @ fwd[fi]
                if dp[0] > 0.5 and dp[1] > 0.5:
                    x0, y0 = _to_px(float((rel[0] @ cam_x[fi]) / (dp[0] * tan_h * asp)), float((rel[0] @ cam_y[fi]) / (dp[0] * tan_h)))
                    x1, y1 = _to_px(float((rel[1] @ cam_x[fi]) / (dp[1] * tan_h * asp)), float((rel[1] @ cam_y[fi]) / (dp[1] * tan_h)))
                    _draw_line(tile, x0, y0, x1, y1, (40, 54, 78), thick=1)

        # 3. 9:16 竖屏叠加抖音 UI 遮挡安全区警示（顶 13% / 右 14% / 底 28%）
        if asp < 1.0:
            top_h = int(ph * 0.13)
            bot_y = int(ph * 0.72)
            right_x = int(pw * 0.86)
            tile[:top_h] = (tile[:top_h].astype(np.uint16) * 7 // 10 + np.array([25, 10, 14], dtype=np.uint16)).astype(np.uint8)
            tile[bot_y:] = (tile[bot_y:].astype(np.uint16) * 7 // 10 + np.array([25, 10, 14], dtype=np.uint16)).astype(np.uint8)
            tile[top_h:bot_y, right_x:] = (tile[top_h:bot_y, right_x:].astype(np.uint16) * 8 // 10 + np.array([18, 8, 12], dtype=np.uint16)).astype(np.uint8)
            tile[top_h, :] = (160, 70, 80)
            tile[bot_y, :] = (160, 70, 80)

        # 4. 绘制彩色火柴人骨架
        for ka, kb, col, th in bone_edges:
            if ka in ndc and kb in ndc and ndc[ka][fi, 2] > 0.2 and ndc[kb][fi, 2] > 0.2:
                x0, y0 = _to_px(float(ndc[ka][fi, 0]), float(ndc[ka][fi, 1]))
                x1, y1 = _to_px(float(ndc[kb][fi, 0]), float(ndc[kb][fi, 1]))
                _draw_line(tile, x0, y0, x1, y1, col, thick=th)

        # 头部圆圈与双手/双脚节点高亮
        if ndc["face"][fi, 2] > 0.2:
            fx, fy = _to_px(float(ndc["face"][fi, 0]), float(ndc["face"][fi, 1]))
            htx, hty = _to_px(float(ndc["head_top"][fi, 0]), float(ndc["head_top"][fi, 1]))
            rad = max(5, min(26, int(abs(fy - hty) * 0.85)))
            _draw_circle(tile, fx, fy, rad, (248, 250, 252))
        for j_key, j_col in (("l_hand", (255, 220, 100)), ("r_hand", (255, 220, 100)), ("l_foot", (110, 245, 190)), ("r_foot", (110, 245, 190))):
            if ndc[j_key][fi, 2] > 0.2:
                jx, jy = _to_px(float(ndc[j_key][fi, 0]), float(ndc[j_key][fi, 1]))
                _draw_circle(tile, jx, jy, 4, j_col)

        # 5. 顶部半透明条 + 全局帧号 / FOV / Roll 读数
        tile[:26, :] = (8, 12, 20)
        g_frame = int(sf + fi)
        r_deg = int(round(float(np.degrees(cam_s30[fi, 6]))))
        f_deg = int(round(float(fov[fi])))
        _draw_text(tile, 8, 6, f"#{g_frame} F:{f_deg} R:{r_deg}", (240, 248, 255), scale=2)

        x_off = gap + pi * (pw + gap)
        canvas[gap : gap + ph, x_off : x_off + pw] = tile

    dst = Path(out_png).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(_encode_png_rgb(canvas))
    return {
        "ok": True,
        "command": "sheet",
        "sheet_path": str(dst),
        "width": int(canvas.shape[1]),
        "height": int(canvas.shape[0]),
        "panels": p_cnt,
        "sampled_frames": [int(sf + i) for i in sample_idxs],
    }
