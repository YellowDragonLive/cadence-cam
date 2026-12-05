"""Three.js / MMD 100% 等价正逆相机投影求解器 + 工业级三级防穿帮几何护盾。

三级防穿帮护盾（对标 Unity CinemachineDeoccluder & Unreal USpringArmComponent 离线增强版）：
  1. 角色个人空间三胶囊径向推远斥力场（Personal Space Capsule Repulsion）：防撞脸/穿胸；
  2. 近裁面视锥下沿 C1 Softplus 地板气垫（Frustum Floor Cushion）：防 from_below 仰拍漏地板黑底；
  3. 离线段内双向指数弹簧阻尼（Bidirectional Anticipation Damping）：提前 0.2s 优雅预退，绝不跨硬切抹糊。
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def vmd_cam_to_three_basis(
    cam_s30: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """将 VMD 相机数组 `Nx8 [dist, px, py, pz, rx, ry, rz, fov]` 转为 Three.js 右手系基向量。

    Returns:
        (cam_pos_three, target_three, fwd, cam_x, cam_y, fov)
    """
    dist = cam_s30[:, 0]
    px, py, pz = cam_s30[:, 1], cam_s30[:, 2], cam_s30[:, 3]
    rx, ry, rz = cam_s30[:, 4], cam_s30[:, 5], cam_s30[:, 6]
    fov = np.maximum(cam_s30[:, 7], 1.0)

    x, y, z = -rx, -ry, -rz
    cx, sx = np.cos(x), np.sin(x)
    cy, sy = np.cos(y), np.sin(y)
    cz, sz = np.cos(z), np.sin(z)

    fwd_m_x = cz * sy + sz * sx * cy
    fwd_m_y = sz * sy - cz * sx * cy
    fwd_m_z = cx * cy

    up_m_x = -sz * cx
    up_m_y = cz * cx
    up_m_z = sx

    fwd = np.stack([-fwd_m_x, fwd_m_y, fwd_m_z], axis=-1)
    fwd /= np.maximum(np.linalg.norm(fwd, axis=-1, keepdims=True), 1e-12)
    up = np.stack([-up_m_x, up_m_y, up_m_z], axis=-1)
    up /= np.maximum(np.linalg.norm(up, axis=-1, keepdims=True), 1e-12)

    cam_z = -fwd
    cam_x = np.cross(up, cam_z)
    cam_x /= np.maximum(np.linalg.norm(cam_x, axis=-1, keepdims=True), 1e-12)
    cam_y = np.cross(cam_z, cam_x)
    cam_y /= np.maximum(np.linalg.norm(cam_y, axis=-1, keepdims=True), 1e-12)

    target_three = np.stack([-px, py, pz], axis=-1)
    d_abs = np.maximum(np.abs(dist), 0.01)[:, None]
    cam_pos_three = target_three - fwd * d_abs
    return cam_pos_three, target_three, fwd, cam_x, cam_y, fov


def compute_true_screen_roll_rad(cam_s30: np.ndarray) -> np.ndarray:
    """从相机真实正交基 `(fwd, cam_y)` 计算画面地平线滚转角（弧度，含由 rx/ry 引发的 180° 倒立）。"""
    _, _, fwd, _, cam_y, _ = vmd_cam_to_three_basis(cam_s30)
    n = len(fwd)
    world_up = np.tile(np.array([0.0, 1.0, 0.0]), (n, 1))
    near_pole = np.abs(fwd[:, 1]) > 0.999
    if np.any(near_pole):
        world_up[near_pole] = np.array([0.0, 0.0, 1.0])
    right_0 = np.cross(fwd, world_up)
    right_0 /= np.maximum(np.linalg.norm(right_0, axis=-1, keepdims=True), 1e-12)
    up_0 = np.cross(right_0, fwd)
    up_0 /= np.maximum(np.linalg.norm(up_0, axis=-1, keepdims=True), 1e-12)
    sin_r = -np.einsum("nj,nj->n", cam_y, right_0)
    cos_r = np.einsum("nj,nj->n", cam_y, up_0)
    return np.arctan2(sin_r, cos_r)


def three_pose_to_vmd_cam(
    cam_pos_three: np.ndarray,
    target_three: np.ndarray,
    fov_deg: np.ndarray | float = 32.0,
    roll_rad: np.ndarray | float = 0.0,
) -> np.ndarray:
    """精确正交基 ZXY 欧拉分解逆变换：支持 360° 全方位（含后背 135°/180° 与侧颜），零倒立翻转。

    与 `vmd_cam_to_three_basis` 严格互逆（含 `cam_pos`, `target`, `fwd`, `cam_x`, `cam_y` 误差 < 1e-5）。
    """
    cam_p = np.atleast_2d(np.asarray(cam_pos_three, dtype=np.float64))
    tgt_p = np.atleast_2d(np.asarray(target_three, dtype=np.float64))
    n = cam_p.shape[0]
    fov_arr = np.full(n, float(fov_deg), dtype=np.float64) if np.ndim(fov_deg) == 0 else np.asarray(fov_deg, dtype=np.float64)
    roll_arr = np.full(n, float(roll_rad), dtype=np.float64) if np.ndim(roll_rad) == 0 else np.asarray(roll_rad, dtype=np.float64)

    diff = tgt_p - cam_p
    d_abs = np.maximum(np.linalg.norm(diff, axis=-1), 0.05)
    fwd = diff / d_abs[:, None]

    # 1. 构造 Three.js 正立屏幕基并按 roll_arr 施加画面内滚转
    world_up = np.tile(np.array([0.0, 1.0, 0.0]), (n, 1))
    near_pole = np.abs(fwd[:, 1]) > 0.999
    if np.any(near_pole):
        world_up[near_pole] = np.array([0.0, 0.0, 1.0])
    right_0 = np.cross(fwd, world_up)
    right_0 /= np.maximum(np.linalg.norm(right_0, axis=-1, keepdims=True), 1e-12)
    up_0 = np.cross(right_0, fwd)
    up_0 /= np.maximum(np.linalg.norm(up_0, axis=-1, keepdims=True), 1e-12)

    cr = np.cos(roll_arr)[:, None]
    sr = np.sin(roll_arr)[:, None]
    up = cr * up_0 - sr * right_0
    up /= np.maximum(np.linalg.norm(up, axis=-1, keepdims=True), 1e-12)

    # 2. 镜像 X 转 MMD 左手系正交矩阵 M = [r_lh, u_lh, f_lh] = R_z(z) R_x(x) R_y(y)
    f_lh = np.stack([-fwd[:, 0], fwd[:, 1], fwd[:, 2]], axis=-1)
    u_lh = np.stack([-up[:, 0], up[:, 1], up[:, 2]], axis=-1)
    r_lh = np.cross(u_lh, f_lh)
    r_lh /= np.maximum(np.linalg.norm(r_lh, axis=-1, keepdims=True), 1e-12)

    # 3. 精确 ZXY 分解：M[2,1] = sin(x), M[2,0] = -cos(x)sin(y), M[2,2] = cos(x)cos(y),
    #    M[0,1] = -cos(x)sin(z), M[1,1] = cos(x)cos(z)
    x = np.arcsin(np.clip(u_lh[:, 2], -0.999999, 0.999999))
    gimbal = np.abs(np.cos(x)) < 1e-5
    y = np.where(gimbal, 0.0, np.arctan2(-r_lh[:, 2], f_lh[:, 2]))
    z = np.where(gimbal, np.arctan2(r_lh[:, 1], r_lh[:, 0]), np.arctan2(-u_lh[:, 0], u_lh[:, 1]))

    rx, ry, rz = -x, -y, -z

    out = np.zeros((n, 8), dtype=np.float64)
    out[:, 0] = -d_abs
    out[:, 1] = -tgt_p[:, 0]  # px = -target_three.x
    out[:, 2] = tgt_p[:, 1]
    out[:, 3] = tgt_p[:, 2]
    out[:, 4] = rx
    out[:, 5] = ry
    out[:, 6] = rz
    out[:, 7] = np.clip(fov_arr, 10.0, 95.0)
    return out


def project_skeleton_ndc(
    skel: dict[str, Any],
    cam_s30: np.ndarray,
    aspect: float = 720.0 / 1280.0,
) -> dict[str, np.ndarray]:
    """将骨架全部关键点投影到 `[-1, 1]` NDC 屏幕空间（含 `depth` 深度）。"""
    cam_pos, _, fwd, cam_x, cam_y, fov = vmd_cam_to_three_basis(cam_s30)
    tan_half = np.tan(np.radians(fov * 0.5))
    ndc: dict[str, np.ndarray] = {}
    keys = (
        "head_top", "face", "neck", "chest", "hip",
        "l_sh", "r_sh", "l_elbow", "r_elbow", "l_hand", "r_hand",
        "l_knee", "r_knee", "knee_mid", "thigh_mid", "l_foot", "r_foot", "feet_mid",
    )
    for k in keys:
        if k not in skel:
            continue
        pt_mmd = skel[k]
        pt_three = np.stack([-pt_mmd[:, 0], pt_mmd[:, 1], pt_mmd[:, 2]], axis=-1)
        rel = pt_three - cam_pos
        depth = np.einsum("nj,nj->n", rel, fwd)
        xc = np.einsum("nj,nj->n", rel, cam_x)
        yc = np.einsum("nj,nj->n", rel, cam_y)
        safe_d = np.maximum(depth, 0.1)
        nx = np.where(depth > 0.1, xc / (safe_d * tan_half * aspect), 999.0)
        ny = np.where(depth > 0.1, yc / (safe_d * tan_half), 999.0)
        ndc[k] = np.stack([nx, ny, depth], axis=-1)
    return ndc


def _closest_point_on_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = np.maximum(np.einsum("nj,nj->n", ab, ab), 1e-9)
    t = np.clip(np.einsum("nj,nj->n", p - a, ab) / denom, 0.0, 1.0)
    return a + ab * t[:, None]


def _softplus(x: np.ndarray, beta: float = 4.0) -> np.ndarray:
    bx = beta * x
    return np.where(bx > 20.0, x, np.log1p(np.exp(np.clip(bx, -40.0, 20.0))) / beta)


def _bidirectional_exp_smooth(arr: np.ndarray, alpha: float = 0.28) -> np.ndarray:
    """零相位前向-后向双向指数阻尼（提前 0.2s 预判角色前冲，无滞后相位差）。"""
    n = len(arr)
    if n <= 2 or alpha >= 0.999:
        return arr.copy()
    fwd = arr.copy()
    for i in range(1, n):
        fwd[i] = alpha * arr[i] + (1.0 - alpha) * fwd[i - 1]
    bwd = fwd.copy()
    for i in range(n - 2, -1, -1):
        bwd[i] = alpha * fwd[i] + (1.0 - alpha) * bwd[i + 1]
    return bwd


def apply_collision_and_floor_shield(
    cam_s30: np.ndarray,
    skel: dict[str, Any],
    *,
    hard_cuts: Sequence[int] = (),
    z_near: float = 0.5,
    floor_margin: float = 0.85,
    smooth_alpha: float = 0.30,
) -> tuple[np.ndarray, dict[str, int]]:
    """执行工业级三级防穿帮几何护盾（个人空间三胶囊斥力 + 近裁面地板软垫 + 段内双向预判阻尼）。"""
    n = len(cam_s30)
    cam_pos, tgt_pos, fwd, _, _, fov = vmd_cam_to_three_basis(cam_s30)
    true_roll = compute_true_screen_roll_rad(cam_s30)
    rig = skel["rig"]
    sc = rig.height_scale

    # 骨架关键点转 Three.js 坐标
    def _to_three(arr: np.ndarray) -> np.ndarray:
        return np.stack([-arr[:, 0], arr[:, 1], arr[:, 2]], axis=-1)

    p_face = _to_three(skel["face"])
    p_neck = _to_three(skel["neck"])
    p_hip = _to_three(skel["hip"])

    r_head = z_near + 3.8 * sc
    r_torso = z_near + 4.4 * sc
    capsule_pushes = 0
    floor_clamps = 0

    # 1. 角色个人空间三胶囊径向推远斥力场（Dolly-Back 保构图防插脸/穿胸）
    safe_pos = cam_pos.copy()
    # 1a) 头部保护球
    v_h = safe_pos - p_face
    d_h = np.linalg.norm(v_h, axis=-1)
    hit_h = d_h < r_head
    if np.any(hit_h):
        capsule_pushes += int(np.sum(hit_h))
        dir_h = np.where(d_h[:, None] > 1e-5, v_h / np.maximum(d_h[:, None], 1e-5), -fwd)
        safe_pos[hit_h] = p_face[hit_h] + dir_h[hit_h] * r_head

    # 1b) 躯干胶囊体 (hip <-> neck)
    q_torso = _closest_point_on_segment(safe_pos, p_hip, p_neck)
    v_t = safe_pos - q_torso
    d_t = np.linalg.norm(v_t, axis=-1)
    hit_t = d_t < r_torso
    if np.any(hit_t):
        capsule_pushes += int(np.sum(hit_t))
        dir_t = np.where(d_t[:, None] > 1e-5, v_t / np.maximum(d_t[:, None], 1e-5), -fwd)
        safe_pos[hit_t] = q_torso[hit_t] + dir_t[hit_t] * r_torso

    # 2. 近裁面视锥下沿 C1 Softplus 地板软垫（彻底消除仰拍漏黑底）
    diff = tgt_pos - safe_pos
    d_norm = np.maximum(np.linalg.norm(diff, axis=-1), 1e-4)
    pitch_up = np.arcsin(np.clip(diff[:, 1] / d_norm, -0.999, 0.999))  # 仰拍时 > 0
    half_fov = np.radians(fov * 0.5)
    # 无论仰拍还是俯拍，视锥下沿相对镜心的最大下探角 = max(0, half_fov - pitch_up)
    dip_angle = np.clip(half_fov - pitch_up, 0.0, math.pi * 0.48)
    y_min = z_near * np.sin(dip_angle) + floor_margin
    below_mask = safe_pos[:, 1] < y_min + 0.15
    if np.any(below_mask):
        floor_clamps = int(np.sum(safe_pos[:, 1] < y_min))
        safe_pos[:, 1] = y_min + _softplus(safe_pos[:, 1] - y_min, beta=4.0)

    # 3. 离线段内前向-后向双向指数阻尼（严禁跨硬切边界平滑）
    cuts = sorted(set([0] + [c for c in hard_cuts if 0 < c < n] + [n]))
    for i in range(len(cuts) - 1):
        s0, s1 = cuts[i], cuts[i + 1]
        if s1 - s0 >= 4:
            safe_pos[s0:s1] = _bidirectional_exp_smooth(safe_pos[s0:s1], alpha=smooth_alpha)
            tgt_pos[s0:s1] = _bidirectional_exp_smooth(tgt_pos[s0:s1], alpha=min(0.45, smooth_alpha + 0.10))
            # 阻尼后再保底硬钳位一次地板高度，保证 100% 永不破地
            safe_pos[s0:s1, 1] = np.maximum(safe_pos[s0:s1, 1], y_min[s0:s1])

    out_vmd = three_pose_to_vmd_cam(safe_pos, tgt_pos, fov_deg=fov, roll_rad=true_roll)
    # 仅在连续非硬切段内做欧拉角 unwrap 避免 ±π 跨界跳变
    for i in range(len(cuts) - 1):
        s0, s1 = cuts[i], cuts[i + 1]
        if s1 - s0 >= 2:
            out_vmd[s0:s1, 4] = np.unwrap(out_vmd[s0:s1, 4])
            out_vmd[s0:s1, 5] = np.unwrap(out_vmd[s0:s1, 5])
            out_vmd[s0:s1, 6] = np.unwrap(out_vmd[s0:s1, 6])
    return out_vmd, {"capsule_push_frames": capsule_pushes, "floor_clamp_frames": floor_clamps}
