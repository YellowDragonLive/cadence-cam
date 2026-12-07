"""电影级特技名场面积木合成器（4 块高辨识度物理运动学运镜积木）。

包含：
  1. `hand_frame` (`Hand_Frame_Intro`): 85mm 长焦前景手势破焦开场（无前伸手时平滑退化为长焦锁眼呼吸推镜）；
  2. `spine_dutch` (`Spine_Dutch_Groove`): 脊柱侧倾跟随荷兰斜角（首尾余弦归零，ai_ref 自动限幅 <= 1.8°）；
  3. `whip_snap_cu` (`Whip_Orbit_Snap_CU`): 借转身高位俯拍甩镜冲脸急刹（顺舞者旋转同向绕背至正面指数急刹锁眼）；
  4. `extreme_wide_hold` (`Contrast_Extreme_Wide_Outro`): 尾拍 Δ1帧硬切极远景孤影留白（64% 环境留白对称构图）。
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from cadence_cam.projection_and_shield import (
    compute_true_screen_roll_rad,
    three_pose_to_vmd_cam,
    vmd_cam_to_three_basis,
)

STUNT_RIG_MOVES: frozenset[str] = frozenset({
    "hand_frame",
    "spine_dutch",
    "whip_snap_cu",
    "extreme_wide_hold",
    "scroll_thirds",
    "sleeve_follow",
})


def _to_three(arr: np.ndarray) -> np.ndarray:
    """将 MMD 左手系点列转回 Three.js 右手系点列。"""
    return np.stack([-arr[:, 0], arr[:, 1], arr[:, 2]], axis=-1)


def _cosine_taper_envelope(length: int, ramp_max: int = 12) -> np.ndarray:
    """生成段首尾余弦包络窗（首尾严格归零，避免连续段衔接产生 Roll 阶跃）。"""
    env = np.ones(length, dtype=np.float64)
    ramp = min(ramp_max, length // 3)
    if ramp >= 2:
        k = np.arange(ramp, dtype=np.float64)
        win = 0.5 - 0.5 * np.cos(math.pi * k / float(ramp))
        env[:ramp] = win
        env[-ramp:] = win[::-1]
    elif length >= 1:
        env[0] = 0.0
        env[-1] = 0.0
    return env


def _smooth_target_deadzone(tgt_raw: np.ndarray, sc: float, *, tight: bool) -> np.ndarray:
    """与基础积木同源的 Deadzone 水平/垂直柔跟，防微抖又不丢脸。"""
    length = len(tgt_raw)
    tgt_smooth = tgt_raw.copy()
    if length < 4:
        return tgt_smooth
    dead_r = (0.20 if tight else 0.78) * sc
    pull_gain = 0.68 if tight else 0.25
    y_gain = 0.62 if tight else 0.24
    cur = tgt_raw[0].copy()
    for i in range(1, length):
        delta = tgt_raw[i] - cur
        horiz = math.hypot(float(delta[0]), float(delta[2]))
        if horiz > dead_r:
            pull = (horiz - dead_r) / max(horiz, 1e-6)
            cur[0] += delta[0] * pull * pull_gain
            cur[2] += delta[2] * pull * pull_gain
        cur[1] += (tgt_raw[i, 1] - cur[1]) * y_gain
        tgt_smooth[i] = cur
    return tgt_smooth


def _toric_dist(
    span_h: np.ndarray,
    span_w: np.ndarray,
    fov_arr: np.ndarray,
    fill_ratio: float,
    aspect: float,
    target_mode: str,
) -> np.ndarray:
    """由垂直占屏比与水平防切手脚约束反解相机距离。"""
    tan_v = np.tan(np.radians(fov_arr * 0.5))
    dist_v = (span_h / max(fill_ratio, 0.28)) / (2.0 * tan_v)
    h_fill = 0.84 if target_mode == "ai_ref" else 0.88
    dist_h = (span_w / h_fill) / (2.0 * tan_v * max(aspect, 0.35))
    return np.maximum(dist_v, dist_h)


def _spherical_cam_pos(
    tgt: np.ndarray,
    dist: np.ndarray,
    pitch: np.ndarray,
    yaw: np.ndarray,
) -> np.ndarray:
    """Three.js 右手系球坐标转世界相机位置（角色默认面朝 -Z，yaw=0 位于目标 -Z 侧）。"""
    cos_p = np.cos(pitch)
    cam_pos = np.zeros_like(tgt, dtype=np.float64)
    cam_pos[:, 0] = tgt[:, 0] + dist * cos_p * np.sin(yaw)
    cam_pos[:, 1] = tgt[:, 1] + dist * np.sin(pitch)
    cam_pos[:, 2] = tgt[:, 2] - dist * cos_p * np.cos(yaw)
    return cam_pos


def blend_camera_transition_spherical(cam_full: np.ndarray, s0: int, blend: int) -> None:
    """在球坐标 `(dist, pitch, yaw)` 轨道弧线上做五次多项式平滑过渡（绕人弧线永不穿胸/穿头）。"""
    n = len(cam_full)
    if blend < 2 or n < 3:
        return
    i_lo, i_hi = max(0, s0 - blend), min(n - 1, s0 + blend)
    if i_hi <= i_lo:
        return
    ends = np.stack([cam_full[i_lo], cam_full[i_hi]], axis=0)
    epos, etgt, _, _, _, efov = vmd_cam_to_three_basis(ends)
    eroll = compute_true_screen_roll_rad(ends)

    rel = epos - etgt
    edist = np.maximum(np.linalg.norm(rel, axis=-1), 0.1)
    epitch = np.arcsin(np.clip(rel[:, 1] / edist, -0.999, 0.999))
    eyaw = np.arctan2(rel[:, 0], -rel[:, 2])

    dyaw = math.atan2(math.sin(float(eyaw[1] - eyaw[0])), math.cos(float(eyaw[1] - eyaw[0])))
    droll = math.atan2(math.sin(float(eroll[1] - eroll[0])), math.cos(float(eroll[1] - eroll[0])))

    span = i_hi - i_lo
    t_arr = np.linspace(0.0, 1.0, span + 1, dtype=np.float64)
    w_arr = t_arr * t_arr * t_arr * (10.0 + t_arr * (-15.0 + 6.0 * t_arr))

    b_tgt = etgt[0:1] * (1.0 - w_arr[:, None]) + etgt[1:2] * w_arr[:, None]
    b_dist = edist[0] * (1.0 - w_arr) + edist[1] * w_arr
    b_pitch = epitch[0] * (1.0 - w_arr) + epitch[1] * w_arr
    b_yaw = eyaw[0] + dyaw * w_arr
    b_fov = efov[0] * (1.0 - w_arr) + efov[1] * w_arr
    b_roll = eroll[0] + droll * w_arr
    b_pos = _spherical_cam_pos(b_tgt, b_dist, b_pitch, b_yaw)
    cam_full[i_lo : i_hi + 1] = three_pose_to_vmd_cam(b_pos, b_tgt, fov_deg=b_fov, roll_rad=b_roll)


def synthesize_stunt_brick(
    spec: Any,
    skel: dict[str, Any],
    s0: int,
    s1: int,
    *,
    aspect: float = 720.0 / 1280.0,
    target_mode: str = "social",
    pitch_override_deg: float | None = None,
    yaw_offset_deg: float = 0.0,
    azimuth_mirror: float = 1.0,
) -> np.ndarray:
    """求解 4 块电影级特技积木的 `(L, 8)` VMD 相机轨迹。"""
    if s1 <= s0:
        return np.zeros((0, 8), dtype=np.float64)
    length = int(s1 - s0)
    u = np.linspace(0.0, 1.0, length, dtype=np.float64)
    u_smooth = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
    rig = skel["rig"]
    sc = rig.height_scale
    kin = skel["kinetics"]
    mirror = -1.0 if azimuth_mirror < 0 else 1.0

    face = _to_three(skel["face"][s0:s1])
    head_top = _to_three(skel["head_top"][s0:s1])
    chest = _to_three(skel["chest"][s0:s1])
    hip = _to_three(skel["hip"][s0:s1])
    l_hand = _to_three(skel["l_hand"][s0:s1])
    r_hand = _to_three(skel["r_hand"][s0:s1])
    feet_mid = _to_three(skel["feet_mid"][s0:s1])
    l_foot = _to_three(skel["l_foot"][s0:s1])
    r_foot = _to_three(skel["r_foot"][s0:s1])

    # 角色当前帧真实水平朝向角（面朝 -Z 时为 0）
    yaw_unwrapped = kin.get("yaw_unwrapped")
    char_yaw = yaw_unwrapped[s0:s1].astype(np.float64) if yaw_unwrapped is not None else np.zeros(length, dtype=np.float64)
    # 以段首/段尾温和跟随角色朝向，避免原地微小晃头带动整机乱转
    char_yaw_mean = float(np.median(char_yaw))

    move = str(spec.rig_move)

    if move == "hand_frame":
        # 1. 前景手势破焦开场（85mm 长焦窄角 FOV 23->22°，视线穿过前伸手锁死眉心）
        fov_base = 28.0 if target_mode == "ai_ref" else float(spec.fov_deg)
        fov_arr = fov_base - 1.0 * u_smooth
        top_y = np.maximum(head_top[:, 1] + 0.65 * sc, face[:, 1] + 1.5 * sc)
        bot_y = chest[:, 1] - 0.6 * sc
        span_h = np.maximum(top_y - bot_y, 3.8 * sc)
        span_w = np.full(length, 3.6 * sc, dtype=np.float64)

        reach = kin.get("hand_front_reach", np.zeros(skel["total_frames"], dtype=np.float64))[s0:s1]
        is_right = kin.get("lead_hand_is_right", np.ones(skel["total_frames"], dtype=bool))[s0:s1]
        lead_hand = np.where(is_right[:, None], r_hand, l_hand)
        has_reach = float(np.max(reach)) > 0.25 if length else False

        tgt_raw = face.copy()
        tgt_raw[:, 1] = 0.52 * (top_y + bot_y) + 0.12 * sc
        if has_reach:
            w_hand = 0.18 * np.clip(reach, 0.0, 1.0)[:, None]
            tgt_raw = tgt_raw * (1.0 - w_hand) + lead_hand * w_hand
            side_sign = 1.0 if float(np.mean(is_right)) >= 0.5 else -1.0
            yaw_pref = side_sign * 7.0 * mirror
        else:
            yaw_pref = float(spec.yaw_deg) * mirror
        if aspect >= 1.2:
            tgt_raw[:, 1] -= 0.06 * span_h

        tgt_smooth = _smooth_target_deadzone(tgt_raw, sc, tight=True)
        dist_base = _toric_dist(span_h, span_w, fov_arr, float(spec.fill_ratio), aspect, target_mode)
        dist_arr = dist_base * (1.08 - 0.14 * u_smooth)
        pitch_val = float(spec.pitch_deg if pitch_override_deg is None else pitch_override_deg)
        pitch_arr = np.full(length, math.radians(pitch_val), dtype=np.float64)
        yaw_arr = char_yaw_mean + np.radians(yaw_pref + float(yaw_offset_deg) - 4.0 * mirror * (u_smooth - 0.5))
        roll_arr = np.zeros(length, dtype=np.float64)
        cam_pos = _spherical_cam_pos(tgt_smooth, dist_arr, pitch_arr, yaw_arr)
        return three_pose_to_vmd_cam(cam_pos, tgt_smooth, fov_deg=fov_arr, roll_rad=roll_arr)

    if move == "spine_dutch":
        # 2. 脊柱跟随荷兰斜角（随下腰/侧倾动态倾斜地平线，首尾余弦包络归零）
        fov_base = 28.5 if target_mode == "ai_ref" else float(spec.fov_deg)
        fov_arr = np.full(length, fov_base, dtype=np.float64)
        top_y = head_top[:, 1] + 0.9 * sc
        bot_y = hip[:, 1] - 1.4 * sc
        span_h = np.maximum(top_y - bot_y, 7.2 * sc)
        span_w = np.maximum(np.abs(l_hand[:, 0] - r_hand[:, 0]) * 0.72 + 2.2 * sc, 5.2 * sc)

        tgt_raw = 0.58 * chest + 0.42 * hip
        tgt_raw[:, 1] = 0.50 * (top_y + bot_y)
        if aspect >= 1.2:
            tgt_raw[:, 1] -= 0.06 * span_h
        tgt_smooth = _smooth_target_deadzone(tgt_raw, sc, tight=False)

        dist_base = _toric_dist(span_h, span_w, fov_arr, float(spec.fill_ratio), aspect, target_mode)
        dist_arr = dist_base * (1.04 - 0.09 * u_smooth)
        pitch_val = float(spec.pitch_deg if pitch_override_deg is None else pitch_override_deg)
        pitch_arr = np.full(length, math.radians(pitch_val), dtype=np.float64)
        yaw_deg = float(spec.yaw_deg) * mirror + float(yaw_offset_deg)
        yaw_arr = char_yaw_mean + np.radians(yaw_deg) + np.radians(14.0 * mirror) * (u_smooth - 0.5)

        tilt_seg = kin.get("torso_tilt_rad", np.zeros(skel["total_frames"], dtype=np.float64))[s0:s1]
        max_roll = math.radians(1.8 if target_mode == "ai_ref" else 10.5)
        if float(np.max(np.abs(tilt_seg))) >= math.radians(4.0):
            raw_roll = 0.65 * tilt_seg
        else:
            # 动作本身侧倾较小时叠加一缕柔和斜角律动，保证画面张力可见
            amp = math.radians(1.5 if target_mode == "ai_ref" else 6.8)
            raw_roll = amp * mirror * np.sin(math.pi * u)
        roll_arr = np.clip(raw_roll, -max_roll, max_roll) * _cosine_taper_envelope(length, ramp_max=12)
        cam_pos = _spherical_cam_pos(tgt_smooth, dist_arr, pitch_arr, yaw_arr)
        return three_pose_to_vmd_cam(cam_pos, tgt_smooth, fov_deg=fov_arr, roll_rad=roll_arr)

    if move == "whip_snap_cu":
        # 3. 借转身高位俯拍甩镜冲脸急刹（顺舞者旋转同向甩镜绕背 -> 指数急刹怼脸锁眼）
        vel_seg = kin.get("yaw_vel_signed", np.zeros(skel["total_frames"], dtype=np.float64))[s0:s1]
        peak_idx = int(np.argmax(np.abs(vel_seg))) if length else 0
        peak_vel = float(vel_seg[peak_idx]) if length else 0.0
        spin_sign = (1.0 if peak_vel >= 0.0 else -1.0) if abs(peak_vel) > 1e-4 else mirror

        # 指数急刹进度曲线：前段高速甩过背影，u≈0.65 后急刹锁眼微呼吸
        exp_pow = 2.2 if target_mode == "ai_ref" else 3.4
        ease = 1.0 - np.power(1.0 - u, exp_pow)

        # 焦点从胸腰平滑上抬锁死眉眼
        cu_top = np.maximum(head_top[:, 1] + 0.65 * sc, face[:, 1] + 1.45 * sc)
        cu_bot = chest[:, 1] - 0.5 * sc
        cu_span_h = np.maximum(cu_top - cu_bot, 3.6 * sc)
        wide_span_h = np.maximum((head_top[:, 1] + 1.0 * sc) - (hip[:, 1] - 2.2 * sc), 9.0 * sc)
        span_h = wide_span_h * (1.0 - ease) + cu_span_h * ease
        span_w = (5.4 * sc) * (1.0 - ease) + (3.4 * sc) * ease

        tgt_start = 0.55 * chest + 0.45 * hip
        tgt_end = face.copy()
        tgt_end[:, 1] = 0.52 * (cu_top + cu_bot) + 0.10 * sc
        tgt_raw = tgt_start * (1.0 - ease[:, None]) + tgt_end * ease[:, None]
        if aspect >= 1.2:
            tgt_raw[:, 1] -= 0.06 * span_h
        tgt_smooth = _smooth_target_deadzone(tgt_raw, sc, tight=True)

        if target_mode == "ai_ref":
            fov_arr = 32.0 - 4.0 * ease
            # 顺舞者旋转同向绕背至正面急刹（spin_sign=+1 时 yaw 递增：-82° -> -6°）
            start_yaw_deg, end_yaw_deg = -spin_sign * 82.0, -spin_sign * 6.0
            start_pitch_deg, end_pitch_deg = 12.0, -2.0
        else:
            fov_arr = 28.0 - 4.5 * ease
            # 顺舞者旋转同向甩镜绕背至正面急刹（spin_sign=+1 时 yaw 递增：-148° -> -6°）
            start_yaw_deg, end_yaw_deg = -spin_sign * 148.0, -spin_sign * 6.0
            start_pitch_deg, end_pitch_deg = 20.0, -2.5

        dist_base = _toric_dist(span_h, span_w, fov_arr, float(spec.fill_ratio), aspect, target_mode)
        dist_arr = dist_base * (1.24 * (1.0 - ease) + 0.94 * ease)
        pitch_arr = np.radians(start_pitch_deg * (1.0 - ease) + end_pitch_deg * ease)
        # 锚定尾段角色朝向，确保急刹落地瞬间严格正对角色眉眼
        end_char_yaw = float(char_yaw[-1]) if length else 0.0
        yaw_arr = end_char_yaw + np.radians(start_yaw_deg * (1.0 - ease) + end_yaw_deg * ease + float(yaw_offset_deg))
        roll_arr = np.zeros(length, dtype=np.float64)
        cam_pos = _spherical_cam_pos(tgt_smooth, dist_arr, pitch_arr, yaw_arr)
        return three_pose_to_vmd_cam(cam_pos, tgt_smooth, fov_deg=fov_arr, roll_rad=roll_arr)

    if move == "scroll_thirds":
        # 5. 画卷三分留白慢摇（按头部/躯干朝向在屏幕视线前方施加黄金分割偏心留白 + 超慢反向视差）
        fov_base = 28.0 if target_mode == "ai_ref" else float(spec.fov_deg)
        fov_arr = np.full(length, fov_base, dtype=np.float64)
        top_y = np.maximum(head_top[:, 1] + 1.0 * sc, np.maximum(l_hand[:, 1], r_hand[:, 1]) + 0.8 * sc)
        bot_y = np.minimum(0.0, np.minimum(l_foot[:, 1], r_foot[:, 1])) - 0.6 * sc
        span_h = np.maximum(top_y - bot_y, 14.0 * sc)
        span_w = np.maximum(
            8.2 * sc,
            np.maximum(np.abs(l_hand[:, 0] - r_hand[:, 0]), np.abs(l_foot[:, 0] - r_foot[:, 0])) + 3.0 * sc,
        )

        tgt_raw = 0.45 * hip + 0.35 * chest + 0.20 * feet_mid
        tgt_raw[:, 1] = 0.50 * (top_y + bot_y)
        if aspect >= 1.2:
            tgt_raw[:, 1] -= 0.03 * span_h
        elif target_mode == "social" and aspect < 0.8:
            tgt_raw[:, 1] -= 0.06 * span_h
        tgt_center = _smooth_target_deadzone(tgt_raw, sc, tight=False)

        strength = float(spec.move_strength) * (0.65 if target_mode == "ai_ref" else 1.0)
        yaw_deg = float(spec.yaw_deg) * mirror + float(yaw_offset_deg)
        yaw_arr = char_yaw_mean + np.radians(yaw_deg) - np.radians(18.0 * strength * mirror) * (2.0 * u_smooth - 1.0)
        pitch_val = float(spec.pitch_deg if pitch_override_deg is None else pitch_override_deg)
        pitch_arr = np.full(length, math.radians(pitch_val), dtype=np.float64)

        # 相机水平右方向 cam_right = cross(fwd_xz, world_up) = (-cos(yaw), 0, -sin(yaw))
        cam_right = np.stack([-np.cos(yaw_arr), np.zeros(length, dtype=np.float64), -np.sin(yaw_arr)], axis=-1)
        fwd_src = skel.get("head_forward")
        if fwd_src is None:
            fwd_src = skel.get("body_forward")
        if fwd_src is not None:
            hf3 = _to_three(fwd_src[s0:s1])
            hf_xz = np.stack([hf3[:, 0], np.zeros(length, dtype=np.float64), hf3[:, 2]], axis=-1)
            hf_norm = np.maximum(np.linalg.norm(hf_xz, axis=-1, keepdims=True), 1e-5)
            hf_xz = hf_xz / hf_norm
            med_proj = float(np.median(np.einsum("ij,ij->i", hf_xz, cam_right)))
            lead_sign = (1.0 if med_proj >= 0.0 else -1.0) if abs(med_proj) >= 0.08 else mirror
        else:
            lead_sign = mirror

        env = _cosine_taper_envelope(length, ramp_max=15)
        offset_frac = 0.16 if (aspect >= 1.2 and target_mode != "ai_ref") else 0.05
        tgt_smooth = tgt_center + (lead_sign * offset_frac * span_w * env)[:, None] * cam_right

        dist_base = _toric_dist(span_h, span_w, fov_arr, float(spec.fill_ratio), aspect, target_mode)
        dist_arr = dist_base * (1.02 - 0.04 * u_smooth)
        roll_arr = np.zeros(length, dtype=np.float64)
        cam_pos = _spherical_cam_pos(tgt_smooth, dist_arr, pitch_arr, yaw_arr)
        return three_pose_to_vmd_cam(cam_pos, tgt_smooth, fov_deg=fov_arr, roll_rad=roll_arr)

    if move == "sleeve_follow":
        # 6. 兰花指追袖特写（平滑锁定高活跃度主表现手，余弦包络牵引注视点并温和微推防穿胸）
        fov_base = 28.0 if target_mode == "ai_ref" else float(spec.fov_deg)
        fov_arr = np.full(length, fov_base, dtype=np.float64)
        top_y = np.maximum(head_top[:, 1] + 0.8 * sc, np.maximum(l_hand[:, 1], r_hand[:, 1]) + 0.5 * sc)
        bot_y = hip[:, 1] - 0.5 * sc
        span_h = np.maximum(top_y - bot_y, 7.0 * sc)
        span_w = np.maximum(6.8 * sc, np.abs(l_hand[:, 0] - r_hand[:, 0]) + 2.2 * sc)

        lv = np.linalg.norm(np.diff(l_hand, axis=0, prepend=l_hand[:1]), axis=-1)
        rv = np.linalg.norm(np.diff(r_hand, axis=0, prepend=r_hand[:1]), axis=-1)
        l_score = lv * 3.0 + np.maximum(0.0, l_hand[:, 1] - hip[:, 1]) * 0.25
        r_score = rv * 3.0 + np.maximum(0.0, r_hand[:, 1] - hip[:, 1]) * 0.25
        w_raw = 1.0 / (1.0 + np.exp(-np.clip(2.5 * (r_score - l_score), -12.0, 12.0)))
        w_right = w_raw.copy()
        for i in range(1, length):
            w_right[i] = w_right[i - 1] + 0.10 * (w_raw[i] - w_right[i - 1])
        active_hand = (1.0 - w_right[:, None]) * l_hand + w_right[:, None] * r_hand

        env = _cosine_taper_envelope(length, ramp_max=15)
        base_tgt = 0.55 * chest + 0.45 * face
        follow_tgt = 0.58 * face + 0.42 * active_hand
        tgt_raw = base_tgt * (1.0 - env[:, None]) + follow_tgt * env[:, None]
        if aspect >= 1.2:
            tgt_raw[:, 1] -= 0.05 * span_h
        tgt_smooth = _smooth_target_deadzone(tgt_raw, sc, tight=True)

        dist_base = _toric_dist(span_h, span_w, fov_arr, float(spec.fill_ratio), aspect, target_mode)
        dist_arr = np.maximum(dist_base * (1.05 - 0.10 * u_smooth), 12.0 * sc)
        pitch_val = float(spec.pitch_deg if pitch_override_deg is None else pitch_override_deg)
        pitch_arr = np.full(length, math.radians(pitch_val), dtype=np.float64)
        strength = float(spec.move_strength) * (0.65 if target_mode == "ai_ref" else 1.0)
        yaw_deg = float(spec.yaw_deg) * mirror + float(yaw_offset_deg)
        yaw_arr = char_yaw_mean + np.radians(yaw_deg) + np.radians(12.0 * strength * mirror) * (u_smooth - 0.5)
        roll_arr = np.zeros(length, dtype=np.float64)
        cam_pos = _spherical_cam_pos(tgt_smooth, dist_arr, pitch_arr, yaw_arr)
        return three_pose_to_vmd_cam(cam_pos, tgt_smooth, fov_deg=fov_arr, roll_rad=roll_arr)

    # 4. extreme_wide_hold (`Contrast_Extreme_Wide_Outro` · 尾拍极远景孤影留白)
    from cadence_cam.bricks import _solve_unoccluded_face_yaw_deg

    fov_base = 28.0 if target_mode == "ai_ref" else float(spec.fov_deg)
    fov_arr = np.full(length, fov_base, dtype=np.float64)
    top_y = head_top[:, 1] + 1.2 * sc
    bot_y = np.minimum(np.minimum(l_foot[:, 1], r_foot[:, 1]), feet_mid[:, 1]) - 0.5 * sc
    span_h = np.maximum(top_y - bot_y, 14.5 * sc)
    pts_x = np.stack([l_hand[:, 0], r_hand[:, 0], l_foot[:, 0], r_foot[:, 0]], axis=-1)
    span_w = np.maximum(np.max(pts_x, axis=-1) - np.min(pts_x, axis=-1) + 2.5 * sc, 7.0 * sc)

    tgt_raw = 0.5 * (hip + chest)
    # 人物置于中下部黄金分割位，头顶与两侧留出约 64% 画幅环境留白
    tgt_raw[:, 1] = 0.50 * (top_y + bot_y) + 0.16 * span_h
    tgt_smooth = _smooth_target_deadzone(tgt_raw, sc, tight=False)

    dist_base = _toric_dist(span_h, span_w, fov_arr, float(spec.fill_ratio), aspect, target_mode)
    dist_arr = dist_base * (1.00 + 0.05 * u_smooth)
    pitch_val = float(spec.pitch_deg if pitch_override_deg is None else pitch_override_deg)
    pitch_arr = np.full(length, math.radians(pitch_val), dtype=np.float64)
    yaw_deg = _solve_unoccluded_face_yaw_deg(skel, s0, s1, float(spec.yaw_deg) * mirror + float(yaw_offset_deg))
    yaw_arr = np.full(length, math.radians(yaw_deg), dtype=np.float64)
    roll_arr = np.zeros(length, dtype=np.float64)
    cam_pos = _spherical_cam_pos(tgt_smooth, dist_arr, pitch_arr, yaw_arr)
    return three_pose_to_vmd_cam(cam_pos, tgt_smooth, fov_deg=fov_arr, roll_rad=roll_arr)
