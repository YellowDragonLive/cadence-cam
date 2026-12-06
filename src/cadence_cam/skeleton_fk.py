"""30fps 四元数骨骼前向运动学（FK）与 4 条逐拍身体动力学特征提取器。

严格支持：
  1. 全局闭区间 `[start_frame, end_frame]` 采样（`frames = np.arange(start_frame, end_frame + 1)`），绝不归零；
  2. 自动合成 `全ての親` + `センター` + `グルーブ` + `足IK親` 位移；
  3. 结合 `--pmx` 真实 `RigMetrics` 骨骼高度，精准定位千夏/耀嘉音等不同身高的头/眼/胸/腰/腿/手/脚；
  4. 输出 4 条归一化 `[0, 1]` 动力学曲线：`leg_power`、`hand_detail`、`spin_air`、`approach_vel`。
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d

from cadence_cam.pmx_rig import STANDARD_TDA_RIG, RigMetrics
from cadence_cam.vmd_io import VmdBoneFrame

FK_REQUIRED_BONES: set[str] = {
    "全ての親", "センター", "グルーブ", "腰", "下半身",
    "上半身", "上半身2", "首", "頭",
    "左肩P", "右肩P", "左肩", "右肩",
    "左腕", "右腕", "左腕捩", "右腕捩",
    "左ひじ", "右ひじ", "左手捩", "右手捩",
    "左足", "右足", "左ひざ", "右ひざ", "左足首", "右足首",
    "左足ＩＫ", "右足ＩＫ", "左足IK親", "右足IK親", "左足ＩＫ親", "右足ＩＫ親",
}


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """向量化四元数乘法，格式 `(..., 4)` 为 `(x, y, z, w)`。"""
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        axis=-1,
    )


def quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """用单位四元数 `q (..., 4)` 旋转 3D 向量 `v (..., 3)`。"""
    qv = q[..., :3]
    qw = q[..., 3:4]
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def _sample_bone_window(
    kfs: Sequence[VmdBoneFrame],
    start_frame: int,
    end_frame: int,
) -> np.ndarray:
    """将单根骨骼关键帧插值采样到闭区间 `[start_frame, end_frame]`，返回 `(N, 7)` [px,py,pz,qx,qy,qz,qw]。"""
    n = max(1, int(end_frame) - int(start_frame) + 1)
    out = np.zeros((n, 7), dtype=np.float64)
    out[:, 6] = 1.0
    if not kfs:
        return out

    kf_f = np.array([k.frame for k in kfs], dtype=np.float64)
    kf_pos = np.array([k.pos for k in kfs], dtype=np.float64)
    kf_rot = np.array([k.rot for k in kfs], dtype=np.float64)
    # 保证相邻四元数同半球防 slerp/nlerp 翻转
    for i in range(1, len(kf_rot)):
        if float(np.dot(kf_rot[i - 1], kf_rot[i])) < 0.0:
            kf_rot[i] = -kf_rot[i]
    norms = np.linalg.norm(kf_rot, axis=-1, keepdims=True)
    kf_rot = np.where(norms > 1e-8, kf_rot / np.maximum(norms, 1e-8), np.array([0.0, 0.0, 0.0, 1.0]))

    grid = np.arange(int(start_frame), int(end_frame) + 1, dtype=np.float64)
    for c in range(3):
        out[:, c] = np.interp(grid, kf_f, kf_pos[:, c])
    for c in range(4):
        out[:, 3 + c] = np.interp(grid, kf_f, kf_rot[:, c])
    rn = np.linalg.norm(out[:, 3:7], axis=-1, keepdims=True)
    out[:, 3:7] = np.where(rn > 1e-8, out[:, 3:7] / np.maximum(rn, 1e-8), np.array([0.0, 0.0, 0.0, 1.0]))
    return out


def _norm_curve(arr: np.ndarray, sigma: float = 4.0) -> np.ndarray:
    """将非负能量曲线平滑并稳健归一化到 `[0, 1]`。"""
    sm = gaussian_filter1d(np.maximum(0.0, arr.astype(np.float64)), sigma=sigma) if len(arr) > 5 else arr.copy()
    p95 = float(np.percentile(sm, 95)) if len(sm) else 0.0
    if p95 < 1e-6:
        return np.zeros_like(sm)
    return np.clip(sm / p95, 0.0, 1.0)


def infer_motion_frame_range(bones: dict[str, list[VmdBoneFrame]]) -> tuple[int, int]:
    """推断动作 VMD 的有效全局帧范围 `[0, max_frame]`。"""
    max_f = 0
    for kfs in bones.values():
        if kfs:
            max_f = max(max_f, int(kfs[-1].frame))
    return 0, max(30, max_f)


def reconstruct_skeleton_trajectory(
    bones: dict[str, list[VmdBoneFrame]],
    rig: RigMetrics = STANDARD_TDA_RIG,
    *,
    start_frame: int | None = None,
    end_frame: int | None = None,
) -> dict[str, Any]:
    """重建闭区间 `[start_frame, end_frame]` 的逐帧 3D 骨架与 4 条动力学焦点曲线。"""
    auto_sf, auto_ef = infer_motion_frame_range(bones)
    sf = max(0, int(auto_sf if start_frame is None else start_frame))
    ef = max(sf + 1, int(auto_ef if end_frame is None else end_frame))
    n = ef - sf + 1

    def _s(name: str, alt: str | None = None) -> np.ndarray:
        kfs = bones.get(name) or (bones.get(alt) if alt else None) or []
        raw = _sample_bone_window(kfs, sf, ef)
        # VMD 左手系 -> Three.js 右手系精确 X 轴反射：pos=(-x,y,z), quat=(qx,-qy,-qz,qw)
        raw[:, 0] *= -1.0
        raw[:, 4] *= -1.0
        raw[:, 5] *= -1.0
        return raw

    root = _s("全ての親")
    center = _s("センター")
    groove = _s("グルーブ")
    waist = _s("腰")
    upper = _s("上半身")
    upper2 = _s("上半身2")
    neck = _s("首")
    head = _s("頭")

    l_shp, r_shp = _s("左肩P"), _s("右肩P")
    l_shb, r_shb = _s("左肩"), _s("右肩")
    l_arm, r_arm = _s("左腕"), _s("右腕")
    l_atw, r_atw = _s("左腕捩"), _s("右腕捩")
    l_elb, r_elb = _s("左ひじ"), _s("右ひじ")
    l_wtw, r_wtw = _s("左手捩"), _s("右手捩")

    lfoot_ik = _s("左足ＩＫ")
    rfoot_ik = _s("右足ＩＫ")
    lfoot_ikp = _s("左足IK親", "左足ＩＫ親")
    rfoot_ikp = _s("右足IK親", "右足ＩＫ親")
    lfoot_ik[:, :3] += lfoot_ikp[:, :3]
    rfoot_ik[:, :3] += rfoot_ikp[:, :3]

    groove_y_med = float(np.median(groove[:, 1]))
    groove_dyn_y = (
        groove[:, 1] - groove_y_med
        if abs(groove_y_med) > 1.5 and float(np.std(groove[:, 1])) < 0.8
        else groove[:, 1]
    )

    hip = root[:, :3] + center[:, :3] + groove[:, :3]
    hip[:, 1] = root[:, 1] + center[:, 1] + groove_dyn_y + rig.hip_y

    q_pelvis = quat_mul(root[:, 3:7], quat_mul(center[:, 3:7], quat_mul(groove[:, 3:7], waist[:, 3:7])))
    q_upper = quat_mul(q_pelvis, upper[:, 3:7])
    q_upper2 = quat_mul(q_upper, upper2[:, 3:7])
    q_head = quat_mul(q_upper2, quat_mul(neck[:, 3:7], head[:, 3:7]))

    up = np.zeros((n, 3), dtype=np.float64)
    up[:, 1] = 1.0
    fwd_local = np.zeros((n, 3), dtype=np.float64)
    fwd_local[:, 2] = -1.0  # MMD 中角色默认面向 -Z（即面向相机）

    dy_chest = max(1.0, rig.chest_y - rig.hip_y)
    dy_neck = max(0.8, rig.neck_y - rig.chest_y)
    dy_eye = max(0.6, rig.eye_y - rig.neck_y)
    dy_top = max(1.4, rig.head_top_y - rig.neck_y)

    chest = hip + quat_rotate_vec(q_upper, up * dy_chest)
    neck_p = chest + quat_rotate_vec(q_upper2, up * dy_neck)
    face = neck_p + quat_rotate_vec(q_head, up * dy_eye)
    head_top = neck_p + quat_rotate_vec(q_head, up * dy_top)
    body_forward = quat_rotate_vec(q_upper2, fwd_local)
    head_forward = quat_rotate_vec(q_head, fwd_local)

    sh_w = rig.shoulder_half_w
    l_sh = neck_p + quat_rotate_vec(q_upper2, np.tile([-sh_w, -0.35 * rig.height_scale, 0.0], (n, 1)))
    r_sh = neck_p + quat_rotate_vec(q_upper2, np.tile([+sh_w, -0.35 * rig.height_scale, 0.0], (n, 1)))

    q_la = quat_mul(q_upper2, quat_mul(l_shp[:, 3:7], quat_mul(l_shb[:, 3:7], quat_mul(l_arm[:, 3:7], l_atw[:, 3:7]))))
    q_ra = quat_mul(q_upper2, quat_mul(r_shp[:, 3:7], quat_mul(r_shb[:, 3:7], quat_mul(r_arm[:, 3:7], r_atw[:, 3:7]))))
    q_le = quat_mul(q_la, quat_mul(l_elb[:, 3:7], l_wtw[:, 3:7]))
    q_re = quat_mul(q_ra, quat_mul(r_elb[:, 3:7], r_wtw[:, 3:7]))

    au = rig.arm_upper_len
    al = rig.arm_lower_len
    l_elbow = l_sh + quat_rotate_vec(q_la, np.tile([-au * 0.78, -au * 0.62, 0.0], (n, 1)))
    r_elbow = r_sh + quat_rotate_vec(q_ra, np.tile([+au * 0.78, -au * 0.62, 0.0], (n, 1)))
    l_hand = l_elbow + quat_rotate_vec(q_le, np.tile([-al * 0.78, -al * 0.62, 0.0], (n, 1)))
    r_hand = r_elbow + quat_rotate_vec(q_re, np.tile([+al * 0.78, -al * 0.62, 0.0], (n, 1)))

    has_foot_ik = (
        len(bones.get("左足ＩＫ", [])) > 1
        or len(bones.get("右足ＩＫ", [])) > 1
        or len(bones.get("左足IK親", [])) > 1
        or len(bones.get("右足IK親", [])) > 1
        or len(bones.get("左足ＩＫ親", [])) > 1
        or len(bones.get("右足ＩＫ親", [])) > 1
    )
    has_fk_legs = len(bones.get("左足", [])) > 1 or len(bones.get("右足", [])) > 1

    if (not has_foot_ik) and has_fk_legs:
        lower = _s("下半身")
        l_thigh, r_thigh = _s("左足"), _s("右足")
        l_knee_b, r_knee_b = _s("左ひざ"), _s("右ひざ")
        q_lower = quat_mul(q_pelvis, lower[:, 3:7])
        q_lt = quat_mul(q_lower, l_thigh[:, 3:7])
        q_rt = quat_mul(q_lower, r_thigh[:, 3:7])
        q_lk = quat_mul(q_lt, l_knee_b[:, 3:7])
        q_rk = quat_mul(q_rt, r_knee_b[:, 3:7])

        hip_half = 0.95 * rig.height_scale
        l_hip_p = hip + quat_rotate_vec(q_lower, np.tile([-hip_half, 0.0, 0.0], (n, 1)))
        r_hip_p = hip + quat_rotate_vec(q_lower, np.tile([+hip_half, 0.0, 0.0], (n, 1)))
        thigh_vec = np.tile([0.0, -max(1.0, rig.hip_y - rig.knee_y), 0.0], (n, 1))
        shin_vec = np.tile([0.0, -max(1.0, rig.knee_y), 0.0], (n, 1))

        l_knee = l_hip_p + quat_rotate_vec(q_lt, thigh_vec)
        r_knee = r_hip_p + quat_rotate_vec(q_rt, thigh_vec)
        l_foot = l_knee + quat_rotate_vec(q_lk, shin_vec)
        r_foot = r_knee + quat_rotate_vec(q_rk, shin_vec)
        feet_mid = 0.5 * (l_foot + r_foot)
        knee_mid = 0.5 * (l_knee + r_knee)
        thigh_mid = 0.5 * (hip + knee_mid)
    else:
        foot_half = 0.9 * rig.height_scale
        l_foot = root[:, :3] + lfoot_ik[:, :3] + np.array([-foot_half, 0.0, 0.0])
        r_foot = root[:, :3] + rfoot_ik[:, :3] + np.array([+foot_half, 0.0, 0.0])
        feet_mid = 0.5 * (l_foot + r_foot)

        # 膝盖与大腿中段几何近似（锚定真实 PMX 膝高比例）
        knee_ratio = float(np.clip(rig.knee_y / max(rig.hip_y, 1.0), 0.35, 0.65))
        l_knee = l_foot + (hip + np.array([-foot_half, 0.0, 0.0]) - l_foot) * knee_ratio
        r_knee = r_foot + (hip + np.array([+foot_half, 0.0, 0.0]) - r_foot) * knee_ratio
        knee_mid = 0.5 * (l_knee + r_knee)
        thigh_mid = 0.5 * (hip + knee_mid)

    # ---- 计算 4 条逐拍身体动力学曲线（归一化 [0, 1]）----
    def _speed(pts: np.ndarray) -> np.ndarray:
        if len(pts) < 2:
            return np.zeros(len(pts), dtype=np.float64)
        dv = np.diff(pts, axis=0, prepend=pts[:1])
        return np.linalg.norm(dv, axis=-1)

    ground_y = (
        min(0.0, float(np.percentile(np.minimum(l_foot[:, 1], r_foot[:, 1]), 10)))
        if n > 0
        else 0.0
    )
    foot_lift_max = np.maximum(0.0, np.maximum(l_foot[:, 1], r_foot[:, 1]) - ground_y)
    both_feet_air = np.maximum(0.0, np.minimum(l_foot[:, 1], r_foot[:, 1]) - ground_y)
    hip_drop_ratio = hip[:, 1] / max(float(rig.hip_y), 1.0)

    hip_dy = np.abs(np.diff(hip[:, 1], prepend=hip[0, 1]))
    foot_spd = _speed(l_foot) + _speed(r_foot)
    stance_w = np.linalg.norm(l_foot - r_foot, axis=-1)
    stance_dw = np.abs(np.diff(stance_w, prepend=stance_w[0]))
    leg_power_raw = (
        1.6 * hip_dy
        + 1.0 * foot_spd
        + 1.2 * stance_dw
        + 2.2 * np.maximum(0.0, foot_lift_max - 0.18 * float(rig.hip_y))
    )

    # 手部靠近头胸的精细表达：纯静止无动作时为 0，仅在手靠近脸/胸且实际运动时计分
    d_lh_face = np.linalg.norm(l_hand - face, axis=-1)
    d_rh_face = np.linalg.norm(r_hand - face, axis=-1)
    near_face = np.exp(-np.minimum(d_lh_face, d_rh_face) / (4.5 * rig.height_scale))
    hand_spd = _speed(l_hand) + _speed(r_hand)
    hand_detail_raw = near_face * np.minimum(hand_spd / 0.8, 1.5)

    # 转身角速度（有符号 + 绝对值）+ 双脚腾空高度（触发子弹时间 / 甩镜冲脸 / 背影回眸）
    yaw_series = np.arctan2(body_forward[:, 0], -body_forward[:, 2])
    yaw_unwrapped = np.unwrap(yaw_series)
    yaw_vel_raw = np.diff(yaw_unwrapped, prepend=yaw_unwrapped[0])
    yaw_vel = np.abs(yaw_vel_raw)
    yaw_vel_signed = gaussian_filter1d(yaw_vel_raw, sigma=1.5) if n >= 3 else yaw_vel_raw.copy()
    air_h = np.maximum(0.0, np.minimum(l_foot[:, 1], r_foot[:, 1]) - 0.8)
    spin_air_raw = 2.0 * yaw_vel + 0.8 * air_h

    # 脊柱横向侧倾角（相对角色身体侧向轴投影，对转身 90°/180° 完全旋转不变）
    spine_up = quat_rotate_vec(q_upper2, up)
    body_right = np.cross(body_forward, up)
    br_norm = np.linalg.norm(body_right, axis=-1, keepdims=True)
    body_right = np.where(br_norm > 1e-5, body_right / np.maximum(br_norm, 1e-5), np.array([1.0, 0.0, 0.0]))
    lateral_proj = np.einsum("nj,nj->n", spine_up, body_right)
    torso_tilt_raw = np.arctan2(lateral_proj, np.maximum(spine_up[:, 1], 0.15))
    torso_tilt_rad = gaussian_filter1d(torso_tilt_raw, sigma=3.0) if n >= 5 else torso_tilt_raw.copy()
    spine_tilt_abs = np.abs(torso_tilt_rad)
    spine_tilt_curve = _norm_curve(spine_tilt_abs, sigma=3.0) if float(np.max(spine_tilt_abs)) >= 0.05 else np.zeros(n, dtype=np.float64)

    # 前伸手势破焦曲线：检测左右手伸向脸前眼线区（驱动 Hand_Frame_Intro 前景手势破焦开场）
    sc = rig.height_scale
    l_proj = np.einsum("nj,nj->n", l_hand - face, head_forward)
    r_proj = np.einsum("nj,nj->n", r_hand - face, head_forward)
    y_lo_hand = chest[:, 1] - 2.5 * sc
    y_hi_hand = head_top[:, 1] + 2.5 * sc
    l_in_band = np.exp(-np.maximum(0.0, np.maximum(y_lo_hand - l_hand[:, 1], l_hand[:, 1] - y_hi_hand)) / max(1.5 * sc, 1e-4))
    r_in_band = np.exp(-np.maximum(0.0, np.maximum(y_lo_hand - r_hand[:, 1], r_hand[:, 1] - y_hi_hand)) / max(1.5 * sc, 1e-4))
    l_reach = np.maximum(0.0, l_proj - 1.2 * sc) * l_in_band
    r_reach = np.maximum(0.0, r_proj - 1.2 * sc) * r_in_band
    raw_reach = np.maximum(l_reach, r_reach)
    hand_front_reach = _norm_curve(raw_reach, sigma=2.0) if float(np.max(raw_reach)) >= 0.8 * sc else np.zeros(n, dtype=np.float64)
    lead_hand_is_right = (r_reach >= l_reach)

    # 朝向相机前冲速度（-Z 方向加速靠近镜头）
    approach_raw = np.maximum(0.0, -np.diff(hip[:, 2], prepend=hip[0, 2]))

    def _mmd(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        out[:, 0] *= -1.0
        return out

    return {
        "start_frame": sf,
        "end_frame": ef,
        "total_frames": n,
        "frames": np.arange(sf, ef + 1, dtype=np.int64),
        "rig": rig,
        "hip": _mmd(hip),
        "chest": _mmd(chest),
        "neck": _mmd(neck_p),
        "face": _mmd(face),
        "head_top": _mmd(head_top),
        "l_sh": _mmd(l_sh),
        "r_sh": _mmd(r_sh),
        "l_elbow": _mmd(l_elbow),
        "r_elbow": _mmd(r_elbow),
        "l_hand": _mmd(l_hand),
        "r_hand": _mmd(r_hand),
        "l_knee": _mmd(l_knee),
        "r_knee": _mmd(r_knee),
        "knee_mid": _mmd(knee_mid),
        "thigh_mid": _mmd(thigh_mid),
        "l_foot": _mmd(l_foot),
        "r_foot": _mmd(r_foot),
        "feet_mid": _mmd(feet_mid),
        "body_forward": _mmd(body_forward),
        "head_forward": _mmd(head_forward),
        "kinetics": {
            "leg_power": _norm_curve(leg_power_raw, sigma=4.5),
            "hand_detail": _norm_curve(hand_detail_raw, sigma=4.5),
            "spin_air": _norm_curve(spin_air_raw, sigma=3.5),
            "approach_vel": _norm_curve(approach_raw, sigma=3.0),
            "yaw_unwrapped": yaw_unwrapped,
            "yaw_vel_signed": yaw_vel_signed,
            "torso_tilt_rad": torso_tilt_rad,
            "spine_tilt": spine_tilt_curve,
            "hand_front_reach": hand_front_reach,
            "lead_hand_is_right": lead_hand_is_right,
            "foot_lift_max": foot_lift_max,
            "both_feet_air": both_feet_air,
            "hip_drop_ratio": hip_drop_ratio,
            "raw_leg_mean": round(float(np.mean(leg_power_raw)), 4),
            "raw_hand_mean": round(float(np.mean(hand_detail_raw)), 4),
            "raw_spin_mean": round(float(np.mean(spin_air_raw)), 4),
            "raw_air_max": round(float(np.max(air_h)) if len(air_h) else 0.0, 3),
            "raw_tilt_max_deg": round(float(np.degrees(np.max(spine_tilt_abs))) if n else 0.0, 2),
        },
    }
