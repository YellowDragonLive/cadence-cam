"""老镜头体检 (`diagnose_camera`)、Smart Reframe v3.2 竖屏重构 (`retarget_camera`) 与批量批处理 (`batch_retarget_corpus`)。"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from cadence_cam.batch_retarget import batch_retarget_corpus
from cadence_cam.pmx_rig import read_pmx_rig_metrics
from cadence_cam.projection_and_shield import (
    _bidirectional_exp_smooth,
    compute_true_screen_roll_rad,
    project_skeleton_ndc,
    three_pose_to_vmd_cam,
    vmd_cam_to_three_basis,
)
from cadence_cam.skeleton_fk import FK_REQUIRED_BONES, reconstruct_skeleton_trajectory
from cadence_cam.vmd_io import (
    CAM_INTERP_EASE,
    CAM_INTERP_LINEAR,
    VmdCameraFrame,
    read_vmd_bones,
    read_vmd_cameras,
    sample_camera_30fps,
    write_camera_vmd,
)

_REFRAME_KEYS: tuple[str, ...] = (
    "head_top", "face", "neck", "chest", "hip",
    "l_sh", "r_sh", "l_elbow", "r_elbow",
    "l_hand", "r_hand", "knee_mid", "l_foot", "r_foot",
)
_PAD_WORLD = np.array(
    [1.0, 1.2, 1.0, 1.3, 1.3, 1.0, 1.0, 0.85, 0.85, 0.75, 0.75, 0.95, 0.85, 0.85],
    dtype=np.float64,
)
_CU_KEEP = np.array(
    [True, True, True, True, False, True, True, False, False, False, False, False, False, False],
    dtype=bool,
)
_MS_KEEP = np.array(
    [True, True, True, True, True, True, True, True, True, False, False, False, False, False],
    dtype=bool,
)


def parse_aspect_ratio(aspect: str | float = "9:16") -> float:
    if isinstance(aspect, (int, float)):
        val = float(aspect)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"非法画幅比例: {aspect!r}")
        return max(0.3, min(3.0, val))
    s = str(aspect or "9:16").strip().lower()
    if s in ("9:16", "portrait", "vertical"):
        return 720.0 / 1280.0
    if s in ("16:9", "landscape", "horizontal"):
        return 1280.0 / 720.0
    if s in ("1:1", "square"):
        return 1.0
    if ":" in s:
        a, b = s.split(":", 1)
        fa, fb = float(a), float(b)
        if fa <= 0.0 or fb <= 0.0:
            raise ValueError(f"非法画幅比例: {aspect!r}")
        return max(0.3, min(3.0, fa / fb))
    val = float(s)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"非法画幅比例: {aspect!r}")
    return max(0.3, min(3.0, val))


def cam_array_to_keyframes(
    cam_s30: np.ndarray,
    start_frame: int,
    *,
    hard_cuts: list[int],
    sample_step: int = 3,
    interp_by_frame: dict[int, bytes] | None = None,
) -> list[VmdCameraFrame]:
    """将逐帧 `Nx8` 相机轨抽稀为关键帧并严格保留硬切双帧（`cut-1` 与 `cut`），杜绝尾帧/非硬切 Δ1f 伪硬切。"""
    n = len(cam_s30)
    hard_set = {int(c) for c in hard_cuts if 0 < int(c) < n}
    step = max(2, int(sample_step))
    keep: set[int] = {0, n - 1}
    for i in range(0, n, step):
        keep.add(i)
    if n >= 4 and step > 2:
        drot = np.linalg.norm(np.diff(cam_s30[:, 4:7], axis=0), axis=-1)
        for i in range(2, n - 2, 2):
            if float(np.max(drot[max(0, i - 2) : min(n - 1, i + 2)])) > 0.14:
                keep.add(i)
    for c in hard_set:
        keep.add(c - 1)
        keep.add(c)
    cut_prev_set = {c - 1 for c in hard_set if c - 1 >= 0}
    protected = hard_set | cut_prev_set
    for c in sorted(hard_set):
        if (c - 2) >= 0 and (c - 2) not in protected:
            keep.discard(c - 2)
    if n >= 3 and (n - 1) not in protected and (n - 2) in keep and (n - 2) not in protected:
        keep.discard(n - 2)
    sorted_keep = sorted(keep)
    clean_keep: list[int] = []
    for idx in sorted_keep:
        if clean_keep and (idx - clean_keep[-1] <= 1) and (idx not in protected):
            if idx == n - 1 and clean_keep[-1] not in protected and len(clean_keep) > 1:
                clean_keep[-1] = idx
            continue
        clean_keep.append(idx)
    out: list[VmdCameraFrame] = []
    for idx in clean_keep:
        row = cam_s30[idx]
        ip = (interp_by_frame or {}).get(idx, CAM_INTERP_EASE)
        if idx in hard_set:
            ip = CAM_INTERP_LINEAR
        out.append(
            VmdCameraFrame(
                frame=int(start_frame) + idx,
                dist=float(row[0]),
                pos=(float(row[1]), float(row[2]), float(row[3])),
                rot=(float(row[4]), float(row[5]), float(row[6])),
                fov=int(round(np.clip(row[7], 12.0, 90.0))),
                perspective=0,
                interp24=ip,
            )
        )
    return out


def _detect_enhanced_hard_cuts(cam_s30: np.ndarray, base_cuts: list[int]) -> list[int]:
    """增强硬切点检测：合并 Δf=1 硬切 + 相邻帧位姿跳变（||Δpos||>4.0 或视线>10° 或 |Δfov|>6°）。"""
    n = len(cam_s30)
    cut_set = {int(c) for c in base_cuts if 0 < int(c) < n}
    if n >= 2:
        cam_pos, _, fwd, _, _, fov = vmd_cam_to_three_basis(cam_s30)
        dpos = np.linalg.norm(np.diff(cam_pos, axis=0), axis=-1)
        cos_ang = np.clip(np.einsum("nj,nj->n", fwd[1:], fwd[:-1]), -1.0, 1.0)
        ang_deg = np.degrees(np.arccos(cos_ang))
        dfov = np.abs(np.diff(fov))
        jumps = np.where((dpos > 4.0) | (ang_deg > 10.0) | (dfov > 6.0))[0] + 1
        for c in jumps:
            cut_set.add(int(c))
    return sorted(cut_set)


def _pack_14_points_three(skel: dict[str, Any]) -> np.ndarray:
    """将 14 个核心骨架关键点打包为 Three.js 右手系 `(N, 14, 3)`。"""
    pts = np.stack([skel[k] for k in _REFRAME_KEYS], axis=1).astype(np.float64)
    pts[:, :, 0] *= -1.0
    return pts


def _compute_16x9_intent(
    pts_three: np.ndarray,
    cam_pos: np.ndarray,
    fwd: np.ndarray,
    cam_x: np.ndarray,
    cam_y: np.ndarray,
    fov: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """计算原 16:9 画幅下的 14 点相机坐标与入框意图集 `in16`。"""
    rel = pts_three - cam_pos[:, None, :]
    zc = np.einsum("nkj,nj->nk", rel, fwd)
    xc = np.einsum("nkj,nj->nk", rel, cam_x)
    yc = np.einsum("nkj,nj->nk", rel, cam_y)
    tan_v = np.tan(np.radians(fov * 0.5))
    tan_h16 = tan_v * (16.0 / 9.0)
    safe_z = np.maximum(zc, 0.1)
    nx16 = np.where(zc > 0.1, xc / (safe_z * tan_h16[:, None]), 999.0)
    ny16 = np.where(zc > 0.1, yc / (safe_z * tan_v[:, None]), 999.0)
    in16 = (zc > 0.8) & (np.abs(nx16) <= 0.92) & (np.abs(ny16) <= 0.95)
    return in16, zc, nx16, ny16, tan_v


def _evaluate_camera_metrics(
    skel: dict[str, Any],
    cam_s30: np.ndarray,
    cuts: list[int],
    asp: float,
    *,
    orig_cam_s30: np.ndarray | None = None,
) -> tuple[dict[str, Any], str]:
    n = skel["total_frames"]
    cam_pos, _, fwd, cam_x, cam_y, fov = vmd_cam_to_three_basis(cam_s30)
    ndc = project_skeleton_ndc(skel, cam_s30, aspect=asp)

    torso_oob = (
        (np.abs(ndc["chest"][:, 0]) > 0.92)
        | (np.abs(ndc["face"][:, 0]) > 0.92)
        | (np.abs(ndc["face"][:, 1]) > 0.95)
        | (ndc["chest"][:, 2] < 1.0)
    )
    limb_cut = (
        (np.abs(ndc["l_hand"][:, 0]) > 0.96)
        | (np.abs(ndc["r_hand"][:, 0]) > 0.96)
        | (np.abs(ndc["l_foot"][:, 0]) > 0.96)
        | (np.abs(ndc["r_foot"][:, 0]) > 0.96)
    )
    roll_deg = np.abs(np.degrees(compute_true_screen_roll_rad(cam_s30)))
    roll_bad = roll_deg > 12.0
    floor_bad = cam_pos[:, 1] < 0.6

    # Smart Reframe v3.2 扩展诊断指标（相对原 16:9 意图）
    pts_three = _pack_14_points_three(skel)
    ref_cam = cam_s30 if orig_cam_s30 is None else orig_cam_s30
    r_pos, _, r_fwd, r_cx, r_cy, r_fov = vmd_cam_to_three_basis(ref_cam)
    in16, r_zc, _, _, r_tan_v = _compute_16x9_intent(pts_three, r_pos, r_fwd, r_cx, r_cy, r_fov)

    face_in16 = in16[:, 1]
    chest_in16 = in16[:, 3]
    hip_in16 = in16[:, 4]
    feet_in16 = in16[:, 12] | in16[:, 13]
    core_in16 = face_in16 | chest_in16

    face_lost = face_in16 & (
        (np.abs(ndc["face"][:, 0]) > 0.95) | (np.abs(ndc["face"][:, 1]) > 0.96) | (ndc["face"][:, 2] <= 0.8)
    )
    chest_lost = chest_in16 & (
        (np.abs(ndc["chest"][:, 0]) > 0.95) | (np.abs(ndc["chest"][:, 1]) > 0.96) | (ndc["chest"][:, 2] <= 0.8)
    )
    core_denom = int(np.sum(core_in16))
    core_lost_pct = (100.0 * float(np.sum(face_lost | chest_lost)) / core_denom) if core_denom > 0 else 0.0

    is_full = face_in16 & hip_in16 & feet_in16
    full_denom = int(np.sum(is_full))
    if full_denom > 0:
        limb_keys = (("l_hand", 9), ("r_hand", 10), ("l_foot", 12), ("r_foot", 13))
        full_limb_cut_mask = np.zeros(n, dtype=bool)
        for lk, idx in limb_keys:
            cut_k = in16[:, idx] & (
                (np.abs(ndc[lk][:, 0]) > 0.96) | (np.abs(ndc[lk][:, 1]) > 0.98) | (ndc[lk][:, 2] <= 0.8)
            )
            full_limb_cut_mask |= cut_k
        full_limb_cut_pct = 100.0 * float(np.sum(is_full & full_limb_cut_mask)) / full_denom
    else:
        full_limb_cut_pct = 0.0

    cur_tan_v = np.tan(np.radians(fov * 0.5))
    cur_z_core = np.where(face_in16, np.maximum(ndc["face"][:, 2], 0.5), np.maximum(ndc["chest"][:, 2], 0.5))
    ref_z_core = np.where(face_in16, np.maximum(r_zc[:, 1], 0.5), np.maximum(r_zc[:, 3], 0.5))
    vscale_ratio = (ref_z_core * r_tan_v) / np.maximum(cur_z_core * cur_tan_v, 1e-6)
    any_in16 = np.any(in16, axis=1)
    vscale_retention_median = float(np.median(vscale_ratio[any_in16])) if np.any(any_in16) else 1.0

    is_cu = face_in16 & (~hip_in16)
    cu_denom = int(np.sum(is_cu))
    if cu_denom > 0:
        cu_ok = is_cu & (vscale_ratio >= 0.72) & (~face_lost)
        cu_preserved_pct = 100.0 * float(np.sum(cu_ok)) / cu_denom
    else:
        cu_preserved_pct = 100.0

    oob_rate = float(np.mean(torso_oob))
    limb_rate = float(np.mean(limb_cut))
    roll_bad_rate = float(np.mean(roll_bad))
    max_roll = float(np.max(roll_deg)) if n else 0.0
    floor_cnt = int(np.sum(floor_bad))

    if oob_rate > 0.35 or roll_bad_rate > 0.25:
        rec = "compose_replace"
    elif oob_rate > 0.03 or limb_rate > 0.08 or max_roll > 12.0 or floor_cnt > 0:
        rec = "retarget"
    else:
        rec = "keep_raw"

    metrics = {
        "torso_oob_rate": round(oob_rate, 4),
        "limb_cut_rate": round(limb_rate, 4),
        "roll_over_12deg_rate": round(roll_bad_rate, 4),
        "max_roll_deg": round(max_roll, 2),
        "floor_penetration_frames": floor_cnt,
        "hard_cut_count": len(cuts),
        "core_lost_pct": round(core_lost_pct, 2),
        "full_limb_cut_pct": round(full_limb_cut_pct, 2),
        "cu_preserved_pct": round(cu_preserved_pct, 2),
        "vscale_retention_median": round(vscale_retention_median, 4),
    }
    return metrics, rec


def diagnose_camera(
    motion_vmd: Path | str,
    camera_vmd: Path | str,
    *,
    pmx_path: Path | str | None = None,
    aspect: str | float = "9:16",
    start_frame: int | None = None,
    end_frame: int | None = None,
) -> dict[str, Any]:
    """体检老镜头在目标画幅（如 9:16 竖屏）下的出画率、切手脚率、真实屏幕 Roll 与穿地风险。"""
    rig = read_pmx_rig_metrics(pmx_path)
    bones = read_vmd_bones(motion_vmd, bone_filter=FK_REQUIRED_BONES)
    cams = read_vmd_cameras(camera_vmd)
    if not cams:
        raise ValueError(f"相机 VMD 中无有效相机关键帧: {camera_vmd}")

    skel = reconstruct_skeleton_trajectory(bones, rig, start_frame=start_frame, end_frame=end_frame)
    sf, ef = skel["start_frame"], skel["end_frame"]
    asp = parse_aspect_ratio(aspect)
    cam_s30, cuts = sample_camera_30fps(cams, sf, ef)
    metrics, rec_action = _evaluate_camera_metrics(skel, cam_s30, cuts, asp)

    return {
        "ok": True,
        "command": "diagnose",
        "motion_vmd": str(Path(motion_vmd).resolve()),
        "camera_vmd": str(Path(camera_vmd).resolve()),
        "aspect": str(aspect),
        "window": {"start_frame": sf, "end_frame": ef, "total_frames": skel["total_frames"]},
        "rig": rig.to_dict(),
        "metrics": metrics,
        "recommendation": rec_action,
    }


def _build_rolled_screen_basis(fwd: np.ndarray, roll_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """由单位视线 `fwd` 与目标画面滚转 `roll_rad` 精确构造 Three.js 右手屏幕正交基 `(cam_x, cam_y)`。"""
    n = len(fwd)
    world_up = np.tile(np.array([0.0, 1.0, 0.0]), (n, 1))
    near_pole = np.abs(fwd[:, 1]) > 0.999
    if np.any(near_pole):
        world_up[near_pole] = np.array([0.0, 0.0, 1.0])
    right_0 = np.cross(fwd, world_up)
    right_0 /= np.maximum(np.linalg.norm(right_0, axis=-1, keepdims=True), 1e-12)
    up_0 = np.cross(right_0, fwd)
    up_0 /= np.maximum(np.linalg.norm(up_0, axis=-1, keepdims=True), 1e-12)

    cr, sr = np.cos(roll_rad)[:, None], np.sin(roll_rad)[:, None]
    cam_y = cr * up_0 - sr * right_0
    cam_y /= np.maximum(np.linalg.norm(cam_y, axis=-1, keepdims=True), 1e-12)
    cam_x = np.cross(fwd, cam_y)
    cam_x /= np.maximum(np.linalg.norm(cam_x, axis=-1, keepdims=True), 1e-12)
    return cam_x, cam_y


def retarget_camera(
    motion_vmd: Path | str,
    camera_vmd: Path | str,
    out_vmd: Path | str,
    *,
    pmx_path: Path | str | None = None,
    aspect: str | float = "9:16",
    target_mode: str = "social",
    start_frame: int | None = None,
    end_frame: int | None = None,
) -> dict[str, Any]:
    """Smart Reframe v3.2：将 16:9 相机安全重构为 9:16 竖屏镜头（分级景别保真 + 神韵 Roll + 同相位横摇 + dist=0 原生兼容）。"""
    rig = read_pmx_rig_metrics(pmx_path)
    bones = read_vmd_bones(motion_vmd, bone_filter=FK_REQUIRED_BONES)
    cams = read_vmd_cameras(camera_vmd)
    if not cams:
        raise ValueError(f"相机 VMD 中无有效相机关键帧: {camera_vmd}")

    skel = reconstruct_skeleton_trajectory(bones, rig, start_frame=start_frame, end_frame=end_frame)
    sf, ef = skel["start_frame"], skel["end_frame"]
    n = skel["total_frames"]
    asp = parse_aspect_ratio(aspect)

    cam_s30, base_cuts = sample_camera_30fps(cams, sf, ef)
    before_metrics, _ = _evaluate_camera_metrics(skel, cam_s30, base_cuts, asp)

    enhanced_cuts = _detect_enhanced_hard_cuts(cam_s30, base_cuts)
    seg_bounds = [0] + enhanced_cuts + [n]

    cam_pos, _, fwd, cam_x, cam_y, fov = vmd_cam_to_three_basis(cam_s30)
    rz_orig = compute_true_screen_roll_rad(cam_s30)
    pts_three = _pack_14_points_three(skel)
    in16, zc_orig, _, ny16, tan_v_orig = _compute_16x9_intent(pts_three, cam_pos, fwd, cam_x, cam_y, fov)

    # 1. 分级保护集（特写 / 半身 / 全身 / 空镜）
    face_in = in16[:, 1]
    hip_in = in16[:, 4]
    feet_in = in16[:, 12] | in16[:, 13]
    is_cu = face_in & (~hip_in)
    is_ms = face_in & hip_in & (~feet_in)

    prot = in16.copy()
    prot[is_cu] &= _CU_KEEP
    prot[is_ms] &= _MS_KEEP

    # 2. 神韵 Roll 曲线
    rz_out = rz_orig.copy()
    if target_mode == "ai_ref":
        r_lim = math.radians(2.0)
        rz_out = r_lim * np.tanh(rz_orig / max(r_lim * 1.5, 1e-4))
    else:
        r16 = math.radians(16.0)
        r5 = math.radians(5.0)
        r22 = math.radians(22.0)
        r115 = math.radians(115.0)
        for i in range(len(seg_bounds) - 1):
            s0, s1 = seg_bounds[i], seg_bounds[i + 1]
            seg_r = rz_orig[s0:s1]
            if seg_r.size == 0:
                continue
            if float(np.max(np.abs(seg_r))) <= r115:
                ar = np.abs(seg_r)
                rz_out[s0:s1] = np.where(
                    ar <= r16,
                    seg_r,
                    np.sign(seg_r) * (r16 + r5 * np.tanh((ar - r16) / r22)),
                )

    # 3. 扶正后屏幕局部坐标系投影
    cam_x_r, cam_y_r = _build_rolled_screen_basis(fwd, rz_out)
    rel_r = pts_three - cam_pos[:, None, :]
    xc0 = np.einsum("nkj,nj->nk", rel_r, cam_x_r)
    yc0 = np.einsum("nkj,nj->nk", rel_r, cam_y_r)
    zc0 = np.einsum("nkj,nj->nk", rel_r, fwd)

    # 4. 横摇掠过感同相位比例映射 + 条件式发顶余量保护
    dx_local = np.zeros(n, dtype=np.float64)
    dy_local = np.zeros(n, dtype=np.float64)
    z_ref = np.full(n, 20.0, dtype=np.float64)
    asp16 = 16.0 / 9.0

    for i in range(n):
        m = prot[i]
        if not np.any(m):
            continue
        sz = np.maximum(zc0[i, m], 0.8)
        z_ref[i] = float(np.median(sz))
        if asp < 1.0:
            u_left = float(np.min((xc0[i, m] - _PAD_WORLD[m]) / sz))
            u_right = float(np.max((xc0[i, m] + _PAD_WORLD[m]) / sz))
            u_mid = 0.5 * (u_left + u_right)
            tau16_orig = tan_v_orig[i] * asp16
            tau9_orig = tan_v_orig[i] * asp
            nx16_mid = u_mid / max(tau16_orig, 1e-4)
            nx9_target = float(np.clip(0.35 * nx16_mid, -0.24, 0.24))
            u_target = nx9_target * tau9_orig
            dx_local[i] = (u_mid - u_target) * z_ref[i]

        # 仅当原 16:9 下 head_top 本在框内时执行发顶余量保护
        if zc_orig[i, 0] > 0.8 and ny16[i, 0] <= 0.92:
            safe_z0_head = max(float(zc0[i, 0]), 0.8)
            head_over = max(0.0, (float(yc0[i, 0]) + 1.05) / safe_z0_head - 0.87 * float(tan_v_orig[i]))
            dy_local[i] = head_over * safe_z0_head

    # 段内双向零相位平滑 dx_local / dy_local
    seg_alphas: list[float] = []
    for i in range(len(seg_bounds) - 1):
        s0, s1 = seg_bounds[i], seg_bounds[i + 1]
        pos_span = float(np.max(np.linalg.norm(cam_pos[s0:s1] - cam_pos[s0], axis=-1))) if s1 > s0 else 0.0
        alpha = 0.12 if pos_span < 0.2 else 0.28
        seg_alphas.append(alpha)
        if s1 - s0 >= 3:
            dx_local[s0:s1] = _bidirectional_exp_smooth(dx_local[s0:s1], alpha=alpha)
            dy_local[s0:s1] = _bidirectional_exp_smooth(dy_local[s0:s1], alpha=alpha)

    cam_pos1 = cam_pos + dx_local[:, None] * cam_x_r + dy_local[:, None] * cam_y_r
    xc1 = xc0 - dx_local[:, None]
    yc1 = yc0 - dy_local[:, None]

    # 5. 居中后按景别上限微扩 FOV 与受限 Dolly-Back
    fov_new = fov.copy()
    dolly_back = np.zeros(n, dtype=np.float64)
    for i in range(n):
        m = prot[i]
        if not np.any(m):
            continue
        sz = np.maximum(zc0[i, m], 0.8)
        req_u = float(np.max((np.abs(xc1[i, m]) + _PAD_WORLD[m]) / sz))
        req_v = float(np.max((np.abs(yc1[i, m]) + _PAD_WORLD[m]) / sz))
        cap_u = 0.92 * float(tan_v_orig[i]) * asp
        cap_v = 0.92 * float(tan_v_orig[i])
        need_scale = max(1.0, req_u / max(cap_u, 1e-4), req_v / max(cap_v, 1e-4))
        if need_scale <= 1.0001:
            continue

        if is_cu[i]:
            fov_mul_cap, dolly_cap = 1.10, 1.18
        elif is_ms[i]:
            fov_mul_cap, dolly_cap = 1.15, 1.46
        else:
            fov_mul_cap, dolly_cap = 1.18, 1.75

        fov_cap_deg = max(float(fov[i]), 38.0)
        max_tan_mul = min(fov_mul_cap, math.tan(math.radians(fov_cap_deg * 0.5)) / max(float(tan_v_orig[i]), 1e-4))
        tan_mul = min(need_scale, max(1.0, max_tan_mul))
        fov_new[i] = 2.0 * math.degrees(math.atan(float(tan_v_orig[i]) * tan_mul))

        rem_scale = need_scale / max(tan_mul, 1.0)
        dolly_mul = min(rem_scale, dolly_cap)
        dolly_back[i] = max(0.0, (dolly_mul - 1.0) * z_ref[i])

    for i in range(len(seg_bounds) - 1):
        s0, s1 = seg_bounds[i], seg_bounds[i + 1]
        if s1 - s0 >= 3:
            alpha = seg_alphas[i]
            fov_new[s0:s1] = _bidirectional_exp_smooth(fov_new[s0:s1], alpha=alpha)
            dolly_back[s0:s1] = _bidirectional_exp_smooth(dolly_back[s0:s1], alpha=alpha)

    cam_pos2 = cam_pos1 - fwd * dolly_back[:, None]

    # 地板高度保护
    floor_min = 0.85
    floor_clamps = int(np.sum(cam_pos2[:, 1] < floor_min))
    if floor_clamps > 0:
        cam_pos2[:, 1] = np.maximum(cam_pos2[:, 1], floor_min)

    # 6. 沿精确单位向量 fwd 重建健康锚距（原生兼容 dist=0 Blender Eye-Mode 相机）
    orig_dist_abs = np.abs(cam_s30[:, 0])
    anchor_d = np.where(
        orig_dist_abs > 1.0,
        orig_dist_abs + dolly_back,
        np.maximum(z_ref + dolly_back, 15.0),
    )
    tgt_out = cam_pos2 + fwd * anchor_d[:, None]

    eff_cuts = [] if target_mode == "ai_ref" else enhanced_cuts
    rebuilt = three_pose_to_vmd_cam(cam_pos2, tgt_out, fov_deg=fov_new, roll_rad=rz_out)
    unwrap_bounds = [0] + eff_cuts + [n]
    for i in range(len(unwrap_bounds) - 1):
        s0, s1 = unwrap_bounds[i], unwrap_bounds[i + 1]
        if s1 - s0 >= 2:
            rebuilt[s0:s1, 4] = np.unwrap(rebuilt[s0:s1, 4])
            rebuilt[s0:s1, 5] = np.unwrap(rebuilt[s0:s1, 5])
            rebuilt[s0:s1, 6] = np.unwrap(rebuilt[s0:s1, 6])

    rig_baked = rig.source != "standard_tda"
    kfs = cam_array_to_keyframes(rebuilt, sf, hard_cuts=eff_cuts, sample_step=2)
    write_info = write_camera_vmd(kfs, out_vmd, rig_baked=rig_baked)
    after_s30, after_cuts = sample_camera_30fps(kfs, sf, ef)
    after_metrics, _ = _evaluate_camera_metrics(skel, after_s30, after_cuts, asp, orig_cam_s30=cam_s30)

    return {
        "ok": True,
        "command": "retarget",
        "out_vmd": write_info["path"],
        "eof_ok": write_info["eof_ok"],
        "keyframes": write_info["cameras"],
        "aspect": str(aspect),
        "target_mode": target_mode,
        "window": {"start_frame": sf, "end_frame": ef, "total_frames": n},
        "rig": rig.to_dict(),
        "shield_stats": {"capsule_push_frames": 0, "floor_clamp_frames": floor_clamps},
        "before_metrics": before_metrics,
        "after_metrics": after_metrics,
    }


__all__ = [
    "batch_retarget_corpus",
    "cam_array_to_keyframes",
    "diagnose_camera",
    "parse_aspect_ratio",
    "retarget_camera",
]
