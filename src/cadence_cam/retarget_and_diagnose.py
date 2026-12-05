"""老镜头体检 (`diagnose_camera`)、2010s 16:9->9:16 竖屏安全重构 (`retarget_camera`) 与关键帧抽稀工具。"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from cadence_cam.pmx_rig import read_pmx_rig_metrics
from cadence_cam.projection_and_shield import (
    apply_collision_and_floor_shield,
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
    # 对高角速度过渡区自适应加密为 step=2（严守 Δf>=2 防伪硬切，同时消除 3 帧欧拉插值寄生滚转）
    if n >= 4 and step > 2:
        drot = np.linalg.norm(np.diff(cam_s30[:, 4:7], axis=0), axis=-1)
        for i in range(2, n - 2, 2):
            if float(np.max(drot[max(0, i - 2) : min(n - 1, i + 2)])) > 0.14:
                keep.add(i)
    for c in hard_set:
        keep.add(c - 1)
        keep.add(c)
    # 非硬切相邻关键帧间隔防撞（特别修复 n % 3 == 2 时 n-2 与 n-1 触发 Δ1f 伪硬切）
    if n >= 3 and (n - 1) not in hard_set and (n - 2) in keep and (n - 2) not in hard_set:
        keep.discard(n - 2)
    sorted_keep = sorted(keep)
    clean_keep: list[int] = []
    for idx in sorted_keep:
        if clean_keep and (idx - clean_keep[-1] <= 1) and (idx not in hard_set):
            if idx == n - 1 and clean_keep[-1] not in hard_set and len(clean_keep) > 1:
                clean_keep[-1] = idx
            continue
        clean_keep.append(idx)
    out: list[VmdCameraFrame] = []
    for idx in clean_keep:
        row = cam_s30[idx]
        ip = (interp_by_frame or {}).get(idx, CAM_INTERP_EASE)
        if idx in hard_cuts:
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


def _evaluate_camera_metrics(skel: dict[str, Any], cam_s30: np.ndarray, cuts: list[int], asp: float) -> tuple[dict[str, Any], str]:
    n = skel["total_frames"]
    cam_pos, _, _, _, _, _ = vmd_cam_to_three_basis(cam_s30)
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
    """将 2010s 16:9 老镜头安全重构为 9:16 竖屏镜头（混合扩角 + 四肢安全拉距 + 真实 Roll 扶正 + 三级防穿帮）。"""
    rig = read_pmx_rig_metrics(pmx_path)
    bones = read_vmd_bones(motion_vmd, bone_filter=FK_REQUIRED_BONES)
    cams = read_vmd_cameras(camera_vmd)
    if not cams:
        raise ValueError(f"相机 VMD 中无有效相机关键帧: {camera_vmd}")

    skel = reconstruct_skeleton_trajectory(bones, rig, start_frame=start_frame, end_frame=end_frame)
    sf, ef = skel["start_frame"], skel["end_frame"]
    n = skel["total_frames"]
    asp = parse_aspect_ratio(aspect)

    cam_s30, cuts = sample_camera_30fps(cams, sf, ef)
    before_metrics, _ = _evaluate_camera_metrics(skel, cam_s30, cuts, asp)

    cam_pos, tgt_pos, fwd, _, _, fov = vmd_cam_to_three_basis(cam_s30)
    rz = compute_true_screen_roll_rad(cam_s30)

    if asp < 1.0:
        ratio_scale = min(1.8, (16.0 / 9.0) / max(asp, 0.35))
        fov_boost = fov * (1.0 + 0.32 * (math.sqrt(ratio_scale) - 1.0))
        fov = np.clip(fov_boost, 28.0, 36.0) if target_mode == "ai_ref" else np.clip(fov_boost, 26.0, 44.0)

    roll_lim = math.radians(2.0 if target_mode == "ai_ref" else 10.0)
    rz = roll_lim * np.tanh(rz / max(roll_lim * 1.5, 1e-4))

    def _to_three(arr: np.ndarray) -> np.ndarray:
        return np.stack([-arr[:, 0], arr[:, 1], arr[:, 2]], axis=-1)

    p_body = 0.55 * _to_three(skel["chest"]) + 0.45 * _to_three(skel["hip"])
    p_lh, p_rh = _to_three(skel["l_hand"]), _to_three(skel["r_hand"])
    p_lf, p_rf = _to_three(skel["l_foot"]), _to_three(skel["r_foot"])

    offset_xz = np.hypot(tgt_pos[:, 0] - p_body[:, 0], tgt_pos[:, 2] - p_body[:, 2])
    pull_w = np.clip((offset_xz - 1.5) / 6.0, 0.0, 0.82)[:, None]
    tgt_fixed = tgt_pos * (1.0 - pull_w) + p_body * pull_w

    half_w = np.maximum.reduce([
        np.abs(p_lh[:, 0] - tgt_fixed[:, 0]),
        np.abs(p_rh[:, 0] - tgt_fixed[:, 0]),
        np.abs(p_lf[:, 0] - tgt_fixed[:, 0]),
        np.abs(p_rf[:, 0] - tgt_fixed[:, 0]),
        np.full(n, 3.8 * rig.height_scale),
    ]) + 1.4 * rig.height_scale
    tan_h = np.tan(np.radians(fov * 0.5)) * max(asp, 0.35)
    min_dist_h = half_w / np.maximum(0.84 * tan_h, 1e-4)

    cur_dist = np.maximum(np.linalg.norm(tgt_fixed - cam_pos, axis=-1), 1.0)
    new_dist = np.maximum(cur_dist, min_dist_h)
    new_cam_pos = tgt_fixed - fwd * new_dist[:, None]

    eff_cuts = [] if target_mode == "ai_ref" else cuts
    rebuilt = three_pose_to_vmd_cam(new_cam_pos, tgt_fixed, fov_deg=fov, roll_rad=rz)
    shielded, shield_stats = apply_collision_and_floor_shield(
        rebuilt, skel, hard_cuts=eff_cuts, smooth_alpha=0.22 if target_mode == "ai_ref" else 0.35,
    )

    kfs = cam_array_to_keyframes(shielded, sf, hard_cuts=eff_cuts, sample_step=2)
    write_info = write_camera_vmd(kfs, out_vmd)
    after_s30, after_cuts = sample_camera_30fps(kfs, sf, ef)
    after_metrics, _ = _evaluate_camera_metrics(skel, after_s30, after_cuts, asp)

    return {
        "ok": True,
        "command": "retarget",
        "out_vmd": write_info["path"],
        "eof_ok": write_info["eof_ok"],
        "keyframes": write_info["cameras"],
        "aspect": str(aspect),
        "target_mode": target_mode,
        "window": {"start_frame": sf, "end_frame": ef, "total_frames": n},
        "shield_stats": shield_stats,
        "before_metrics": before_metrics,
        "after_metrics": after_metrics,
    }
