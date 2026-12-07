"""国风尾镜 360° 正脸锁向、画卷池净化与内生静止谢幕窗自动对齐回归测试。"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from cadence_cam.bricks import BRICK_CATALOG, _solve_unoccluded_face_yaw_deg, synthesize_brick_segment
from cadence_cam.composer_and_argue import compose_camera
from cadence_cam.cue_sheet import reconcile_shots_with_cues, scan_rehearsal_cues
from cadence_cam.pmx_rig import STANDARD_TDA_RIG
from cadence_cam.projection_and_shield import vmd_cam_to_three_basis
from cadence_cam.skeleton_fk import FK_REQUIRED_BONES, reconstruct_skeleton_trajectory
from cadence_cam.strategies import CAMERA_STRATEGY_PROFILES, build_strategy_brick_items
from cadence_cam.stunt_bricks import blend_camera_transition_spherical
from cadence_cam.vmd_io import read_vmd_bones, read_vmd_cameras, sample_camera_30fps


def _quat_axis(ax: float, ay: float, az: float, angle: float) -> tuple[float, float, float, float]:
    h = 0.5 * angle
    s = math.sin(h)
    return (ax * s, ay * s, az * s, math.cos(h))


def _write_turn180_curtain_vmd(
    path: Path,
    *,
    n_frames: int = 480,
    still_tail_frames: int = 120,
    end_yaw_deg: float = 180.0,
) -> Path:
    """生成前段舞动转身至指定朝向（默认 180° 朝 +Z）、末尾 stationary 原地静止谢幕的合成 VMD。"""
    header = b"Vocaloid Motion Data 0002\x00".ljust(30, b"\x00")
    model = b"GuofengCurtain".ljust(20, b"\x00")
    interp64 = bytes([20, 20, 107, 107] * 16)
    recs: list[bytes] = []

    def _add(name: str, f: int, pos: tuple[float, float, float], rot=(0.0, 0.0, 0.0, 1.0)) -> None:
        nb = name.encode("shift_jis").ljust(15, b"\x00")[:15]
        recs.append(nb + struct.pack("<I7f", f, *pos, *rot) + interp64)

    cut_start = max(60, n_frames - still_tail_frames)
    turn_start = max(30, cut_start - 90)
    end_rad = math.radians(end_yaw_deg)

    for f in range(0, n_frames + 1, 3):
        t = f / 30.0
        if f < cut_start:
            dx = 2.0 * math.sin(t * 1.1)
            dy = -0.6 * abs(math.sin(t * 2.0))
            if f >= turn_start:
                u = (f - turn_start) / max(1, cut_start - turn_start)
                yaw = end_rad * (u * u * (3.0 - 2.0 * u))
            else:
                yaw = 0.0
            l_foot = (dx - 0.9 * math.sin(t * 2.2), max(0.0, 0.9 * math.sin(t * 2.2)), 0.0)
            r_foot = (dx + 0.9 * math.cos(t * 2.2), max(0.0, 0.9 * math.cos(t * 2.2)), 0.0)
            r_arm = _quat_axis(1.0, 0.0, 0.0, -1.1 + 0.35 * math.sin(t * 2.5))
        else:
            # 末尾原地静止谢幕：定格面向 end_yaw_deg，双脚落地零水平位移
            dx = 2.0 * math.sin((cut_start / 30.0) * 1.1)
            dy = 0.0
            yaw = end_rad
            l_foot = (dx - 0.8, 0.0, 0.0)
            r_foot = (dx + 0.8, 0.0, 0.0)
            r_arm = _quat_axis(1.0, 0.0, 0.0, -0.25)

        _add("センター", f, (dx, dy, 0.0), _quat_axis(0.0, 1.0, 0.0, yaw))
        _add("右腕", f, (0.0, 0.0, 0.0), r_arm)
        _add("左足ＩＫ", f, l_foot)
        _add("右足ＩＫ", f, r_foot)

    payload = header + model + struct.pack("<I", len(recs)) + b"".join(recs) + struct.pack("<IIIII", 0, 0, 0, 0, 0)
    path.write_bytes(payload)
    return path


@pytest.mark.parametrize("end_yaw_deg", (180.0, 90.0, -90.0, 0.0))
@pytest.mark.parametrize("outro_brick", ("Pullback_Wide_Outro", "Contrast_Extreme_Wide_Outro", "Ending_Fairy_CU"))
def test_outro_360_front_face_tracking_no_back_shot(
    tmp_path: Path,
    end_yaw_deg: float,
    outro_brick: str,
) -> None:
    """舞者转身至 180°(+Z) / ±90°(±X) / 0°(-Z) 收尾时，尾镜相机始终位于舞者正面（点积 > 0.75）。"""
    mot = _write_turn180_curtain_vmd(tmp_path / f"turn_{int(end_yaw_deg)}.vmd", n_frames=300, still_tail_frames=90, end_yaw_deg=end_yaw_deg)
    bones = read_vmd_bones(mot, bone_filter=FK_REQUIRED_BONES)
    skel = reconstruct_skeleton_trajectory(bones, STANDARD_TDA_RIG, start_frame=0, end_frame=299)

    s0, s1 = 210, 300
    spec = BRICK_CATALOG[outro_brick]
    cam_seg = synthesize_brick_segment(spec, skel, s0, s1, aspect=16.0 / 9.0, target_mode="social")
    cam_pos, tgt, _, _, _, _ = vmd_cam_to_three_basis(cam_seg)

    # 舞者末段 Three.js 正面朝向向量（skel["head_forward"] 为 MMD 坐标，转 Three.js 需对 X 取反）
    hf_mmd = np.mean(skel["head_forward"][s1 - 10 : s1], axis=0)
    front_xz = np.array([-float(hf_mmd[0]), float(hf_mmd[2])], dtype=np.float64)
    front_xz /= max(float(np.linalg.norm(front_xz)), 1e-6)

    to_cam_xz = np.array([float(cam_pos[-1, 0] - tgt[-1, 0]), float(cam_pos[-1, 2] - tgt[-1, 2])], dtype=np.float64)
    to_cam_xz /= max(float(np.linalg.norm(to_cam_xz)), 1e-6)
    dot_front = float(np.dot(to_cam_xz, front_xz))
    assert dot_front > 0.75, f"{outro_brick} @ {end_yaw_deg}° 拍歪/拍后背: dot={dot_front:.3f}, front={front_xz}, to_cam={to_cam_xz}"

    if abs(end_yaw_deg - 180.0) < 1e-3:
        assert float(cam_pos[-1, 2]) > float(tgt[-1, 2]) + 5.0, "180°(+Z) 收尾时相机应位于舞者 +Z 正前方"

    solved_yaw = _solve_unoccluded_face_yaw_deg(skel, s0, s1, 0.0)
    assert -180.0 <= solved_yaw <= 180.0


def test_spherical_transition_crosses_180_shortest_arc() -> None:
    """核查 blend_camera_transition_spherical 跨越 ±180° 方位角时走最短圆周角（不绕 340° 大风车）。"""
    from cadence_cam.projection_and_shield import three_pose_to_vmd_cam

    n = 30
    tgt = np.tile([0.0, 12.0, 0.0], (n, 1))
    yaws = np.concatenate([np.full(15, math.radians(170.0)), np.full(15, math.radians(-170.0))])
    pos = np.stack([20.0 * np.sin(yaws), np.full(n, 12.0), -20.0 * np.cos(yaws)], axis=-1)
    cam = three_pose_to_vmd_cam(pos, tgt, fov_deg=32.0, roll_rad=0.0)

    blend_camera_transition_spherical(cam, s0=15, blend=6)
    bpos, btgt, _, _, _, _ = vmd_cam_to_three_basis(cam)
    rel = bpos - btgt
    mid_yaw = np.arctan2(rel[9:22, 0], -rel[9:22, 2])
    # 最短圆周角穿过 ±180°（|yaw| >= 165°），绝不绕行到 0°(-Z) 一侧
    assert float(np.min(np.abs(np.degrees(mid_yaw)))) >= 165.0


def test_poetic_scroll_72s_purified_no_dutch_and_zero_adjacent_dup(tmp_path: Path) -> None:
    """验证 poetic_scroll 全 edition 72s 展开不含 Spine_Dutch_Groove，且大招降级后相邻 brick_id 零重复。"""
    prof = CAMERA_STRATEGY_PROFILES["poetic_scroll"]
    assert "Spine_Dutch_Groove" not in prof.bricks
    for var in prof.edition_variants:
        assert "Spine_Dutch_Groove" not in var

    for ed in (0, 1, 2):
        _, items = build_strategy_brick_items("poetic_scroll", 2160, edition=ed)
        bids = [it["spec"].brick_id for it in items]
        assert "Spine_Dutch_Groove" not in bids
        for i in range(1, len(bids)):
            assert bids[i] != bids[i - 1], f"edition={ed} 出现相邻重复: {bids}"

    # 构造含局部高踢腿的 15s 舞步验证 poetic_scroll 降级去重（prev_bid 与 next_bid 双重防重）
    mot = _write_turn180_curtain_vmd(tmp_path / "kick_scroll.vmd", n_frames=450, still_tail_frames=60)
    bones = read_vmd_bones(mot, bone_filter=FK_REQUIRED_BONES)
    skel = reconstruct_skeleton_trajectory(bones, STANDARD_TDA_RIG, start_frame=0, end_frame=449)
    # 人工注入一段高踢腿到倒数第二镜区间，诱导 Silhouette_Rim_Profile 触发 poetic_scroll 降级
    skel["kinetics"]["foot_lift_max"][240:330] = 8.0
    cues = scan_rehearsal_cues(skel)
    segs = [
        {"slot": "poetic_scroll_0", "spec": BRICK_CATALOG["Scroll_Thirds_Lead"], "raw": "Scroll_Thirds_Lead", "pitch_override": None, "s0": 0, "s1": 150},
        {"slot": "poetic_scroll_1", "spec": BRICK_CATALOG["Sleeve_Finger_Follow"], "raw": "Sleeve_Finger_Follow", "pitch_override": None, "s0": 150, "s1": 240},
        {"slot": "poetic_scroll_2", "spec": BRICK_CATALOG["Silhouette_Rim_Profile"], "raw": "Silhouette_Rim_Profile", "pitch_override": None, "s0": 240, "s1": 340},
        {"slot": "poetic_scroll_3", "spec": BRICK_CATALOG["Lyrical_Parallax"], "raw": "Lyrical_Parallax", "pitch_override": None, "s0": 340, "s1": 390},
        {"slot": "poetic_scroll_4", "spec": BRICK_CATALOG["Pullback_Wide_Outro"], "raw": "Pullback_Wide_Outro", "pitch_override": None, "s0": 390, "s1": 450},
    ]
    guarded, _ = reconcile_shots_with_cues(segs, skel, cues, cut_style="smooth", target_mode="social")
    g_bids = [s["spec"].brick_id for s in guarded]
    for i in range(1, len(g_bids)):
        assert g_bids[i] != g_bids[i - 1], f"降级后出现相邻重复积木: {g_bids}"


def test_endogenous_curtain_call_aligns_without_beats_json_and_tracks_180_front(tmp_path: Path) -> None:
    """未传外部 beats_json 时，末尾 4s 原地静止谢幕动作自动触发 curtain_aligned=True 且尾镜正面锁向 180° 舞者。"""
    mot = _write_turn180_curtain_vmd(tmp_path / "curtain_4s_180.vmd", n_frames=480, still_tail_frames=120, end_yaw_deg=180.0)
    out_vmd = tmp_path / "poetic_curtain.vmd"
    res = compose_camera(
        mot,
        out_vmd,
        strategy="poetic_scroll",
        edition=1,
        aspect="16:9",
        target_mode="social",
        start_frame=0,
        end_frame=479,
    )
    assert res["ok"] is True
    assert res["reconcile_stats"]["curtain_aligned"] is True
    sp = json.loads(Path(res["shotplan_json"]).read_text(encoding="utf-8"))
    assert sp["reconcile_stats"]["curtain_aligned"] is True

    last_shot = res["shots"][-1]
    assert last_shot["brick_id"] == "Pullback_Wide_Outro"
    # 末尾 4s 谢幕窗 [360, 480]，尾镜起点应向前对齐覆盖谢幕区
    assert last_shot["start_frame"] <= 366, f"尾镜未充分前对齐覆盖谢幕区: {last_shot}"
    # 整片不含 Spine_Dutch_Groove 且相邻积木零重复
    bids = [s["brick_id"] for s in res["shots"]]
    assert "Spine_Dutch_Groove" not in bids
    for i in range(1, len(bids)):
        assert bids[i] != bids[i - 1]

    # 验证最终写出的 VMD 末帧相机世界位置确实在 +Z 舞者正前方
    cam_s30, _ = sample_camera_30fps(read_vmd_cameras(out_vmd), 0, 479)
    pos, tgt, _, _, _, _ = vmd_cam_to_three_basis(cam_s30)
    assert float(pos[-1, 2]) > float(tgt[-1, 2]) + 5.0
