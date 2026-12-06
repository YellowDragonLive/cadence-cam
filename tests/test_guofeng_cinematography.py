"""中国风镜头艺术深度升级全矩阵测试（v0.3）：
  1. `guofeng` 先验库分桶检索与无 `genres` 旧库向后兼容；
  2. `Scroll_Thirds_Lead` 16:9 黄金分割偏心留白 vs 9:16 / ai_ref 防出画收敛；
  3. `Sleeve_Finger_Follow` 兰花指平滑追手防穿胸、零破地与 Roll 合规；
  4. 75s（2250 帧）`poetic_scroll` 长视频多乐章展开（>=10 镜、相邻不重复、0 硬切、零破地）。
"""
from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import pytest

from cadence_cam.bricks import BRICK_CATALOG, resolve_brick_id, synthesize_brick_segment
from cadence_cam.composer_and_argue import compose_camera, diagnose_camera
from cadence_cam.motion_graph_bank import (
    BUILTIN_MASTER_BEZIERS,
    _infer_folder_genre,
    load_camera_bank,
    retrieve_master_style,
)
from cadence_cam.platform_paths import get_default_bank_path
from cadence_cam.pmx_rig import STANDARD_TDA_RIG
from cadence_cam.projection_and_shield import compute_true_screen_roll_rad, vmd_cam_to_three_basis
from cadence_cam.skeleton_fk import FK_REQUIRED_BONES, reconstruct_skeleton_trajectory
from cadence_cam.strategies import CAMERA_STRATEGY_PROFILES, build_strategy_brick_items
from cadence_cam.vmd_io import read_vmd_bones, read_vmd_cameras, sample_camera_30fps


def _quat_from_axis_angle(ax: float, ay: float, az: float, angle: float) -> tuple[float, float, float, float]:
    half = 0.5 * angle
    s = math.sin(half)
    return (ax * s, ay * s, az * s, math.cos(half))


def _write_guofeng_dance_vmd(path: Path, *, n_frames: int = 2250, head_turn_deg: float = 28.0) -> Path:
    """生成中国风长舞合成 VMD（含持续水袖兰花指挥动、侧目视线、周期性轻转身与局部抬步）。"""
    header = b"Vocaloid Motion Data 0002\x00".ljust(30, b"\x00")
    model = b"GuofengDancer".ljust(20, b"\x00")
    interp64 = bytes([20, 20, 107, 107] * 16)
    recs: list[bytes] = []

    def _add(name: str, f: int, pos: tuple[float, float, float], rot=(0.0, 0.0, 0.0, 1.0)) -> None:
        nb = name.encode("shift_jis").ljust(15, b"\x00")[:15]
        recs.append(nb + struct.pack("<I7f", f, *pos, *rot) + interp64)

    step = 15 if n_frames >= 1200 else 5
    for f in range(0, n_frames + 1, step):
        t = f / 30.0
        dx = 2.2 * math.sin(t * 0.45)
        dy = -0.7 * abs(math.sin(t * 1.1))
        # 温和侧身与偶尔转身
        yaw_ang = math.radians(15.0) * math.sin(t * 0.35)
        _add("センター", f, (dx, dy, 0.0), _quat_from_axis_angle(0.0, 1.0, 0.0, yaw_ang))
        # 头部保持明确侧向视线，触发画卷三分留白
        _add("頭", f, (0.0, 0.0, 0.0), _quat_from_axis_angle(0.0, 1.0, 0.0, math.radians(head_turn_deg)))
        # 右臂兰花指高举划弧，左臂轻摆
        r_arm_ang = -1.25 + 0.45 * math.sin(t * 2.1)
        l_arm_ang = -0.35 + 0.20 * math.cos(t * 1.3)
        _add("右腕", f, (0.0, 0.0, 0.0), _quat_from_axis_angle(1.0, 0.0, 0.0, r_arm_ang))
        _add("右ひじ", f, (0.0, 0.0, 0.0), _quat_from_axis_angle(0.0, 0.0, 1.0, 0.45 * math.sin(t * 2.4)))
        _add("左腕", f, (0.0, 0.0, 0.0), _quat_from_axis_angle(1.0, 0.0, 0.0, l_arm_ang))
        # 脚步轻盈移步
        _add("左足ＩＫ", f, (dx - 0.8 * math.sin(t * 1.2), max(0.0, 0.4 * math.sin(t * 1.2)), 0.0))
        _add("右足ＩＫ", f, (dx + 0.8 * math.cos(t * 1.2), max(0.0, 0.4 * math.cos(t * 1.2)), 0.0))

    payload = header + model + struct.pack("<I", len(recs)) + b"".join(recs) + struct.pack("<IIIII", 0, 0, 0, 0, 0)
    path.write_bytes(payload)
    return path


def test_guofeng_genre_bucket_and_legacy_bank_compat() -> None:
    """验证古风关键词识别、genre 分桶优先检索、旧版无 genres 字段向后兼容，以及默认库 >=200 条古风切片。"""
    assert _infer_folder_genre(Path("data/library/寄明月_国风扇子舞")) == "guofeng"
    assert _infer_folder_genre(Path("data/library/浪人琵琶_古风")) == "guofeng"
    assert _infer_folder_genre(Path("data/library/Kpop_Power_Stage")) == "pop"

    # 1) 合成带 genres 的先验库：验证 guofeng 精准分桶 + 次选 guofeng 全池
    synth_bank = {
        "labels": np.array(["Establish_Full", "Lyrical_Parallax", "Establish_Full"], dtype="U32"),
        "genres": np.array(["pop", "guofeng", "guofeng"], dtype="U16"),
        "kinetics": np.array([[0.5, 0.5, 0.1, 4.0], [0.2, 0.6, 0.1, 5.0], [0.1, 0.2, 0.05, 6.0]], dtype=np.float32),
        "dist_curves": np.array([np.full(16, 1.2), np.full(16, 0.92), np.full(16, 1.05)], dtype=np.float32),
        "beziers": np.array([[20] * 24, [45] * 24, [60] * 24], dtype=np.uint8),
    }
    r_exact = retrieve_master_style("Establish_Full", 6.0, (0.1, 0.2, 0.05), synth_bank, genre="guofeng")
    assert r_exact["source"] == "human_camera_bank"
    assert r_exact["matched_index"] == 2
    assert r_exact["matched_genre"] == "guofeng"

    # 积木名不在 labels 中时，guofeng 模式应次选 guofeng 全池（不会落到 index=0 的 pop）
    r_pool = retrieve_master_style("Scroll_Thirds_Lead", 5.0, (0.2, 0.6, 0.1), synth_bank, genre="guofeng")
    assert r_pool["matched_index"] == 1
    assert r_pool["matched_genre"] == "guofeng"

    # 2) 无 genres 字段的旧版 .npz 向后兼容
    legacy_bank = {k: v for k, v in synth_bank.items() if k != "genres"}
    r_leg = retrieve_master_style("Establish_Full", 4.0, (0.5, 0.5, 0.1), legacy_bank, genre="guofeng")
    assert r_leg["source"] == "human_camera_bank"
    assert r_leg["matched_index"] == 0

    # 3) 校验已重新训练落盘的真实 data/human_camera_bank.npz
    real_bank = load_camera_bank(get_default_bank_path())
    assert real_bank is not None
    assert "genres" in real_bank
    gf_count = int(np.sum(real_bank["genres"] == "guofeng"))
    assert gf_count >= 200, f"真实先验库 guofeng 切片不足 200: {gf_count}"


def test_scroll_thirds_lead_16x9_lead_room_vs_9x16_safe(tmp_path: Path) -> None:
    """验证 Scroll_Thirds_Lead 在 16:9 横屏产生可见黄金分割偏心留白，9:16 与 ai_ref 收敛严防出画且 0 Roll。"""
    assert resolve_brick_id("scroll_thirds").brick_id == "Scroll_Thirds_Lead"
    assert resolve_brick_id("三分留白").brick_id == "Scroll_Thirds_Lead"
    assert resolve_brick_id("画卷留白").brick_id == "Scroll_Thirds_Lead"
    assert "Scroll_Thirds_Lead" in BUILTIN_MASTER_BEZIERS

    mot = _write_guofeng_dance_vmd(tmp_path / "scroll_test.vmd", n_frames=180, head_turn_deg=32.0)
    bones = read_vmd_bones(mot, bone_filter=FK_REQUIRED_BONES)
    skel = reconstruct_skeleton_trajectory(bones, STANDARD_TDA_RIG, start_frame=0, end_frame=179)
    spec = BRICK_CATALOG["Scroll_Thirds_Lead"]

    cam_16_9 = synthesize_brick_segment(spec, skel, 0, 180, aspect=16.0 / 9.0, target_mode="social")
    cam_9_16 = synthesize_brick_segment(spec, skel, 0, 180, aspect=9.0 / 16.0, target_mode="social")
    cam_airef = synthesize_brick_segment(spec, skel, 0, 180, aspect=16.0 / 9.0, target_mode="ai_ref")

    def _mid_lat_offset(cam_arr: np.ndarray) -> float:
        pos, tgt, _, cam_x, _, _ = vmd_cam_to_three_basis(cam_arr)
        # 取中段 [45:135] 计算目标点相对角色躯干中心的屏幕水平偏心距
        hip = np.stack([-skel["hip"][:, 0], skel["hip"][:, 1], skel["hip"][:, 2]], axis=-1)
        chest = np.stack([-skel["chest"][:, 0], skel["chest"][:, 1], skel["chest"][:, 2]], axis=-1)
        body_c = 0.5 * (hip + chest)
        lat = np.abs(np.einsum("ij,ij->i", tgt - body_c, cam_x))
        assert float(np.min(pos[:, 1])) > 0.3, "相机不得穿地"
        assert float(np.max(np.abs(np.degrees(compute_true_screen_roll_rad(cam_arr))))) < 0.2
        return float(np.mean(lat[45:135]))

    off_16_9 = _mid_lat_offset(cam_16_9)
    off_9_16 = _mid_lat_offset(cam_9_16)
    off_airef = _mid_lat_offset(cam_airef)
    assert off_16_9 >= 1.1, f"16:9 画卷三分留白偏心量过小: {off_16_9:.3f}"
    assert off_16_9 > off_9_16 * 2.0, f"9:16 应显著收敛防切袖: 16:9={off_16_9:.3f}, 9:16={off_9_16:.3f}"
    assert off_16_9 > off_airef * 2.0, f"ai_ref 应显著收敛稳像: 16:9={off_16_9:.3f}, ai_ref={off_airef:.3f}"


def test_sleeve_finger_follow_anti_clip_and_smooth_hand_track(tmp_path: Path) -> None:
    """验证 Sleeve_Finger_Follow 追手不穿胸（min_dist >= 12*sc）、零破地、零 Roll 跳变。"""
    assert resolve_brick_id("sleeve_follow").brick_id == "Sleeve_Finger_Follow"
    assert resolve_brick_id("追袖").brick_id == "Sleeve_Finger_Follow"
    assert resolve_brick_id("兰花指特写").brick_id == "Sleeve_Finger_Follow"
    assert "Sleeve_Finger_Follow" in BUILTIN_MASTER_BEZIERS

    mot = _write_guofeng_dance_vmd(tmp_path / "sleeve_test.vmd", n_frames=180)
    bones = read_vmd_bones(mot, bone_filter=FK_REQUIRED_BONES)
    skel = reconstruct_skeleton_trajectory(bones, STANDARD_TDA_RIG, start_frame=0, end_frame=179)
    spec = BRICK_CATALOG["Sleeve_Finger_Follow"]
    sc = skel["rig"].height_scale

    for mode in ("social", "ai_ref"):
        cam_arr = synthesize_brick_segment(spec, skel, 0, 180, aspect=16.0 / 9.0, target_mode=mode)
        pos, tgt, _, _, _, _ = vmd_cam_to_three_basis(cam_arr)
        dists = np.linalg.norm(pos - tgt, axis=-1)
        assert float(np.min(dists)) >= 12.0 * sc - 1e-3, f"距离过近穿胸风险: min_dist={float(np.min(dists)):.2f}"
        assert float(np.min(pos[:, 1])) > 0.5, "不得穿地"
        max_roll = float(np.max(np.abs(np.degrees(compute_true_screen_roll_rad(cam_arr)))))
        assert max_roll <= 1.8
        # 目标点逐帧位移平滑，无左右手高频跳切
        tgt_step = np.linalg.norm(np.diff(tgt, axis=0), axis=-1)
        assert float(np.max(tgt_step)) < 1.2 * sc, f"追袖目标点出现高频跳切: max_step={float(np.max(tgt_step)):.3f}"


def test_poetic_scroll_75s_long_video_multi_movement_expansion(tmp_path: Path) -> None:
    """验证 75s（2250 帧）poetic_scroll 长视频多乐章展开：>=10 镜、相邻不重复、0 硬切、零破地、Roll 合规。"""
    assert len(CAMERA_STRATEGY_PROFILES) == 5

    # 先验证全部 5 大策略在 75s (2250 帧) 下均能展开 >= 10 镜且相邻不重复
    for sid in CAMERA_STRATEGY_PROFILES:
        _, items = build_strategy_brick_items(sid, 2250, edition=0)
        bids = [it["spec"].brick_id for it in items]
        assert len(bids) >= 10, f"{sid} 75s 未充分展开: len={len(bids)}"
        for i in range(1, len(bids)):
            assert bids[i] != bids[i - 1], f"{sid} 出现相邻重复积木: {bids[i - 1]} at {i}"

    mot = _write_guofeng_dance_vmd(tmp_path / "guofeng_75s.vmd", n_frames=2250)
    for aspect, mode in (("16:9", "social"), ("9:16", "ai_ref")):
        out_vmd = tmp_path / f"poetic_75s_{mode}.vmd"
        res = compose_camera(
            mot,
            out_vmd,
            strategy="poetic_scroll",
            edition=0,
            aspect=aspect,
            target_mode=mode,
            start_frame=0,
            end_frame=2249,
        )
        assert res["ok"] is True and res["eof_ok"] is True
        shot_ids = [s["brick_id"] for s in res["shots"]]
        assert len(shot_ids) >= 10, f"75s poetic_scroll 镜数过少: {len(shot_ids)}"
        assert shot_ids[0] == "Scroll_Thirds_Lead"
        assert shot_ids[-1] == "Pullback_Wide_Outro"
        for i in range(1, len(shot_ids)):
            assert shot_ids[i] != shot_ids[i - 1], f"相邻两镜重复: {shot_ids}"
        # 确认未被错误降级成一连串 Establish_Full
        assert shot_ids.count("Establish_Full") <= 2, f"被异常降级为 Establish_Full: {shot_ids}"
        assert "Scroll_Thirds_Lead" in shot_ids
        assert "Sleeve_Finger_Follow" in shot_ids

        diag = diagnose_camera(mot, out_vmd, aspect=aspect, start_frame=0, end_frame=2249)
        assert diag["metrics"]["hard_cut_count"] == 0
        assert diag["metrics"]["floor_penetration_frames"] == 0
        assert diag["metrics"]["max_roll_deg"] <= (2.2 if mode == "ai_ref" else 11.5)
