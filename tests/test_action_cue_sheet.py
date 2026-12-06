"""[DIR-CAM-01] 彩排场记单协议 (`cadence_cues.v1`)、动作-镜头智能换位与下肢大招禁切腿护栏测试。"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from cadence_cam.bricks import BRICK_CATALOG, _focus_bounds_three
from cadence_cam.composer_and_argue import compose_camera, diagnose_camera
from cadence_cam.cue_sheet import load_external_cues, reconcile_shots_with_cues, scan_rehearsal_cues
from cadence_cam.projection_and_shield import project_skeleton_ndc
from cadence_cam.skeleton_fk import FK_REQUIRED_BONES, reconstruct_skeleton_trajectory
from cadence_cam.vmd_io import read_vmd_bones, read_vmd_cameras, sample_camera_30fps

ADIOS_VMD = Path(r"X:\ai_tool\vmd_studio_repo\data\renders\kpop_9x16_blind_adios\adios_9x16_seed42.vmd")


def _quat_axis(ax: float, ay: float, az: float, angle: float) -> tuple[float, float, float, float]:
    h = 0.5 * angle
    s = math.sin(h)
    return (ax * s, ay * s, az * s, math.cos(h))


def _write_hand_then_kick_vmd(path: Path, *, n_frames: int = 450) -> Path:
    """合成 15s 动作：前半 (f90..215) 站桩高频手势杀，后半 (f235..345) 齐腰高踢腿 (foot_y=10.0)。"""
    header = b"Vocaloid Motion Data 0002\x00".ljust(30, b"\x00")
    model = b"CueTestDancer".ljust(20, b"\x00")
    interp64 = bytes([20, 20, 107, 107] * 16)
    recs: list[bytes] = []

    def _add(name: str, f: int, pos: tuple[float, float, float], rot=(0.0, 0.0, 0.0, 1.0)) -> None:
        nb = name.encode("shift_jis").ljust(15, b"\x00")[:15]
        recs.append(nb + struct.pack("<I7f", f, *pos, *rot) + interp64)

    for f in range(0, n_frames + 1, 3):
        t = f / 30.0
        _add("センター", f, (0.0, 0.0, 0.0))

        # 前半站桩高频手势（双手靠近脸胸快速挥动）
        if 90 <= f <= 215:
            ang = -1.25 + 0.55 * math.sin(t * 9.0)
            elb = -1.15 + 0.45 * math.cos(t * 9.0)
            _add("左腕", f, (0.0, 0.0, 0.0), _quat_axis(1.0, 0.0, 0.0, ang))
            _add("右腕", f, (0.0, 0.0, 0.0), _quat_axis(1.0, 0.0, 0.0, ang))
            _add("左ひじ", f, (0.0, 0.0, 0.0), _quat_axis(0.0, 1.0, 0.0, elb))
            _add("右ひじ", f, (0.0, 0.0, 0.0), _quat_axis(0.0, 1.0, 0.0, -elb))
        else:
            _add("左腕", f, (0.0, 0.0, 0.0))
            _add("右腕", f, (0.0, 0.0, 0.0))
            _add("左ひじ", f, (0.0, 0.0, 0.0))
            _add("右ひじ", f, (0.0, 0.0, 0.0))

        # 后半齐腰高踢腿（右脚抬升至 y = 10.0）
        if 235 <= f <= 345:
            u = math.sin(math.pi * (f - 235) / 110.0)
            kick_y = 10.0 * max(0.0, u)
            _add("左足ＩＫ", f, (0.0, 0.0, 0.0))
            _add("右足ＩＫ", f, (0.5, kick_y, -3.5 * max(0.0, u)))
        else:
            _add("左足ＩＫ", f, (0.0, 0.0, 0.0))
            _add("右足ＩＫ", f, (0.0, 0.0, 0.0))

    payload = header + model + struct.pack("<I", len(recs)) + b"".join(recs) + struct.pack("<IIIII", 0, 0, 0, 0, 0)
    path.write_bytes(payload)
    return path


def _brick_at_frame(shots: list[dict], frame: int) -> str:
    for s in shots:
        if s["start_frame"] <= frame <= s["end_frame"]:
            return str(s["brick_id"])
    raise AssertionError(f"帧 {frame} 未落入任何镜头区间: {shots}")


def test_kpop_power_cut_swaps_hand_and_high_kick_and_low_power_frames_full_legs(tmp_path: Path) -> None:
    """验证前半站桩手势 + 后半齐腰高踢腿：kpop_power_cut 智能换位、intimate_fancam 绝不切腿、Low_Power 自适应包全腿。"""
    mot = _write_hand_then_kick_vmd(tmp_path / "hand_kick.vmd", n_frames=450)
    bones = read_vmd_bones(mot, bone_filter=FK_REQUIRED_BONES)
    skel = reconstruct_skeleton_trajectory(bones, start_frame=0, end_frame=449)
    kin = skel["kinetics"]

    assert "foot_lift_max" in kin and "both_feet_air" in kin and "hip_drop_ratio" in kin
    assert float(np.max(kin["foot_lift_max"][235:345])) >= 9.5
    assert float(np.mean(kin["leg_power"][245:335])) > float(np.mean(kin["leg_power"][100:200])) * 2.0

    # 1) Low_Power (thigh_hip) 在高踢腿区间自动下探包全腿（含鞋底）
    tgt_kick, span_kick, _ = _focus_bounds_three(skel, "thigh_hip", 240, 340)
    tgt_flat, span_flat, _ = _focus_bounds_three(skel, "thigh_hip", 100, 200)
    bot_kick = float(np.min(tgt_kick[:, 1] - 0.5 * span_kick))
    bot_flat = float(np.min(tgt_flat[:, 1] - 0.5 * span_flat))
    assert bot_kick <= 0.0, f"高踢腿时 Low_Power 应下探至地面以下包全腿: bot_kick={bot_kick}"
    assert bot_kick < bot_flat - 1.5

    # 2) kpop_power_cut：前半手势段配给 Killing_Bust_Push，后半高踢腿段配给 Low_Power
    cam_kpop = tmp_path / "kpop.vmd"
    res_kpop = compose_camera(mot, cam_kpop, strategy="kpop_power_cut", aspect="9:16", target_mode="social", start_frame=0, end_frame=449)
    assert res_kpop["ok"] is True
    assert _brick_at_frame(res_kpop["shots"], 150) == "Killing_Bust_Push"
    assert _brick_at_frame(res_kpop["shots"], 290) == "Low_Power"

    # 3) intimate_fancam：平滑策略遇到高踢腿绝不切腿（升级为 Establish_Full）
    cam_fan = tmp_path / "fancam.vmd"
    res_fan = compose_camera(mot, cam_fan, strategy="intimate_fancam", aspect="9:16", target_mode="social", start_frame=0, end_frame=449)
    assert res_fan["ok"] is True
    for f in range(250, 330, 10):
        bid = _brick_at_frame(res_fan["shots"], f)
        assert BRICK_CATALOG[bid].focus in ("full_body", "footwork", "thigh_hip"), f"f={f} 被切腿: {bid}"


def test_dp_argue_rejects_cropping_lower_body_stunt(tmp_path: Path) -> None:
    """显式 --plan 用胸脸近景拍齐腰高踢腿 -> director_mode=negotiate 返回 dp_argue 且含 LOWER_BODY_STUNT_CROPPED。"""
    mot = _write_hand_then_kick_vmd(tmp_path / "hand_kick_argue.vmd", n_frames=450)
    out_cam = tmp_path / "argue.vmd"
    res = compose_camera(
        mot,
        out_cam,
        plan_str="0-5:Establish_Full | 5-12:Killing_Bust_Push | 12-15:Ending_Fairy_CU",
        director_mode="negotiate",
        start_frame=0,
        end_frame=449,
    )
    assert res["ok"] is False and res["verdict"] == "dp_argue"
    codes = [o["code"] for o in res["objections"]]
    assert "LOWER_BODY_STUNT_CROPPED" in codes
    assert any("Low_Power" in p["plan"] for p in res["counter_proposals"])


def test_external_cadence_cues_v1_alignment(tmp_path: Path) -> None:
    """验证外部 cadence_cues.v1 JSON（换句帧 + 谢幕窗 + 外部标注）正确解析、对齐并写入 shotplan。"""
    mot = _write_hand_then_kick_vmd(tmp_path / "cue_align.vmd", n_frames=450)
    cues_json = tmp_path / "cues.json"
    cues_json.write_text(
        json.dumps({
            "schema": "cadence_cues.v1",
            "delivery_profile": "douyin_9x16",
            "beats_sec": [i * 0.5 for i in range(1, 30)],
            "downbeats_sec": [i * 2.0 for i in range(1, 8)],
            "phrase_cuts_frames": [95, 185, 275],
            "curtain_call_window_frames": [390, 449],
            "action_cues": [],
        }),
        encoding="utf-8",
    )
    parsed = load_external_cues(cues_json, sf=0, n=450)
    assert parsed["delivery_profile"] == "douyin_9x16"
    assert parsed["phrase_cuts_frames"] == [95, 185, 275]
    assert parsed["curtain_call_window_frames"] == [390, 449]

    out_cam = tmp_path / "aligned.vmd"
    res = compose_camera(
        mot,
        out_cam,
        strategy="kpop_power_cut",
        beats_json=cues_json,
        aspect="9:16",
        start_frame=0,
        end_frame=449,
    )
    assert res["ok"] is True
    assert res["shots"][-1]["start_frame"] == 390
    sp = json.loads(Path(res["shotplan_json"]).read_text(encoding="utf-8"))
    assert sp["reconcile_stats"]["curtain_aligned"] is True
    assert isinstance(sp["action_cues"], list) and len(sp["action_cues"]) >= 1


def test_stunt_split_hard_cut_for_long_segment_with_late_kick(tmp_path: Path) -> None:
    """单段较长近景前半是干净上肢动作、后半突然出现高踢腿时，硬切模式自动拆分为近景 + Low_Power。"""
    mot = _write_hand_then_kick_vmd(tmp_path / "split_test.vmd", n_frames=450)
    bones = read_vmd_bones(mot, bone_filter=FK_REQUIRED_BONES)
    skel = reconstruct_skeleton_trajectory(bones, start_frame=0, end_frame=449)
    cues = scan_rehearsal_cues(skel)

    allocated = [
        {"slot": "mid", "spec": BRICK_CATALOG["Killing_Bust_Push"], "raw": "Killing_Bust_Push", "pitch_override": None, "s0": 90, "s1": 360},
    ]
    res_alloc, stats = reconcile_shots_with_cues(
        allocated, skel, cues, beats_f=[210, 225, 240], downbeats_f=[220], cut_style="hard", target_mode="social",
    )
    assert stats["stunt_splits"] == 1
    assert len(res_alloc) == 2
    assert res_alloc[0]["spec"].brick_id == "Killing_Bust_Push"
    assert res_alloc[1]["spec"].brick_id == "Low_Power"
    assert res_alloc[0]["s1"] == res_alloc[1]["s0"]


@pytest.mark.skipif(not ADIOS_VMD.is_file(), reason="本机无 adios_9x16_seed42.vmd 样本，跳过实舞回归")
def test_adios_9x16_seed42_high_kick_full_legs_regression(tmp_path: Path) -> None:
    """真实舞步回归：adios_9x16_seed42.vmd 在 f360~f420 踢腿区 100% 分配至全腿可见镜头且零破地零切头。"""
    out_cam = tmp_path / "adios_kpop.vmd"
    res = compose_camera(ADIOS_VMD, out_cam, strategy="kpop_power_cut", aspect="9:16", target_mode="social")
    assert res["ok"] is True

    # f360~f420（12~14s 踢腿区）100% 分配至全腿可见镜头
    for f in range(360, 421):
        bid = _brick_at_frame(res["shots"], f)
        assert BRICK_CATALOG[bid].focus in ("full_body", "footwork", "thigh_hip"), f"f={f} 未分配全腿镜头: {bid}"

    diag = diagnose_camera(ADIOS_VMD, out_cam, aspect="9:16")
    assert diag["metrics"]["floor_penetration_frames"] == 0
    assert diag["metrics"]["torso_oob_rate"] == 0.0

    # 精确检验全片零切头（head_top NDC y <= 1.02 且 |x| <= 1.02）
    bones = read_vmd_bones(ADIOS_VMD, bone_filter=FK_REQUIRED_BONES)
    sf, ef = res["window"]["start_frame"], res["window"]["end_frame"]
    skel = reconstruct_skeleton_trajectory(bones, start_frame=sf, end_frame=ef)
    cam_s30, _ = sample_camera_30fps(read_vmd_cameras(out_cam), sf, ef)
    ndc = project_skeleton_ndc(skel, cam_s30, aspect=9.0 / 16.0)
    ht = ndc["head_top"]
    head_cut_frames = int(np.sum((ht[:, 2] <= 0.1) | (ht[:, 1] > 1.02) | (np.abs(ht[:, 0]) > 1.02)))
    assert head_cut_frames == 0, f"检测到切头帧: {head_cut_frames}"
