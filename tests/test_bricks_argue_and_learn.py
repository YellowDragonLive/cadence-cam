"""积木编排、DP Argue 摄影师反驳、竖屏 Retargeting 与 0.3s 纯 CPU 线框接触表测试。"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from cadence_cam.bricks import BRICK_CATALOG, resolve_brick_id
from cadence_cam.cli import main as cli_main
from cadence_cam.composer_and_argue import compose_camera, diagnose_camera, retarget_camera
from cadence_cam.vmd_io import VmdBoneFrame, VmdCameraFrame, write_camera_vmd
from cadence_cam.viewfinder_sheet import render_viewfinder_sheet


def _write_synthetic_motion_vmd(path: Path, *, active_legs: bool = True, n_frames: int = 360) -> Path:
    """写出测试用标准 6 段动作 VMD（可控腿部活跃或站桩手势）。"""
    import struct

    header = b"Vocaloid Motion Data 0002\x00".ljust(30, b"\x00")
    model = b"TestModel".ljust(20, b"\x00")
    interp64 = bytes([20, 20, 107, 107] * 16)
    recs: list[bytes] = []

    def _add(name: str, f: int, pos: tuple[float, float, float], rot=(0.0, 0.0, 0.0, 1.0)) -> None:
        nb = name.encode("shift_jis").ljust(15, b"\x00")[:15]
        recs.append(nb + struct.pack("<I7f", f, *pos, *rot) + interp64)

    for f in range(0, n_frames + 1, 6):
        t = f / 30.0
        if active_legs:
            dy = -2.2 * abs(math.sin(t * 4.5))
            dx = 2.5 * math.sin(t * 2.0)
            _add("センター", f, (dx, dy, 0.0))
            _add("左足ＩＫ", f, (dx - 1.5 * math.sin(t * 4.0), max(0.0, 1.4 * math.sin(t * 4.0)), 0.0))
            _add("右足ＩＫ", f, (dx + 1.5 * math.cos(t * 4.0), max(0.0, 1.4 * math.cos(t * 4.0)), 0.0))
        else:
            # 纯站桩不动双腿，仅双手做轻微动作
            _add("センター", f, (0.0, 0.0, 0.0))
            _add("左腕", f, (0.0, 0.0, 0.0), (0.0, 0.0, 0.35 * math.sin(t * 3.0), math.cos(0.35 * math.sin(t * 3.0))))

    payload = header + model + struct.pack("<I", len(recs)) + b"".join(recs) + struct.pack("<IIIII", 0, 0, 0, 0, 0)
    path.write_bytes(payload)
    return path


def test_16_bricks_catalog_and_aliases() -> None:
    assert len(BRICK_CATALOG) >= 17
    assert resolve_brick_id("大腿发力").brick_id == "Low_Power"
    assert resolve_brick_id("pov").brick_id == "Stage_Interaction_POV"
    assert resolve_brick_id("子弹时间").brick_id == "Bullet_Time_Orbit"
    assert resolve_brick_id("脸部特写").brick_id == "Ending_Fairy_CU"
    assert resolve_brick_id("远景留白").brick_id == "Pullback_Wide_Outro"


def test_compose_with_director_bricks_and_viewfinder_sheet(tmp_path: Path) -> None:
    """验证导演搭积木（全身 -> 大腿仰拍 -> 男友视角 -> 脸部特写）+ 0.3s 线框 PNG 生成。"""
    mot = _write_synthetic_motion_vmd(tmp_path / "active.vmd", active_legs=True, n_frames=360)
    out_cam = tmp_path / "bricks.vmd"
    res = compose_camera(
        mot,
        out_cam,
        plan_str="intro:Establish_Full | mid:Low_Power | late:Stage_Interaction_POV | outro:Ending_Fairy_CU",
        aspect="9:16",
        target_mode="social",
        start_frame=30,
        end_frame=359,
    )
    assert res["ok"] is True and res["verdict"] == "approved" and res["eof_ok"] is True
    assert res["window"]["start_frame"] == 30 and res["window"]["end_frame"] == 359
    assert [s["brick_id"] for s in res["shots"]] == [
        "Establish_Full", "Low_Power", "Stage_Interaction_POV", "Ending_Fairy_CU"
    ]

    sh = render_viewfinder_sheet(mot, out_cam, tmp_path / "sheet.png", aspect="9:16", start_frame=30, end_frame=359)
    png = Path(sh["sheet_path"]).read_bytes()
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and len(png) > 5000


def test_dp_argue_rejects_stationary_leg_shot_and_allows_force(tmp_path: Path) -> None:
    """验证合格摄影师会 Argue 导演：纯站桩动作硬要 Low_Power 大腿仰拍触发 dp_argue，传 --force-director 可强行出片。"""
    mot = _write_synthetic_motion_vmd(tmp_path / "static_legs.vmd", active_legs=False, n_frames=300)
    out_cam = tmp_path / "argued.vmd"

    r1 = compose_camera(mot, out_cam, plan_str="intro:Establish_Full | mid:Low_Power | outro:Ending_Fairy_CU")
    assert r1["ok"] is False and r1["verdict"] == "dp_argue"
    assert any(o["code"] == "KINETIC_MISMATCH" for o in r1["objections"])
    assert len(r1["counter_proposals"]) == 2

    r2 = compose_camera(
        mot, out_cam, plan_str="intro:Establish_Full | mid:Low_Power | outro:Ending_Fairy_CU", force_director=True,
    )
    assert r2["ok"] is True and r2["verdict"] == "forced_director" and Path(r2["out_vmd"]).is_file()


def test_retarget_eliminates_180_roll_and_cli_json_error(tmp_path: Path, capsys) -> None:
    """验证竖屏 Retargeting 压制 180° 倒立滚转，以及 CLI 非法参数返回结构化 JSON 信封。"""
    mot = _write_synthetic_motion_vmd(tmp_path / "mot.vmd", active_legs=True, n_frames=180)
    bad_cam = tmp_path / "bad_roll.vmd"
    write_camera_vmd(
        [
            VmdCameraFrame(frame=0, dist=-30.0, pos=(14.0, 11.0, 0.0), rot=(0.0, 0.0, math.radians(175.0)), fov=30),
            VmdCameraFrame(frame=180, dist=-30.0, pos=(14.0, 11.0, 0.0), rot=(0.0, 0.0, math.radians(175.0)), fov=30),
        ],
        bad_cam,
    )
    d0 = diagnose_camera(mot, bad_cam, aspect="9:16")
    assert d0["metrics"]["max_roll_deg"] > 170.0

    fixed = tmp_path / "fixed_9x16.vmd"
    rt = retarget_camera(mot, bad_cam, fixed, aspect="9:16", target_mode="social")
    assert rt["after_metrics"]["max_roll_deg"] <= 10.5
    assert rt["after_metrics"]["torso_oob_rate"] < d0["metrics"]["torso_oob_rate"]

    code = cli_main(["compose", "--unknown-flag", "--json"])
    assert code == 2
    err_data = json.loads(capsys.readouterr().out.strip())
    assert err_data["ok"] is False and err_data["error_type"] == "ArgumentError"


def test_regression_review_blockers(tmp_path: Path) -> None:
    """回归审校红线 #3/#4/#5：空切片拦截、显式时间缝隙补齐、DP Argue 提案非空与 learn 缺目录报错。"""
    import pytest
    from cadence_cam.motion_graph_bank import learn_human_camera_corpus

    mot = _write_synthetic_motion_vmd(tmp_path / "m.vmd", active_legs=False, n_frames=180)

    # 1) learn 缺失目录必须抛 FileNotFoundError，绝不覆写先验库
    with pytest.raises(FileNotFoundError):
        learn_human_camera_corpus(tmp_path / "nonexistent_dir", tmp_path / "bank.npz")

    # 2) 过密 5 块积木进 60 帧 -> DP Argue 返回非空双提案
    r_short = compose_camera(
        mot, tmp_path / "short.vmd",
        plan_str="a:full | b:cowboy | c:pov | d:bust | e:closeup",
        start_frame=0, end_frame=59,
    )
    assert r_short["verdict"] == "dp_argue"
    assert all(bool(p["plan"].strip()) for p in r_short["counter_proposals"])

    # 3) 显式秒数带缝隙自动补齐，零全零坏帧
    r_gap = compose_camera(
        mot, tmp_path / "gap.vmd",
        plan_str="0-2:Establish_Full | 4-6:Ending_Fairy_CU",
        start_frame=0, end_frame=179, force_director=True,
    )
    assert r_gap["ok"] is True and len(r_gap["shots"]) == 3


def test_unoccluded_face_yaw_avoids_raised_arm_occlusion() -> None:
    """当角色高举手臂挡在正前方视线时，3D 视线圆锥求解器应自动偏转绕开手臂且保持正对脸部。"""
    import numpy as np
    from cadence_cam.bricks import _dist_segment_to_ray_3d, _solve_unoccluded_face_yaw_deg
    from cadence_cam.pmx_rig import STANDARD_TDA_RIG

    n = 30
    skel = {
        "rig": STANDARD_TDA_RIG,
        "face": np.tile([0.0, 16.0, 0.0], (n, 1)),
        "head_top": np.tile([0.0, 17.3, 0.0], (n, 1)),
        "head_forward": np.tile([0.0, 0.0, -1.0], (n, 1)),
        "body_forward": np.tile([0.0, 0.0, -1.0], (n, 1)),
        # 右臂正好高举在正前方 -Z 视线处挡脸
        "r_sh": np.tile([0.5, 14.2, -1.2], (n, 1)),
        "r_elbow": np.tile([0.1, 15.6, -2.8], (n, 1)),
        "r_hand": np.tile([-0.1, 16.8, -3.5], (n, 1)),
        "l_sh": np.tile([-1.5, 13.5, 0.2], (n, 1)),
        "l_elbow": np.tile([-2.2, 11.0, 0.4], (n, 1)),
        "l_hand": np.tile([-2.5, 9.0, 0.5], (n, 1)),
    }
    yaw = _solve_unoccluded_face_yaw_deg(skel, 0, n, 0.0)
    assert abs(yaw) >= 20.0
    rad = math.radians(yaw)
    to_cam = np.array([math.sin(rad), 0.0, -math.cos(rad)])
    face3 = np.array([0.0, 16.0, 0.0])
    d_arm = _dist_segment_to_ray_3d(
        np.array([-0.1, 15.6, -2.8]),
        np.array([0.1, 16.8, -3.5]),
        face3,
        to_cam,
    )
    assert d_arm >= 1.2

