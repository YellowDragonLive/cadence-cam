"""v0.2.0 电影级特技积木（4 块）与 5 大氛围策略 + 同舞多版本正交性全矩阵测试。"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from cadence_cam.bricks import BRICK_CATALOG, resolve_brick_id
from cadence_cam.cli import main as cli_main
from cadence_cam.composer_and_argue import compose_camera, diagnose_camera
from cadence_cam.projection_and_shield import compute_true_screen_roll_rad, vmd_cam_to_three_basis
from cadence_cam.strategies import CAMERA_STRATEGY_PROFILES, compose_strategy_pack, resolve_strategy_id
from cadence_cam.vmd_io import read_vmd_cameras, sample_camera_30fps


def _quat_from_axis_angle(ax: float, ay: float, az: float, angle: float) -> tuple[float, float, float, float]:
    half = 0.5 * angle
    s = math.sin(half)
    return (ax * s, ay * s, az * s, math.cos(half))


def _write_spin_and_tilt_motion_vmd(path: Path, *, n_frames: int = 450, spin_dir: float = 1.0) -> Path:
    """生成含真实前伸手势 + 下腰脊柱侧倾 + 中段 360° 转身的合成舞蹈 VMD（15s@30fps）。"""
    header = b"Vocaloid Motion Data 0002\x00".ljust(30, b"\x00")
    model = b"TestDancer".ljust(20, b"\x00")
    interp64 = bytes([20, 20, 107, 107] * 16)
    recs: list[bytes] = []

    def _add(name: str, f: int, pos: tuple[float, float, float], rot=(0.0, 0.0, 0.0, 1.0)) -> None:
        nb = name.encode("shift_jis").ljust(15, b"\x00")[:15]
        recs.append(nb + struct.pack("<I7f", f, *pos, *rot) + interp64)

    for f in range(0, n_frames + 1, 5):
        t = f / 30.0
        # 全程腿部律动
        dy = -1.6 * abs(math.sin(t * 3.2))
        dx = 1.8 * math.sin(t * 1.4)
        # 中段 f in [180, 270] 执行一次平滑 360° 转身（方向由 spin_dir 控制）
        if 180 <= f <= 270:
            u_spin = (f - 180) / 90.0
            yaw_ang = spin_dir * 2.0 * math.pi * (u_spin * u_spin * (3.0 - 2.0 * u_spin))
        else:
            yaw_ang = 0.0
        _add("センター", f, (dx, dy, 0.0), _quat_from_axis_angle(0.0, 1.0, 0.0, yaw_ang))

        # 脊柱横向侧倾（f in [80, 175] 明显下腰侧倾 ~18°）
        if 80 <= f <= 175:
            u_tilt = math.sin(math.pi * (f - 80) / 95.0)
            tilt_ang = math.radians(18.0) * u_tilt
        else:
            tilt_ang = 0.0
        _add("上半身2", f, (0.0, 0.0, 0.0), _quat_from_axis_angle(0.0, 0.0, 1.0, tilt_ang))

        # 开场 f in [0, 75] 右臂前伸向镜头
        if f <= 75:
            _add("右腕", f, (0.0, 0.0, 0.0), _quat_from_axis_angle(1.0, 0.0, 0.0, -1.15))
        else:
            _add("右腕", f, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))

        _add("左足ＩＫ", f, (dx - 1.2 * math.sin(t * 3.0), max(0.0, 1.0 * math.sin(t * 3.0)), 0.0))
        _add("右足ＩＫ", f, (dx + 1.2 * math.cos(t * 3.0), max(0.0, 1.0 * math.cos(t * 3.0)), 0.0))

    payload = header + model + struct.pack("<I", len(recs)) + b"".join(recs) + struct.pack("<IIIII", 0, 0, 0, 0, 0)
    path.write_bytes(payload)
    return path


def test_stunt_bricks_registered_and_aliases_resolve() -> None:
    assert len(BRICK_CATALOG) >= 21
    assert resolve_brick_id("手势破焦").brick_id == "Hand_Frame_Intro"
    assert resolve_brick_id("脊柱斜角").brick_id == "Spine_Dutch_Groove"
    assert resolve_brick_id("甩镜冲脸").brick_id == "Whip_Orbit_Snap_CU"
    assert resolve_brick_id("极远景硬切").brick_id == "Contrast_Extreme_Wide_Outro"
    assert BRICK_CATALOG["Contrast_Extreme_Wide_Outro"].force_hard_cut is True

    assert len(CAMERA_STRATEGY_PROFILES) == 5
    assert resolve_strategy_id("shenhe") == "cinema_shenhe"
    assert resolve_strategy_id("ai_continuous") == "intimate_fancam"
    assert resolve_strategy_id("mv_cuts") == "kpop_power_cut"
    assert resolve_strategy_id("steady") == "ensemble_stage"
    assert resolve_strategy_id("古风") == "poetic_scroll"


def test_cinema_shenhe_hard_cut_and_dutch_roll_physics(tmp_path: Path) -> None:
    """验证 cinema_shenhe 策略：脊柱斜角首尾归零、甩镜冲脸收束、尾拍极远景在 social 触发 Δ1f 硬切而 ai_ref 保持零硬切。"""
    mot = _write_spin_and_tilt_motion_vmd(tmp_path / "spin_tilt.vmd", n_frames=450)

    # 1) social 模式：保留尾拍 Δ1帧硬切 + 脊柱荷兰斜角可见
    cam_social = tmp_path / "shenhe_social.vmd"
    res_s = compose_camera(mot, cam_social, strategy="cinema_shenhe", aspect="9:16", target_mode="social", start_frame=0, end_frame=449)
    assert res_s["ok"] is True
    assert res_s["strategy"] == "cinema_shenhe"
    assert res_s["shots"][-1]["brick_id"] == "Contrast_Extreme_Wide_Outro"

    kfs_s = read_vmd_cameras(cam_social)
    cam_s30, cuts_s = sample_camera_30fps(kfs_s, 0, 449)
    outro_s0 = res_s["shots"][-1]["start_frame"]
    # 验证尾拍极远景存在精确 Δ1 帧硬切且距离显著拉远
    assert any(abs(c - outro_s0) <= 1 for c in cuts_s), f"尾拍硬切未生效: cuts={cuts_s}, outro_s0={outro_s0}"
    dist_before = abs(float(cam_s30[max(0, outro_s0 - 3), 0]))
    dist_after = abs(float(cam_s30[min(449, outro_s0 + 3), 0]))
    assert dist_after > dist_before * 1.45, f"极远景孤影未拉远: before={dist_before}, after={dist_after}"

    rolls_s = np.degrees(np.abs(compute_true_screen_roll_rad(cam_s30)))
    assert float(np.max(rolls_s)) >= 3.0, "Spine_Dutch_Groove 应产生可见荷兰斜角"
    assert float(np.max(rolls_s)) <= 11.5, "荷兰斜角不得越过舒适上限"

    # 2) ai_ref 模式：严格 0 硬切且最大 Roll <= 2.2°
    cam_ai = tmp_path / "shenhe_airef.vmd"
    res_a = compose_camera(mot, cam_ai, strategy="cinema_shenhe", aspect="9:16", target_mode="ai_ref", start_frame=0, end_frame=449)
    assert res_a["ok"] is True
    diag_ai = diagnose_camera(mot, cam_ai, aspect="9:16", start_frame=0, end_frame=449)
    assert diag_ai["metrics"]["hard_cut_count"] == 0
    assert diag_ai["metrics"]["max_roll_deg"] <= 2.2


@pytest.mark.parametrize("strategy_id", list(CAMERA_STRATEGY_PROFILES.keys()))
@pytest.mark.parametrize("target_mode", ("social", "ai_ref"))
def test_all_5_strategies_matrix_zero_clip_and_valid_eof(
    tmp_path: Path,
    strategy_id: str,
    target_mode: str,
) -> None:
    """全策略 × 双终端矩阵：零倒立、零破地、EOF 完整。"""
    mot = _write_spin_and_tilt_motion_vmd(tmp_path / f"m_{strategy_id}_{target_mode}.vmd", n_frames=420)
    out_vmd = tmp_path / f"cam_{strategy_id}_{target_mode}.vmd"
    res = compose_camera(
        mot,
        out_vmd,
        strategy=strategy_id,
        edition=0,
        aspect="9:16",
        target_mode=target_mode,
        start_frame=0,
        end_frame=419,
    )
    assert res["ok"] is True and res["eof_ok"] is True
    diag = diagnose_camera(mot, out_vmd, aspect="9:16", start_frame=0, end_frame=419)
    assert diag["metrics"]["max_roll_deg"] <= (2.2 if target_mode == "ai_ref" else 11.5)
    assert diag["metrics"]["floor_penetration_frames"] == 0
    if strategy_id in ("intimate_fancam", "poetic_scroll", "ensemble_stage"):
        assert diag["metrics"]["hard_cut_count"] == 0


def test_edition_orthogonality_and_strategy_pack_cli(tmp_path: Path, capsys) -> None:
    """验证同舞 edition=0 vs edition=1 机位象限正交分离 + compose_strategy_pack 与 strategies CLI。"""
    mot = _write_spin_and_tilt_motion_vmd(tmp_path / "same_dance.vmd", n_frames=420)
    cam_e0 = tmp_path / "e0.vmd"
    cam_e1 = tmp_path / "e1.vmd"
    compose_camera(mot, cam_e0, strategy="cinema_shenhe", edition=0, start_frame=0, end_frame=419)
    compose_camera(mot, cam_e1, strategy="cinema_shenhe", edition=1, start_frame=0, end_frame=419)

    p0, _, _, _, _, _ = vmd_cam_to_three_basis(sample_camera_30fps(read_vmd_cameras(cam_e0), 0, 419)[0])
    p1, _, _, _, _, _ = vmd_cam_to_three_basis(sample_camera_30fps(read_vmd_cameras(cam_e1), 0, 419)[0])
    mean_sep = float(np.mean(np.linalg.norm(p0 - p1, axis=-1)))
    assert mean_sep > 3.5, f"同一策略不同 edition 机位应明显正交分离: mean_sep={mean_sep:.2f}"

    # 测试一键多策略发包
    pack_dir = tmp_path / "pack3"
    pack = compose_strategy_pack(
        mot,
        pack_dir,
        strategies=("cinema_shenhe", "intimate_fancam", "kpop_power_cut"),
        aspect="9:16",
        start_frame=0,
        end_frame=419,
        render_sheets=False,
    )
    assert pack["ok"] is True and pack["count"] == 3
    assert Path(pack["manifest_json"]).is_file()
    for ed in pack["editions"]:
        assert Path(ed["out_vmd"]).is_file()

    # 测试 strategies --json 自描述命令
    code = cli_main(["strategies", "--json"])
    assert code == 0
    st_json = json.loads(capsys.readouterr().out.strip())
    assert st_json["ok"] is True
    assert st_json["strategy_count"] == 5
    assert st_json["brick_count"] >= 21


def test_review_blockers_regression_spherical_blend_non_div3_short_and_legacy_ai_ref(tmp_path: Path) -> None:
    """回归审校 4 大阻断级红线：球面弧线过渡零穿胸、n%3==2 零伪硬切、n=2 超短窗不崩、Keep_Legacy_Slice+ai_ref 限幅 Roll。"""
    from cadence_cam.vmd_io import VmdCameraFrame, write_camera_vmd

    mot = _write_spin_and_tilt_motion_vmd(tmp_path / "m_reg.vmd", n_frames=450, spin_dir=-1.0)

    # 1) poetic_scroll 默认 ed=0 在 social 与 ai_ref 下大方位角过渡零穿胸且 ai_ref Roll <= 2.2°
    for mode in ("social", "ai_ref"):
        out_p = tmp_path / f"poetic_{mode}.vmd"
        res = compose_camera(mot, out_p, strategy="poetic_scroll", edition=0, target_mode=mode, start_frame=0, end_frame=449)
        assert res["ok"] is True
        cam_s30, cuts = sample_camera_30fps(read_vmd_cameras(out_p), 0, 449)
        assert len(cuts) == 0
        min_dist = float(np.min(np.abs(cam_s30[:, 0])))
        assert min_dist >= 8.0, f"球面过渡穿胸: mode={mode}, min_dist={min_dist:.2f}"
        diag = diagnose_camera(mot, out_p, aspect="9:16", start_frame=0, end_frame=449)
        assert diag["metrics"]["max_roll_deg"] <= (2.2 if mode == "ai_ref" else 11.5)

    # 2) 非 3 倍数帧长 (n=59, n%3==2) 在 ai_ref 下全部 5 策略严格 0 伪硬切
    for sid in CAMERA_STRATEGY_PROFILES:
        out_59 = tmp_path / f"n59_{sid}.vmd"
        r59 = compose_camera(mot, out_59, strategy=sid, target_mode="ai_ref", start_frame=0, end_frame=58)
        assert r59["ok"] is True
        d59 = diagnose_camera(mot, out_59, aspect="9:16", start_frame=0, end_frame=58)
        assert d59["metrics"]["hard_cut_count"] == 0, f"{sid} 在 n=59 ai_ref 产生伪硬切"
        assert d59["metrics"]["max_roll_deg"] <= 2.2

    # 3) 超短窗 n=2 不崩溃
    out_2 = tmp_path / "n2.vmd"
    r2 = compose_camera(mot, out_2, strategy="cinema_shenhe", start_frame=0, end_frame=1)
    assert r2["ok"] is True

    # 4) Keep_Legacy_Slice 在 ai_ref 下对高 Roll 老镜头强制柔限 <= 2.2°
    bad_leg = tmp_path / "bad_leg.vmd"
    write_camera_vmd(
        [
            VmdCameraFrame(frame=0, dist=-30.0, pos=(0.0, 12.0, 0.0), rot=(0.0, 0.0, math.radians(170.0)), fov=30),
            VmdCameraFrame(frame=180, dist=-30.0, pos=(0.0, 12.0, 0.0), rot=(0.0, 0.0, math.radians(170.0)), fov=30),
        ],
        bad_leg,
    )
    out_leg = tmp_path / "leg_airef.vmd"
    rl = compose_camera(
        mot,
        out_leg,
        legacy_camera_vmd=bad_leg,
        plan_str="intro:Establish_Full | mid:Keep_Legacy_Slice | outro:Ending_Fairy_CU",
        target_mode="ai_ref",
        force_director=True,
        start_frame=0,
        end_frame=179,
    )
    assert rl["ok"] is True
    dl = diagnose_camera(mot, out_leg, aspect="9:16", start_frame=0, end_frame=179)
    assert dl["metrics"]["max_roll_deg"] <= 2.2
    assert dl["metrics"]["hard_cut_count"] == 0
