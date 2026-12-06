"""契约 B 单测：VMD 20B `@PMX` 自描述烘焙签名、全策略 9:16/16:9 × social/ai_ref × PMX 矩阵与 16:9 NDC 数值对拍。"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from cadence_cam.composer_and_argue import compose_camera, diagnose_camera, retarget_camera
from cadence_cam.pmx_rig import STANDARD_TDA_RIG, read_pmx_rig_metrics
from cadence_cam.projection_and_shield import project_skeleton_ndc
from cadence_cam.skeleton_fk import FK_REQUIRED_BONES, reconstruct_skeleton_trajectory
from cadence_cam.strategies import CAMERA_STRATEGY_PROFILES
from cadence_cam.vmd_io import (
    VMD_CAM_MODEL_NAME,
    VMD_CAM_MODEL_NAME_PMX_BAKED,
    VmdCameraFrame,
    is_camera_vmd_rig_baked,
    read_vmd_bones,
    read_vmd_cameras,
    sample_camera_30fps,
    verify_vmd_6section_eof_bytes,
    write_camera_vmd,
)


def _quat_axis(ax: float, ay: float, az: float, angle: float) -> tuple[float, float, float, float]:
    h = 0.5 * angle
    s = math.sin(h)
    return (ax * s, ay * s, az * s, math.cos(h))


def _write_minimal_pmx(path: Path, *, name: str = "SyntheticTallPmx", scale: float = 1.08) -> Path:
    """生成最小合法 PMX 2.0（UTF-8）用于测试真实 `--pmx` 身高烘焙路径。"""
    def _txt(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<i", len(b)) + b

    chunks = [
        b"PMX ",
        struct.pack("<f", 2.0),
        bytes([8, 1, 0, 1, 1, 1, 1, 1, 1]),
        _txt(name),
        _txt(name),
        _txt(""),
        _txt(""),
        struct.pack("<iiii", 0, 0, 0, 0),
    ]
    bones = [
        ("下半身", (0.0, 11.2 * scale, 0.0)),
        ("上半身2", (0.0, 14.0 * scale, 0.0)),
        ("首", (0.0, 15.6 * scale, 0.0)),
        ("頭", (0.0, 16.5 * scale, 0.0)),
        ("両目", (0.0, 17.4 * scale, -0.5)),
        ("左ひざ", (-1.0, 5.6 * scale, 0.0)),
        ("右ひざ", (1.0, 5.6 * scale, 0.0)),
        ("左足首", (-1.0, 1.1 * scale, 0.0)),
        ("右足首", (1.0, 1.1 * scale, 0.0)),
    ]
    chunks.append(struct.pack("<i", len(bones)))
    for b_name, pos in bones:
        chunks.append(
            _txt(b_name)
            + _txt("")
            + struct.pack("<3fbiH3f", pos[0], pos[1], pos[2], -1, 0, 0, 0.0, 0.0, 0.0)
        )
    path.write_bytes(b"".join(chunks))
    return path


def _write_matrix_motion_vmd(path: Path, *, n_frames: int = 360) -> Path:
    """生成含轻度律动、转身与手臂动作的 12s@30fps 合成舞蹈动作 VMD。"""
    header = b"Vocaloid Motion Data 0002\x00".ljust(30, b"\x00")
    model = b"TestDancer".ljust(20, b"\x00")
    interp64 = bytes([20, 20, 107, 107] * 16)
    recs: list[bytes] = []

    def _add(name: str, f: int, pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0)) -> None:
        nb = name.encode("shift_jis").ljust(15, b"\x00")[:15]
        recs.append(nb + struct.pack("<I7f", f, *pos, *rot) + interp64)

    for f in range(0, n_frames + 1, 5):
        t = f / 30.0
        dy = -0.8 * abs(math.sin(t * 2.8))
        dx = 1.2 * math.sin(t * 1.4)
        yaw = 2.0 * math.pi * ((f - 150) / 70.0) if 150 <= f <= 220 else 0.0
        _add("センター", f, (dx, dy, 0.0), _quat_axis(0.0, 1.0, 0.0, yaw))
        tilt = math.radians(12.0) * math.sin(math.pi * (f - 70) / 70.0) if 70 <= f <= 140 else 0.0
        _add("上半身2", f, (0.0, 0.0, 0.0), _quat_axis(0.0, 0.0, 1.0, tilt))
        if f <= 65:
            _add("右腕", f, (0.0, 0.0, 0.0), _quat_axis(1.0, 0.0, 0.0, -1.0))
        else:
            _add("右腕", f, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
        _add("左足ＩＫ", f, (dx - 1.0 * math.sin(t * 2.8), max(0.0, 0.8 * math.sin(t * 2.8)), 0.0))
        _add("右足ＩＫ", f, (dx + 1.0 * math.cos(t * 2.8), max(0.0, 0.8 * math.cos(t * 2.8)), 0.0))

    payload = header + model + struct.pack("<I", len(recs)) + b"".join(recs) + struct.pack("<IIIII", 0, 0, 0, 0, 0)
    path.write_bytes(payload)
    return path


def test_camera_vmd_rig_baked_header_and_6section_eof(tmp_path: Path) -> None:
    """校验 write_camera_vmd rig_baked=False/True 双路径 20B Header、6 段 EOF 与 is_camera_vmd_rig_baked。"""
    assert len(VMD_CAM_MODEL_NAME) == 20
    assert len(VMD_CAM_MODEL_NAME_PMX_BAKED) == 20
    assert VMD_CAM_MODEL_NAME_PMX_BAKED.startswith("カメラ・照明".encode("shift_jis"))

    kfs = [
        VmdCameraFrame(frame=0, dist=-32.0, pos=(0.0, 13.0, 0.0), rot=(0.0, 0.0, 0.0), fov=34),
        VmdCameraFrame(frame=60, dist=-28.0, pos=(0.0, 13.5, 0.0), rot=(0.0, 0.1, 0.0), fov=32),
    ]

    p_std = tmp_path / "std.vmd"
    info_std = write_camera_vmd(kfs, p_std, rig_baked=False)
    raw_std = p_std.read_bytes()
    assert info_std["eof_ok"] is True and info_std["rig_baked"] is False
    assert raw_std[30:50] == VMD_CAM_MODEL_NAME
    assert verify_vmd_6section_eof_bytes(raw_std)[0] is True
    assert is_camera_vmd_rig_baked(p_std) is False
    assert is_camera_vmd_rig_baked(str(p_std)) is False
    assert is_camera_vmd_rig_baked(raw_std) is False

    p_baked = tmp_path / "baked.vmd"
    info_baked = write_camera_vmd(kfs, p_baked, rig_baked=True)
    raw_baked = p_baked.read_bytes()
    assert info_baked["eof_ok"] is True and info_baked["rig_baked"] is True
    assert raw_baked[30:50] == VMD_CAM_MODEL_NAME_PMX_BAKED
    assert verify_vmd_6section_eof_bytes(raw_baked)[0] is True
    assert is_camera_vmd_rig_baked(p_baked) is True
    assert is_camera_vmd_rig_baked(str(p_baked)) is True
    assert is_camera_vmd_rig_baked(raw_baked) is True
    assert is_camera_vmd_rig_baked(b"short") is False


def test_retarget_camera_propagates_rig_baked_header_and_metadata(tmp_path: Path) -> None:
    """校验 retarget_camera 无 --pmx vs 有 --pmx 正确写入 rig_baked 签名与 rig 元数据。"""
    mot = _write_matrix_motion_vmd(tmp_path / "mot.vmd", n_frames=120)
    pmx = _write_minimal_pmx(tmp_path / "tall.pmx", scale=1.10)
    src_cam = tmp_path / "src.vmd"
    write_camera_vmd(
        [
            VmdCameraFrame(frame=0, dist=-26.0, pos=(1.5, 13.0, 0.0), rot=(0.0, 0.0, 0.0), fov=32),
            VmdCameraFrame(frame=120, dist=-26.0, pos=(1.5, 13.0, 0.0), rot=(0.0, 0.0, 0.0), fov=32),
        ],
        src_cam,
    )

    out_std = tmp_path / "rt_std.vmd"
    r_std = retarget_camera(mot, src_cam, out_std, aspect="9:16")
    assert r_std["ok"] is True and r_std["rig"]["rig_baked"] is False
    assert is_camera_vmd_rig_baked(out_std) is False

    out_baked = tmp_path / "rt_baked.vmd"
    r_baked = retarget_camera(mot, src_cam, out_baked, pmx_path=pmx, aspect="9:16")
    assert r_baked["ok"] is True and r_baked["rig"]["rig_baked"] is True
    assert is_camera_vmd_rig_baked(out_baked) is True


@pytest.mark.parametrize("aspect", ("9:16", "16:9"))
@pytest.mark.parametrize("target_mode", ("social", "ai_ref"))
@pytest.mark.parametrize("use_pmx", (False, True))
@pytest.mark.parametrize("strategy_id", list(CAMERA_STRATEGY_PROFILES.keys()))
def test_compose_camera_full_aspect_mode_pmx_strategy_matrix(
    tmp_path: Path,
    aspect: str,
    target_mode: str,
    use_pmx: bool,
    strategy_id: str,
) -> None:
    """9:16 vs 16:9 × social vs ai_ref × 无/有 --pmx × 5 大策略预设全矩阵通过与签名一致性。"""
    mot = _write_matrix_motion_vmd(tmp_path / "mot.vmd", n_frames=360)
    pmx = _write_minimal_pmx(tmp_path / "model.pmx", scale=1.08) if use_pmx else None
    out_vmd = tmp_path / f"cam_{aspect.replace(':', 'x')}_{target_mode}_{int(use_pmx)}_{strategy_id}.vmd"

    res = compose_camera(
        mot,
        out_vmd,
        pmx_path=pmx,
        strategy=strategy_id,
        aspect=aspect,
        target_mode=target_mode,
        start_frame=0,
        end_frame=359,
    )
    assert res["ok"] is True and res["eof_ok"] is True
    assert res["rig"]["rig_baked"] is use_pmx
    assert is_camera_vmd_rig_baked(out_vmd) is use_pmx

    shotplan = json.loads(Path(res["shotplan_json"]).read_text(encoding="utf-8"))
    assert shotplan["rig"]["rig_baked"] is use_pmx

    diag = diagnose_camera(mot, out_vmd, pmx_path=pmx, aspect=aspect, start_frame=0, end_frame=359)
    assert diag["rig"]["rig_baked"] is use_pmx
    assert diag["metrics"]["floor_penetration_frames"] == 0
    assert diag["metrics"]["max_roll_deg"] <= (2.2 if target_mode == "ai_ref" else 11.5)


@pytest.mark.parametrize("target_mode", ("social", "ai_ref"))
@pytest.mark.parametrize("use_pmx", (False, True))
def test_16x9_intimate_fancam_first_shot_ndc_tight_headroom_and_no_waist_cut(
    tmp_path: Path,
    target_mode: str,
    use_pmx: bool,
) -> None:
    """16:9 横屏下 intimate_fancam 首镜 (Stage_Interaction_POV) 头顶留白收紧且不截腰。"""
    mot = _write_matrix_motion_vmd(tmp_path / "mot_ndc.vmd", n_frames=360)
    pmx = _write_minimal_pmx(tmp_path / "dancer.pmx", scale=1.08) if use_pmx else None
    out_vmd = tmp_path / f"fancam_16x9_{target_mode}_{int(use_pmx)}.vmd"

    res = compose_camera(
        mot,
        out_vmd,
        pmx_path=pmx,
        strategy="intimate_fancam",
        aspect="16:9",
        target_mode=target_mode,
        start_frame=0,
        end_frame=359,
    )
    assert res["ok"] is True
    shot0 = res["shots"][0]
    assert shot0["brick_id"] == "Stage_Interaction_POV"
    s0 = shot0["start_frame"]
    s1 = shot0["end_frame"]

    rig = read_pmx_rig_metrics(pmx) if pmx else STANDARD_TDA_RIG
    bones = read_vmd_bones(mot, bone_filter=FK_REQUIRED_BONES)
    skel = reconstruct_skeleton_trajectory(bones, rig, start_frame=0, end_frame=359)
    cam_s30, _ = sample_camera_30fps(read_vmd_cameras(out_vmd), 0, 359)
    ndc = project_skeleton_ndc(skel, cam_s30, aspect=16.0 / 9.0)

    # 避开首尾球面混接边缘帧，检验首镜主体区间 NDC Y 分布
    lo = s0 + 2
    hi = max(lo + 1, s1 - 12)
    head_y_med = float(np.median(ndc["head_top"][lo:hi, 1]))
    hip_y_min = float(np.min(ndc["hip"][lo:hi, 1]))
    assert 0.65 <= head_y_med <= 0.90, f"16:9 首镜 head_top NDC Y 中位数越界: {head_y_med:.3f}"
    assert hip_y_min > -0.85, f"16:9 首镜 hip NDC Y 过低有截腰风险: {hip_y_min:.3f}"


def test_16x9_tight_headroom_applies_to_stunt_and_full_body_bricks(tmp_path: Path) -> None:
    """校验 16:9 横屏上紧下松偏置作用于 full_body 与特技积木 (hand_frame/spine_dutch/whip_snap_cu)，且不覆盖显式 pitch_override。"""
    from cadence_cam.bricks import BRICK_CATALOG, synthesize_brick_segment

    mot = _write_matrix_motion_vmd(tmp_path / "mot_tight.vmd", n_frames=180)
    bones = read_vmd_bones(mot, bone_filter=FK_REQUIRED_BONES)
    skel = reconstruct_skeleton_trajectory(bones, STANDARD_TDA_RIG, start_frame=0, end_frame=179)

    for brick_id in ("Establish_Full", "Hand_Frame_Intro", "Spine_Dutch_Groove", "Whip_Orbit_Snap_CU", "Stage_Interaction_POV"):
        spec = BRICK_CATALOG[brick_id]
        cam_11 = synthesize_brick_segment(spec, skel, 0, 180, aspect=1.0, target_mode="ai_ref")
        cam_16 = synthesize_brick_segment(spec, skel, 0, 180, aspect=16.0 / 9.0, target_mode="ai_ref")
        ndc_11 = project_skeleton_ndc(skel, cam_11, aspect=1.0)
        ndc_16 = project_skeleton_ndc(skel, cam_16, aspect=16.0 / 9.0)
        # 16:9 目标点下移后，角色头顶在屏幕中更靠上（NDC Y 更高、头顶留白更紧）
        assert float(np.median(ndc_16["head_top"][10:170, 1])) > float(np.median(ndc_11["head_top"][10:170, 1]))

    # 显式 pitch_override 不被 16:9 Stage_Interaction_POV 默认 -2° 覆盖
    cam_pov_ov = synthesize_brick_segment(
        BRICK_CATALOG["Stage_Interaction_POV"],
        skel,
        0,
        60,
        aspect=16.0 / 9.0,
        target_mode="ai_ref",
        pitch_override_deg=11.0,
    )
    assert float(np.mean(cam_pov_ov[:, 4])) != 0.0
    cam_pov_def = synthesize_brick_segment(
        BRICK_CATALOG["Stage_Interaction_POV"],
        skel,
        0,
        60,
        aspect=16.0 / 9.0,
        target_mode="ai_ref",
    )
    assert abs(float(np.degrees(np.mean(cam_pov_ov[:, 4]))) - float(np.degrees(np.mean(cam_pov_def[:, 4])))) > 10.0

