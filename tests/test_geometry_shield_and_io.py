"""核心几何与二进制 IO 守卫：VMD 6 段 EOF、PMX 真实身高、ZXY 正逆投影闭环与三级防穿帮护盾。"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from cadence_cam.pmx_rig import STANDARD_TDA_RIG, read_pmx_rig_metrics
from cadence_cam.projection_and_shield import (
    apply_collision_and_floor_shield,
    three_pose_to_vmd_cam,
    vmd_cam_to_three_basis,
)
from cadence_cam.skeleton_fk import reconstruct_skeleton_trajectory
from cadence_cam.vmd_io import (
    CAM_INTERP_SNAP_IN,
    VmdBoneFrame,
    VmdCameraFrame,
    evaluate_vmd_bezier,
    read_vmd_cameras,
    sample_camera_30fps,
    verify_vmd_6section_eof_bytes,
    write_camera_vmd,
)


def test_camera_vmd_roundtrip_sorted_and_6section_eof(tmp_path: Path) -> None:
    """验证写出标准 6 段 VMD（カメラ・照明头）且自动帧号排序去重与硬切保留。"""
    out = tmp_path / "cam.vmd"
    kfs = [
        VmdCameraFrame(frame=120, dist=-30.0, pos=(1.0, 12.0, 0.0), rot=(0.1, 0.2, 0.0), fov=34, interp24=CAM_INTERP_SNAP_IN),
        VmdCameraFrame(frame=100, dist=-42.0, pos=(0.0, 11.0, 0.0), rot=(0.0, 0.0, 0.0), fov=30),
        VmdCameraFrame(frame=121, dist=-16.0, pos=(0.0, 16.0, 0.0), rot=(0.0, 0.0, 0.0), fov=28),
    ]
    info = write_camera_vmd(kfs, out)
    assert info["eof_ok"] is True and info["cameras"] == 3
    ok, stats = verify_vmd_6section_eof_bytes(out.read_bytes())
    assert ok is True and stats["cameras"] == 3

    loaded = read_vmd_cameras(out)
    assert [c.frame for c in loaded] == [100, 120, 121]
    assert loaded[1].fov == 34 and loaded[1].interp24 == CAM_INTERP_SNAP_IN

    s30, cuts = sample_camera_30fps(loaded, 100, 125)
    assert s30.shape == (26, 8) and cuts == [21]
    assert abs(s30[21, 0] - (-16.0)) < 1e-4  # 硬切后立即跳到新距离


def test_vmd_bezier_endpoints_and_monotonicity() -> None:
    assert evaluate_vmd_bezier(12, 118, 86, 127, 0.0) == 0.0
    assert evaluate_vmd_bezier(12, 118, 86, 127, 1.0) == 1.0
    vals = [evaluate_vmd_bezier(12, 118, 86, 127, t) for t in np.linspace(0.0, 1.0, 11)]
    assert all(vals[i] <= vals[i + 1] + 1e-6 for i in range(len(vals) - 1))


def test_three_vmd_camera_inverse_roundtrip() -> None:
    """验证 Three.js <-> VMD 正逆分解覆盖正面/侧颜/后背 360° 全方位，且 cam_y 永不 180° 倒立。"""
    from cadence_cam.projection_and_shield import compute_true_screen_roll_rad

    cam_pos = np.array([
        [0.0, 12.0, -40.0],    # 正面
        [25.0, 10.0, -5.0],    # 侧颜 78°
        [12.0, 14.0, +28.0],   # 后背 155° (Back_Turn_Reveal!)
        [-14.0, 22.0, +18.0],  # 侧后高位
    ])
    tgt_pos = np.array([
        [0.0, 11.0, 0.0],
        [0.0, 11.0, 0.0],
        [0.0, 12.0, 0.0],
        [-2.0, 15.0, -1.0],
    ])
    fovs = np.array([32.0, 26.0, 30.0, 28.0])
    rolls = np.array([0.0, 0.0, 0.0, -0.12])

    vmd = three_pose_to_vmd_cam(cam_pos, tgt_pos, fov_deg=fovs, roll_rad=rolls)
    c2, t2, fwd2, _, cam_y2, f2 = vmd_cam_to_three_basis(vmd)
    assert float(np.max(np.abs(c2 - cam_pos))) < 1e-4
    assert float(np.max(np.abs(t2 - tgt_pos))) < 1e-4
    assert float(np.max(np.abs(f2 - fovs))) < 1e-5
    # 后背与侧颜视角必须严格正立（cam_y.y > 0.90）且真实滚转角误差 < 1e-4
    assert float(np.min(cam_y2[:, 1])) > 0.90
    true_r = compute_true_screen_roll_rad(vmd)
    assert float(np.max(np.abs(true_r - rolls))) < 1e-4


def test_collision_capsule_and_floor_shield() -> None:
    """验证三级护盾：强行把相机塞进角色头部和地板下，护盾必须全部推出至安全外侧。"""
    n = 40
    bones = {"センター": [VmdBoneFrame(frame=0, pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0))]}
    skel = reconstruct_skeleton_trajectory(bones, STANDARD_TDA_RIG, start_frame=0, end_frame=n - 1)

    # 故意构造前半段插进脑袋 (dist=0.5 @ face)、后半段穿进地板 (y=-3.0)
    cam_pos = np.zeros((n, 3), dtype=np.float64)
    tgt_pos = np.zeros((n, 3), dtype=np.float64)
    tgt_pos[:, 1] = 11.0
    cam_pos[:20] = np.array([0.0, 17.0, -0.6])  # 撞脸
    cam_pos[20:] = np.array([0.0, -3.5, -24.0])  # 穿地板
    bad_vmd = three_pose_to_vmd_cam(cam_pos, tgt_pos, fov_deg=34.0)

    safe_vmd, stats = apply_collision_and_floor_shield(bad_vmd, skel, hard_cuts=[20])
    safe_pos, _, _, _, _, _ = vmd_cam_to_three_basis(safe_vmd)
    assert stats["capsule_push_frames"] >= 15
    assert stats["floor_clamp_frames"] >= 15
    assert float(np.min(safe_pos[:, 1])) >= 0.80  # 严守地板气垫不穿底


def test_pmx_real_height_chika_vs_astra_if_present() -> None:
    """若本机存在姊妹仓千夏与耀嘉音 PMX，实测真实骨骼身高差异（萝莉 < 御姐）。"""
    chika = Path(__file__).resolve().parents[2] / "vmd_studio_repo" / "data" / "models" / "Chika" / "Chika.pmx"
    astra = Path(__file__).resolve().parents[2] / "vmd_studio_repo" / "data" / "models" / "AstraCrystal" / "AstraCrystal.pmx"
    if chika.is_file() and astra.is_file():
        r_c = read_pmx_rig_metrics(chika)
        r_a = read_pmx_rig_metrics(astra)
        assert 12.0 < r_c.total_height < r_a.total_height < 26.0
        assert r_c.eye_y < r_a.eye_y
