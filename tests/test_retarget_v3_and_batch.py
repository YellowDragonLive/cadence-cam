"""v0.3.0 自动化测试：纯 FK 腿骨回退、Smart Reframe v3.2、8 预设映射与 batch_retarget_corpus。"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np

import cadence_cam
from cadence_cam import batch_retarget_corpus, resolve_strategy_id, retarget_camera
from cadence_cam.cli import main as cli_main
from cadence_cam.pmx_rig import STANDARD_TDA_RIG
from cadence_cam.projection_and_shield import compute_true_screen_roll_rad, vmd_cam_to_three_basis
from cadence_cam.skeleton_fk import FK_REQUIRED_BONES, reconstruct_skeleton_trajectory
from cadence_cam.vmd_io import (
    VmdCameraFrame,
    read_vmd_bones,
    read_vmd_cameras,
    sample_camera_30fps,
    write_camera_vmd,
)


def _quat_axis(ax: float, ay: float, az: float, angle: float) -> tuple[float, float, float, float]:
    h = 0.5 * angle
    s = math.sin(h)
    return (ax * s, ay * s, az * s, math.cos(h))


def _write_motion_vmd(path: Path, *, fk_legs_only: bool = False, n_frames: int = 120) -> Path:
    """生成测试动作 VMD：可切换纯 FK 腿骨模式（无足 IK）或标准 IK 模式。"""
    header = b"Vocaloid Motion Data 0002\x00".ljust(30, b"\x00")
    model = b"TestDancer".ljust(20, b"\x00")
    interp64 = bytes([20, 20, 107, 107] * 16)
    recs: list[bytes] = []

    def _add(name: str, f: int, pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0)) -> None:
        nb = name.encode("shift_jis").ljust(15, b"\x00")[:15]
        recs.append(nb + struct.pack("<I7f", f, *pos, *rot) + interp64)

    for f in range(0, n_frames + 1, 6):
        t = f / 30.0
        _add("センター", f, (0.5 * math.sin(t * 2.0), -0.3 * abs(math.sin(t * 2.0)), 0.0))
        if fk_legs_only:
            # 仅写纯 FK 腿骨（左足/左ひざ/右足/右ひざ），完全不写足 IK
            _add("左足", f, (0.0, 0.0, 0.0), _quat_axis(1.0, 0.0, 0.0, 0.65 * math.sin(t * 3.0)))
            _add("左ひざ", f, (0.0, 0.0, 0.0), _quat_axis(1.0, 0.0, 0.0, -0.55 * abs(math.sin(t * 3.0))))
            _add("右足", f, (0.0, 0.0, 0.0), _quat_axis(1.0, 0.0, 0.0, -0.65 * math.sin(t * 3.0)))
            _add("右ひざ", f, (0.0, 0.0, 0.0), _quat_axis(1.0, 0.0, 0.0, -0.45 * abs(math.cos(t * 3.0))))
        else:
            _add("左足ＩＫ", f, (-0.8, max(0.0, 0.6 * math.sin(t * 3.0)), 0.0))
            _add("右足ＩＫ", f, (0.8, max(0.0, 0.6 * math.cos(t * 3.0)), 0.0))

    blob = header + model + struct.pack("<I", len(recs)) + b"".join(recs) + struct.pack("<IIIII", 0, 0, 0, 0, 0)
    path.write_bytes(blob)
    return path


def test_version_exports_and_8_workbench_strategy_aliases() -> None:
    assert cadence_cam.__version__ == "0.3.0"
    assert callable(batch_retarget_corpus)

    # 5 规范策略 ID
    for sid in ("cinema_shenhe", "intimate_fancam", "kpop_power_cut", "poetic_scroll", "ensemble_stage"):
        assert resolve_strategy_id(sid) == sid

    # 工作台全部 8 预设枚举映射
    assert resolve_strategy_id("auto") == "auto"
    assert resolve_strategy_id("steady") == "poetic_scroll"
    assert resolve_strategy_id("tiktok") == "intimate_fancam"
    assert resolve_strategy_id("medium") == "ensemble_stage"
    assert resolve_strategy_id("ai_continuous") == "intimate_fancam"
    assert resolve_strategy_id("mv_cuts") == "kpop_power_cut"


def test_pure_fk_leg_fallback_reconstructs_moving_knees_and_feet(tmp_path: Path) -> None:
    """纯 FK 腿骨动作（无 左足ＩＫ/右足ＩＫ，有 左足/左ひざ）能正确重建动态移动的 l_knee/l_foot。"""
    for b in ("下半身", "左足", "右足", "左ひざ", "右ひざ", "左足首", "右足首"):
        assert b in FK_REQUIRED_BONES

    mot_p = _write_motion_vmd(tmp_path / "fk_legs.vmd", fk_legs_only=True, n_frames=120)
    bones = read_vmd_bones(mot_p, bone_filter=FK_REQUIRED_BONES)
    assert len(bones.get("左足ＩＫ", [])) == 0
    assert len(bones.get("左足", [])) > 1

    skel = reconstruct_skeleton_trajectory(bones, STANDARD_TDA_RIG, start_frame=0, end_frame=120)
    l_knee_span_z = float(np.ptp(skel["l_knee"][:, 2]))
    l_foot_span_z = float(np.ptp(skel["l_foot"][:, 2]))
    r_foot_span_z = float(np.ptp(skel["r_foot"][:, 2]))
    assert l_knee_span_z > 2.0, f"纯 FK 膝盖 Z 轴摆幅过小: {l_knee_span_z:.3f}"
    assert l_foot_span_z > 4.0, f"纯 FK 左脚 Z 轴摆幅过小: {l_foot_span_z:.3f}"
    assert r_foot_span_z > 4.0, f"纯 FK 右脚 Z 轴摆幅过小: {r_foot_span_z:.3f}"
    assert np.allclose(skel["feet_mid"], 0.5 * (skel["l_foot"] + skel["r_foot"]))
    assert np.allclose(skel["knee_mid"], 0.5 * (skel["l_knee"] + skel["r_knee"]))


def test_smart_reframe_v3_offcenter_closeup_preserves_framing(tmp_path: Path) -> None:
    """合成偏心特写样本：core_lost_pct 降至 0% 且 cu_preserved_pct >= 80%（特写绝不被推远成全身）。"""
    mot_p = _write_motion_vmd(tmp_path / "cu_mot.vmd", fk_legs_only=False, n_frames=90)
    cam_p = tmp_path / "offcenter_cu.vmd"
    # face y≈16.5, hip y≈10.0; dist=-12, fov=30 -> 16:9 半宽=12*tan(15)*16/9≈5.72, 9:16 半宽≈1.81
    # 偏移 pos.x=3.5 让 face 在 16:9 框内 (nx16≈0.61) 但在 9:16 完全出画 (nx9≈1.93)，且 hip 在垂直视锥外 (纯特写)
    write_camera_vmd(
        [
            VmdCameraFrame(frame=0, dist=-12.0, pos=(3.5, 16.5, 0.0), rot=(0.0, 0.0, 0.0), fov=30),
            VmdCameraFrame(frame=90, dist=-12.0, pos=(3.5, 16.5, 0.0), rot=(0.0, 0.0, 0.0), fov=30),
        ],
        cam_p,
    )
    out_p = tmp_path / "offcenter_cu_9x16.vmd"
    res = retarget_camera(mot_p, cam_p, out_p, aspect="9:16", target_mode="social")
    assert res["ok"] is True and res["eof_ok"] is True
    assert res["before_metrics"]["core_lost_pct"] > 50.0
    assert res["after_metrics"]["core_lost_pct"] == 0.0
    assert res["after_metrics"]["cu_preserved_pct"] >= 80.0
    assert res["after_metrics"]["vscale_retention_median"] >= 0.75


def test_eye_mode_dist_zero_blender_camera_zero_collapse(tmp_path: Path) -> None:
    """dist=0.0（Eye-Mode Blender 相机）经 retarget_camera 后视线零坍缩且 core_lost_pct 显著下降。"""
    mot_p = _write_motion_vmd(tmp_path / "eye_mot.vmd", fk_legs_only=False, n_frames=90)
    cam_p = tmp_path / "eye_dist0.vmd"
    # Blender Eye-Mode: dist=0.0, 相机位置在 (6.0, 14.0, -24.0)，正面朝向 +Z (MMD rot=0)
    # 16:9 下半宽=24*tan(15)*16/9≈11.43 (人物在框内 nx16≈0.52)，9:16 下半宽≈3.62 (人物完全出画)
    write_camera_vmd(
        [
            VmdCameraFrame(frame=0, dist=0.0, pos=(6.0, 14.0, -24.0), rot=(0.0, 0.0, 0.0), fov=30),
            VmdCameraFrame(frame=90, dist=0.0, pos=(6.0, 14.0, -24.0), rot=(0.0, 0.0, 0.0), fov=30),
        ],
        cam_p,
    )
    out_p = tmp_path / "eye_dist0_9x16.vmd"
    res = retarget_camera(mot_p, cam_p, out_p, aspect="9:16", target_mode="social")
    assert res["before_metrics"]["core_lost_pct"] > 80.0
    assert res["after_metrics"]["core_lost_pct"] < 5.0

    kfs_orig = read_vmd_cameras(cam_p)
    kfs_new = read_vmd_cameras(out_p)
    s_orig, _ = sample_camera_30fps(kfs_orig, 0, 90)
    s_new, _ = sample_camera_30fps(kfs_new, 0, 90)
    _, _, fwd_orig, _, _, _ = vmd_cam_to_three_basis(s_orig)
    _, _, fwd_new, _, _, _ = vmd_cam_to_three_basis(s_new)

    # 恢复健康锚距 (>=14.0) 且视线方向零坍缩 (<0.5°)
    assert float(np.min(np.abs(s_new[:, 0]))) >= 14.0
    ang_deg = np.degrees(np.arccos(np.clip(np.einsum("nj,nj->n", fwd_orig, fwd_new), -1.0, 1.0)))
    assert float(np.max(ang_deg)) < 0.5


def test_roll_curve_90deg_soft_clamped_and_16deg_preserved(tmp_path: Path) -> None:
    """90° 横躺斜角扶正至 <= 22°，14° 微斜角 100% 原味保留，140° 特技倒立在 social 保留、ai_ref 压平。"""
    mot_p = _write_motion_vmd(tmp_path / "roll_mot.vmd", fk_legs_only=False, n_frames=90)

    # 1) 90° 横躺斜角 -> <= 22°
    cam_90 = tmp_path / "roll90.vmd"
    write_camera_vmd(
        [
            VmdCameraFrame(frame=0, dist=-28.0, pos=(0.0, 12.0, 0.0), rot=(0.0, 0.0, math.radians(90.0)), fov=30),
            VmdCameraFrame(frame=90, dist=-28.0, pos=(0.0, 12.0, 0.0), rot=(0.0, 0.0, math.radians(90.0)), fov=30),
        ],
        cam_90,
    )
    rt_90 = retarget_camera(mot_p, cam_90, tmp_path / "roll90_9x16.vmd", aspect="9:16", target_mode="social")
    assert 16.0 < rt_90["after_metrics"]["max_roll_deg"] <= 22.0

    # 2) 14° 微斜角 -> 100% 原味保留
    cam_14 = tmp_path / "roll14.vmd"
    write_camera_vmd(
        [
            VmdCameraFrame(frame=0, dist=-28.0, pos=(0.0, 12.0, 0.0), rot=(0.0, 0.0, math.radians(14.0)), fov=30),
            VmdCameraFrame(frame=90, dist=-28.0, pos=(0.0, 12.0, 0.0), rot=(0.0, 0.0, math.radians(14.0)), fov=30),
        ],
        cam_14,
    )
    out_14 = tmp_path / "roll14_9x16.vmd"
    retarget_camera(mot_p, cam_14, out_14, aspect="9:16", target_mode="social")
    s14, _ = sample_camera_30fps(read_vmd_cameras(out_14), 0, 90)
    r14 = np.abs(np.degrees(compute_true_screen_roll_rad(s14)))
    assert float(np.max(np.abs(r14 - 14.0))) < 0.5

    # 3) 140° 特技倒立 -> social 保留，ai_ref 压至 <= 2.2°
    cam_140 = tmp_path / "roll140.vmd"
    write_camera_vmd(
        [
            VmdCameraFrame(frame=0, dist=-28.0, pos=(0.0, 12.0, 0.0), rot=(0.0, 0.0, math.radians(140.0)), fov=30),
            VmdCameraFrame(frame=90, dist=-28.0, pos=(0.0, 12.0, 0.0), rot=(0.0, 0.0, math.radians(140.0)), fov=30),
        ],
        cam_140,
    )
    rt_140_soc = retarget_camera(mot_p, cam_140, tmp_path / "roll140_soc.vmd", aspect="9:16", target_mode="social")
    assert rt_140_soc["after_metrics"]["max_roll_deg"] > 130.0
    rt_140_ai = retarget_camera(mot_p, cam_140, tmp_path / "roll140_ai.vmd", aspect="9:16", target_mode="ai_ref")
    assert rt_140_ai["after_metrics"]["max_roll_deg"] <= 2.2


def test_batch_retarget_corpus_idempotent_already_portrait_and_clean(tmp_path: Path, capsys) -> None:
    """验证 batch_retarget_corpus：幂等跳过、already_portrait 跳过、正常转换与 clean=True 无损回滚 + CLI。"""
    mot_p = _write_motion_vmd(tmp_path / "batch_mot.vmd", fk_legs_only=False, n_frames=90)

    # 1) 需要转换的偏心相机
    cam_need = tmp_path / "legacy_cam.vmd"
    write_camera_vmd(
        [
            VmdCameraFrame(frame=0, dist=-12.0, pos=(3.5, 16.5, 0.0), rot=(0.0, 0.0, 0.0), fov=30),
            VmdCameraFrame(frame=90, dist=-12.0, pos=(3.5, 16.5, 0.0), rot=(0.0, 0.0, 0.0), fov=30),
        ],
        cam_need,
    )
    # 2) 原生竖屏友好相机 -> already_portrait
    cam_good = tmp_path / "portrait_ok.vmd"
    write_camera_vmd(
        [
            VmdCameraFrame(frame=0, dist=-38.0, pos=(0.0, 11.0, 0.0), rot=(0.0, 0.0, 0.0), fov=32),
            VmdCameraFrame(frame=90, dist=-38.0, pos=(0.0, 11.0, 0.0), rot=(0.0, 0.0, 0.0), fov=32),
        ],
        cam_good,
    )
    # 3) 自动生成前缀/后缀 -> skipped_generated
    cam_gen1 = tmp_path / "cam_director_01.vmd"
    cam_gen2 = tmp_path / "already_9x16.vmd"
    cam_gen1.write_bytes(cam_good.read_bytes())
    cam_gen2.write_bytes(cam_good.read_bytes())

    manifest = tmp_path / "batch_manifest.json"
    pairs = [
        {"motion_vmd": str(mot_p), "camera_vmd": str(cam_need)},
        {"motion_vmd": str(mot_p), "camera_vmd": str(cam_good)},
        {"motion_vmd": str(mot_p), "camera_vmd": str(cam_gen1)},
        {"motion_vmd": str(mot_p), "camera_vmd": str(cam_gen2)},
    ]

    r1 = batch_retarget_corpus(pairs, manifest_path=manifest, aspect="9:16", target_mode="social")
    assert r1["ok"] is True
    assert r1["counts"]["converted"] == 1
    assert r1["counts"]["already_portrait"] == 1
    assert r1["counts"]["skipped"] == 2
    assert r1["counts"]["failed"] == 0

    gen_out = tmp_path / "legacy_cam_9x16.vmd"
    assert gen_out.is_file()
    assert not (tmp_path / "portrait_ok_9x16.vmd").exists()
    assert manifest.is_file()

    # 幂等二跑：已存在输出不再重复覆盖
    r2 = batch_retarget_corpus(pairs, manifest_path=tmp_path / "m2.json", aspect="9:16", target_mode="social")
    assert r2["counts"]["converted"] == 0
    assert r2["records"][0]["status"] == "skipped_exists"

    # CLI clean=True 无损回滚：仅删除已生成 _9x16.vmd，不删原相机
    code = cli_main(["batch-retarget", "--clean", "--manifest", str(manifest), "--json"])
    assert code == 0
    clean_res = json.loads(capsys.readouterr().out.strip())
    assert clean_res["ok"] is True
    assert clean_res["removed_count"] == 1
    assert not gen_out.exists()
    assert cam_need.is_file() and cam_good.is_file()
    assert json.loads(manifest.read_text(encoding="utf-8"))["records"] == []

    # 安全守卫：out_vmd 与源 camera_vmd 同路径必须拦截，绝不覆写或误删源文件
    orig_bytes = cam_need.read_bytes()
    r_same = batch_retarget_corpus(
        [{"motion_vmd": str(mot_p), "camera_vmd": str(cam_need), "out_vmd": str(cam_need)}],
        aspect="9:16",
        overwrite=True,
    )
    assert r_same["counts"]["failed"] == 1
    assert r_same["records"][0]["status"] == "failed"
    assert cam_need.read_bytes() == orig_bytes


def test_cam_array_to_keyframes_preserves_cut_prev_on_even_and_edge_hard_cuts() -> None:
    """回归审校阻断级缺陷：偶数硬切/任意步长/尾帧硬切必须严格保留 (c-1, c) 双帧。"""
    from cadence_cam.retarget_and_diagnose import cam_array_to_keyframes

    n = 16
    arr = np.zeros((n, 8), dtype=np.float64)
    arr[:, 0] = -30.0
    arr[:, 2] = 12.0
    arr[:, 7] = 30.0

    # 1) sample_step=2 且硬切在偶数帧 c=6：必须同时保留 5 与 6（且 c-2=4 被剔除不触发伪硬切）
    kfs_even = cam_array_to_keyframes(arr, 0, hard_cuts=[6], sample_step=2)
    frames_even = [k.frame for k in kfs_even]
    assert 5 in frames_even and 6 in frames_even
    assert 4 not in frames_even

    # 2) sample_step=3 且硬切在 c=5：必须同时保留 4 与 5
    kfs_s3 = cam_array_to_keyframes(arr, 0, hard_cuts=[5], sample_step=3)
    frames_s3 = [k.frame for k in kfs_s3]
    assert 4 in frames_s3 and 5 in frames_s3
    assert 3 not in frames_s3

    # 3) 尾帧硬切 c=n-1：必须同时保留 n-2 与 n-1
    kfs_tail = cam_array_to_keyframes(arr, 0, hard_cuts=[n - 1], sample_step=2)
    frames_tail = [k.frame for k in kfs_tail]
    assert (n - 2) in frames_tail and (n - 1) in frames_tail
