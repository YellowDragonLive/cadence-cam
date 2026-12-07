"""测试 seamless_loop 首尾同景别零硬切闭环、职责边界拒单门禁与文件行数红线。"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import pytest

from cadence_cam.bricks import BRICK_CATALOG
from cadence_cam.composer_and_argue import compose_camera
from cadence_cam.projection_and_shield import compute_true_screen_roll_rad, vmd_cam_to_three_basis
from cadence_cam.strategies import reconcile_outro_brick_items
from cadence_cam.vmd_io import VmdCameraFrame, read_vmd_cameras, sample_camera_30fps, write_camera_vmd

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_minimal_motion_vmd(path: Path, total_frames: int = 360) -> Path:
    hdr = b"Vocaloid Motion Data 0002".ljust(30, b"\x00") + b"TestModel".ljust(20, b"\x00")
    records: list[bytes] = []
    interp64 = bytes([20, 20, 107, 107] * 16)
    for f in range(0, total_frames + 1, 10):
        t = f / 30.0
        for bname, px, py in (
            ("センター", 1.0 * math.sin(t), 0.3 * math.sin(2 * t)),
            ("左足ＩＫ", -1.1, max(0.0, 0.4 * math.sin(2 * t))),
            ("右足ＩＫ", 1.1, max(0.0, -0.4 * math.sin(2 * t))),
        ):
            nb = bname.encode("shift_jis")[:15].ljust(15, b"\x00")
            records.append(nb + struct.pack("<I3f4f", f, float(px), float(py), 0.0, 0.0, 0.0, 0.0, 1.0) + interp64)
    blob = hdr + struct.pack("<I", len(records)) + b"".join(records) + struct.pack("<IIII", 0, 0, 0, 0)
    path.write_bytes(blob)
    return path


def _angle_diff(a: float, b: float) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def test_seamless_loop_native_same_framing_no_hard_cut_and_exact_closure(tmp_path: Path) -> None:
    mot_p = _write_minimal_motion_vmd(tmp_path / "dance.vmd", total_frames=360)
    out_vmd = tmp_path / "loop_kpop.vmd"
    res = compose_camera(
        mot_p,
        out_vmd,
        strategy="kpop_power_cut",
        aspect="9:16",
        target_mode="social",
        start_frame=0,
        end_frame=359,
        outro_mode="seamless_loop",
    )
    assert res["ok"] is True
    assert res["outro_mode"] == "seamless_loop"
    shots = res["shots"]
    assert len(shots) >= 2
    assert shots[0]["brick_id"] == shots[-1]["brick_id"]

    # 末镜切入点不得存在硬切
    kfs = read_vmd_cameras(out_vmd)
    cam_s30, hard_cuts = sample_camera_30fps(kfs, 0, 359)
    last_shot_rel_start = shots[-1]["start_frame"] - res["window"]["start_frame"]
    assert last_shot_rel_start not in hard_cuts

    # 验证导出 VMD 首帧与末帧 pos / rot / dist / fov 及三维相机位姿严格闭合 (< 1e-3)
    kf0, kf1 = kfs[0], kfs[-1]
    assert kf0.frame == 0 and kf1.frame == 359
    assert float(np.linalg.norm(np.array(kf1.pos) - np.array(kf0.pos))) < 1e-3
    assert max(_angle_diff(kf1.rot[i], kf0.rot[i]) for i in range(3)) < 1e-3
    assert abs(float(kf1.dist - kf0.dist)) < 1e-3
    assert abs(float(kf1.fov - kf0.fov)) < 1e-3

    pos, tgt, _, _, _, fov = vmd_cam_to_three_basis(cam_s30)
    rolls = compute_true_screen_roll_rad(cam_s30)
    assert float(np.linalg.norm(pos[-1] - pos[0])) < 1e-3
    assert float(np.linalg.norm(tgt[-1] - tgt[0])) < 1e-3
    assert abs(float(fov[-1] - fov[0])) < 1e-3
    assert _angle_diff(float(rolls[-1]), float(rolls[0])) < 1e-3


def test_reconcile_outro_seamless_loop_dedupes_penultimate_brick() -> None:
    def _mk(bid: str) -> dict:
        return {"slot": "auto", "spec": BRICK_CATALOG[bid], "raw": bid, "pitch_override": None}

    # 非 poetic_scroll 且首镜 == 倒数第二镜（非 Idol_Cowboy -> 换 Idol_Cowboy）
    items_a = [_mk("Establish_Full"), _mk("Establish_Full"), _mk("Ending_Fairy_CU")]
    out_a = reconcile_outro_brick_items(items_a, "seamless_loop", "kpop_power_cut", BRICK_CATALOG)
    assert [x["spec"].brick_id for x in out_a] == ["Establish_Full", "Idol_Cowboy", "Establish_Full"]
    assert out_a[-1].get("suppress_hard_cut") is True

    # 非 poetic_scroll 且首镜为 Idol_Cowboy -> 倒数第二镜换 Establish_Full
    items_b = [_mk("Idol_Cowboy"), _mk("Idol_Cowboy"), _mk("Ending_Fairy_CU")]
    out_b = reconcile_outro_brick_items(items_b, "seamless_loop", "kpop_power_cut", BRICK_CATALOG)
    assert [x["spec"].brick_id for x in out_b] == ["Idol_Cowboy", "Establish_Full", "Idol_Cowboy"]
    assert out_b[-1].get("suppress_hard_cut") is True

    # poetic_scroll 且首镜 == 倒数第二镜 -> 倒数第二镜换 Lyrical_Parallax
    items_c = [_mk("Scroll_Thirds_Lead"), _mk("Scroll_Thirds_Lead"), _mk("Pullback_Wide_Outro")]
    out_c = reconcile_outro_brick_items(items_c, "seamless_loop", "poetic_scroll", BRICK_CATALOG)
    assert [x["spec"].brick_id for x in out_c] == ["Scroll_Thirds_Lead", "Lyrical_Parallax", "Scroll_Thirds_Lead"]
    assert out_c[-1].get("suppress_hard_cut") is True


def test_responsibility_rejects_audio_pmx_camvmd_and_invalid_outro(tmp_path: Path) -> None:
    out_vmd = tmp_path / "out.vmd"

    # 1. 传 .mp3 音频文件
    mp3_p = tmp_path / "bgm.mp3"
    mp3_p.write_bytes(b"ID3dummy")
    with pytest.raises(ValueError, match="RESPONSIBILITY_REJECTED"):
        compose_camera(mp3_p, out_vmd)

    # 2. 传 .pmx 模型文件
    pmx_p = tmp_path / "role.pmx"
    pmx_p.write_bytes(b"PMX ")
    with pytest.raises(ValueError, match="RESPONSIBILITY_REJECTED"):
        compose_camera(pmx_p, out_vmd)

    # 3. 传纯相机 .vmd（0 骨骼帧，有相机帧）
    cam_only_p = tmp_path / "legacy_cam.vmd"
    write_camera_vmd(
        [
            VmdCameraFrame(frame=0, dist=-35.0, pos=(0.0, 12.0, 0.0), rot=(0.0, 0.0, 0.0), fov=35),
            VmdCameraFrame(frame=30, dist=-32.0, pos=(0.0, 12.0, 0.0), rot=(0.0, 0.1, 0.0), fov=35),
        ],
        cam_only_p,
    )
    with pytest.raises(ValueError, match="RESPONSIBILITY_REJECTED"):
        compose_camera(cam_only_p, out_vmd)

    # 4. 传音频淡出名 "stage_reverb_throw" 作为 outro_mode
    mot_p = _write_minimal_motion_vmd(tmp_path / "dance.vmd", total_frames=120)
    with pytest.raises(ValueError, match="RESPONSIBILITY_REJECTED"):
        compose_camera(mot_p, out_vmd, outro_mode="stage_reverb_throw")


def test_line_count_and_encoding_gates() -> None:
    src_dir = REPO_ROOT / "src" / "cadence_cam"
    py_files = sorted(src_dir.glob("*.py"))
    assert py_files
    for p in py_files:
        raw = p.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"发现 UTF-8 BOM: {p.name}"
        assert b"\r\n" not in raw, f"发现 CRLF 换行: {p.name}"
        line_cnt = len(raw.decode("utf-8").splitlines())
        assert line_cnt < 650, f"{p.name} 行数 {line_cnt} 超过 650 行红线"

    skill_p = REPO_ROOT / "skill" / "SKILL.md"
    skill_raw = skill_p.read_bytes()
    assert not skill_raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in skill_raw
    skill_lines = len(skill_raw.decode("utf-8").splitlines())
    assert skill_lines < 80, f"skill/SKILL.md 行数 {skill_lines} 超过 80 行红线"
