"""测试 cadence-cam 强拍磁吸 (--beats-json) 与 3D 相机无缝循环闭环 (--outro-mode seamless_loop)。"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from cadence_cam.composer_and_argue import compose_camera
from cadence_cam.projection_and_shield import compute_true_screen_roll_rad, vmd_cam_to_three_basis
from cadence_cam.vmd_io import read_vmd_cameras, sample_camera_30fps


def _write_minimal_motion_vmd(path: Path, total_frames: int = 360) -> Path:
    hdr = b"Vocaloid Motion Data 0002".ljust(30, b"\x00") + b"TestModel".ljust(20, b"\x00")
    records: list[bytes] = []
    interp64 = bytes([20, 20, 107, 107] * 16)
    for f in range(0, total_frames + 1, 10):
        t = f / 30.0
        for bname, px, py in (
            ("センター", 1.2 * np.sin(t), 0.5 * np.sin(2 * t)),
            ("左足ＩＫ", -1.2, max(0.0, 0.8 * np.sin(3 * t))),
            ("右足ＩＫ", 1.2, max(0.0, -0.8 * np.sin(3 * t))),
        ):
            nb = bname.encode("shift_jis")[:15].ljust(15, b"\x00")
            records.append(nb + struct.pack("<I3f4f", f, float(px), float(py), 0.0, 0.0, 0.0, 0.0, 1.0) + interp64)
    blob = hdr + struct.pack("<I", len(records)) + b"".join(records) + struct.pack("<IIII", 0, 0, 0, 0)
    path.write_bytes(blob)
    return path


def test_compose_beats_snap_and_seamless_loop_closure(tmp_path: Path) -> None:
    mot_p = _write_minimal_motion_vmd(tmp_path / "dance.vmd", total_frames=360)
    beats_p = tmp_path / "beats.json"
    beats_sec = [round(i * 0.5, 4) for i in range(1, 30)]  # 120 BPM
    downbeats_sec = [round(i * 2.0, 4) for i in range(1, 8)]
    beats_p.write_text(
        json.dumps({"schema": "cadence_beats.v1", "bpm": 120.0, "beats_sec": beats_sec, "downbeats_sec": downbeats_sec}),
        encoding="utf-8",
    )
    out_vmd = tmp_path / "loop_cam.vmd"
    res = compose_camera(
        mot_p,
        out_vmd,
        plan_str="intro:Establish_Full | mid:Idol_Cowboy | outro:Low_Power",
        aspect="9:16",
        target_mode="social",
        force_director=True,
        start_frame=0,
        end_frame=359,
        beats_json=beats_p,
        outro_mode="seamless_loop",
    )
    assert res["ok"] is True
    assert res["beats_aligned"] is True
    assert res["outro_mode"] == "seamless_loop"

    # 验证输出相机首尾帧三维位姿与真实屏幕滚转角 roll 严格闭环 (< 1e-3)
    kfs = read_vmd_cameras(out_vmd)
    cam_s30, _ = sample_camera_30fps(kfs, 0, 359)
    pos, tgt, _, _, _, fov = vmd_cam_to_three_basis(cam_s30)
    rolls = compute_true_screen_roll_rad(cam_s30)
    assert float(np.linalg.norm(pos[-1] - pos[0])) < 1e-3
    assert float(np.linalg.norm(tgt[-1] - tgt[0])) < 1e-3
    assert abs(float(fov[-1] - fov[0])) < 1e-3
    assert abs(float(rolls[-1] - rolls[0])) < 1e-3
