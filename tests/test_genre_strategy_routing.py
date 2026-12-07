"""全舞种策略自动路由、`GENRE_DEFAULT_PLANS` 补齐与 30s+ 长片自动呼吸展开回归测试。"""
from __future__ import annotations

import math
import struct
from pathlib import Path

import pytest

import cadence_cam
from cadence_cam import recommend_strategy_for_genre
from cadence_cam.bricks import BRICK_CATALOG, GENRE_DEFAULT_PLANS
from cadence_cam.composer_and_argue import compose_camera, diagnose_camera


def _quat_axis(ax: float, ay: float, az: float, angle: float) -> tuple[float, float, float, float]:
    half = 0.5 * angle
    s = math.sin(half)
    return (ax * s, ay * s, az * s, math.cos(half))


def _write_dance_vmd(path: Path, *, n_frames: int = 960) -> Path:
    """生成含躯干移动、手部挥动与转身的多舞种测试舞蹈 VMD。"""
    header = b"Vocaloid Motion Data 0002\x00".ljust(30, b"\x00")
    model = b"GenreDancer".ljust(20, b"\x00")
    interp64 = bytes([20, 20, 107, 107] * 16)
    recs: list[bytes] = []

    def _add(name: str, f: int, pos: tuple[float, float, float], rot=(0.0, 0.0, 0.0, 1.0)) -> None:
        nb = name.encode("shift_jis").ljust(15, b"\x00")[:15]
        recs.append(nb + struct.pack("<I7f", f, *pos, *rot) + interp64)

    step = 15 if n_frames >= 600 else 6
    for f in range(0, n_frames + 1, step):
        t = f / 30.0
        dx = 1.8 * math.sin(t * 0.8)
        dy = -1.0 * abs(math.sin(t * 2.0))
        yaw = math.radians(20.0) * math.sin(t * 0.5)
        _add("センター", f, (dx, dy, 0.0), _quat_axis(0.0, 1.0, 0.0, yaw))
        _add("右腕", f, (0.0, 0.0, 0.0), _quat_axis(1.0, 0.0, 0.0, -0.9 + 0.4 * math.sin(t * 2.2)))
        _add("左腕", f, (0.0, 0.0, 0.0), _quat_axis(1.0, 0.0, 0.0, -0.4 + 0.3 * math.cos(t * 1.7)))
        _add("左足ＩＫ", f, (dx - 1.0 * math.sin(t * 2.2), max(0.0, 0.8 * math.sin(t * 2.2)), 0.0))
        _add("右足ＩＫ", f, (dx + 1.0 * math.cos(t * 2.2), max(0.0, 0.8 * math.cos(t * 2.2)), 0.0))

    payload = header + model + struct.pack("<I", len(recs)) + b"".join(recs) + struct.pack("<IIIII", 0, 0, 0, 0, 0)
    path.write_bytes(payload)
    return path


def test_recommend_strategy_for_genre_full_matrix() -> None:
    """验证 recommend_strategy_for_genre 全舞种映射、`ai_ref` 兜底与顶层包导出。"""
    assert cadence_cam.recommend_strategy_for_genre is recommend_strategy_for_genre

    expected_social = {
        "guofeng": "poetic_scroll",
        "guofeng_shenyun": "poetic_scroll",
        "lyrical": "cinema_shenhe",
        "lyrical_grace": "cinema_shenhe",
        "jazz": "cinema_shenhe",
        "acg": "intimate_fancam",
        "acg_idol": "intimate_fancam",
        "kpop": "kpop_power_cut",
        "groove": "kpop_power_cut",
        "trendy_light": "kpop_power_cut",
        "hiphop": "kpop_power_cut",
        "electronic": "kpop_power_cut",
        "pop_street": "kpop_power_cut",
        "unknown_genre": "kpop_power_cut",
        "": "kpop_power_cut",
    }
    for g, strat in expected_social.items():
        assert recommend_strategy_for_genre(g) == strat
        assert recommend_strategy_for_genre(f" {g.upper()} ", target_mode="social") == strat

    for g in expected_social:
        assert recommend_strategy_for_genre(g, target_mode="ai_ref") == "intimate_fancam"
        assert recommend_strategy_for_genre(g, target_mode=" AI_REF ") == "intimate_fancam"


def test_genre_default_plans_complete_and_valid_bricks() -> None:
    """验证 GENRE_DEFAULT_PLANS 补齐 groove/trendy_light/electronic/lyrical 与 guofeng 远景留白尾镜。"""
    assert GENRE_DEFAULT_PLANS["guofeng"] == (
        "Scroll_Thirds_Lead", "Sleeve_Finger_Follow", "Lyrical_Parallax", "Back_Turn_Reveal", "Pullback_Wide_Outro",
    )
    assert GENRE_DEFAULT_PLANS["groove"] == (
        "Establish_Full", "Footwork_Track", "Low_Power", "Chorus_Arc", "Ending_Fairy_CU",
    )
    assert GENRE_DEFAULT_PLANS["trendy_light"] == (
        "Establish_Full", "Footwork_Track", "Low_Power", "Chorus_Arc", "Ending_Fairy_CU",
    )
    assert GENRE_DEFAULT_PLANS["electronic"] == (
        "Establish_Full", "Low_Power", "Vertigo_Punch", "Killing_Bust_Push", "Ending_Fairy_CU",
    )
    assert GENRE_DEFAULT_PLANS["lyrical"] == (
        "Hand_Frame_Intro", "Lyrical_Parallax", "Silhouette_Rim_Profile", "Pullback_Wide_Outro",
    )

    for genre_key, seq in GENRE_DEFAULT_PLANS.items():
        assert len(seq) >= 4, f"{genre_key} 默认编排过短"
        for bid in seq:
            assert bid in BRICK_CATALOG, f"{genre_key} 包含未注册积木: {bid}"


@pytest.mark.parametrize(
    ("genre", "expected_strategy"),
    [
        ("guofeng", "poetic_scroll"),
        ("acg", "intimate_fancam"),
        ("lyrical", "cinema_shenhe"),
        ("groove", "kpop_power_cut"),
    ],
)
def test_auto_strategy_30s_long_video_multi_movement_expansion(
    tmp_path: Path,
    genre: str,
    expected_strategy: str,
) -> None:
    """32s 长片在 strategy='auto' 下对各舞种自动路由策略并展开多乐章（len(shots) >= 5）。"""
    mot = _write_dance_vmd(tmp_path / f"dance_{genre}.vmd", n_frames=960)
    out_vmd = tmp_path / f"cam_{genre}.vmd"
    res = compose_camera(
        mot,
        out_vmd,
        genre=genre,
        strategy="auto",
        aspect="9:16",
        target_mode="social",
        start_frame=0,
        end_frame=959,
    )
    assert res["ok"] is True and res["eof_ok"] is True
    assert res["strategy"] == expected_strategy
    assert len(res["shots"]) >= 5, f"{genre} 长片未展开: shots={len(res['shots'])}"

    shot_ids = [s["brick_id"] for s in res["shots"]]
    for i in range(1, len(shot_ids)):
        assert shot_ids[i] != shot_ids[i - 1], f"{genre} 出现相邻重复积木: {shot_ids}"
    if expected_strategy == "poetic_scroll":
        assert shot_ids[-1] == "Pullback_Wide_Outro"


def test_auto_strategy_long_ai_ref_outro_pullback_and_short_regression(tmp_path: Path) -> None:
    """验证长片 ai_ref 零硬切、pullback_wide 尾镜覆盖，以及 <=18s 短片保持既有 GENRE_DEFAULT_PLANS 路径。"""
    mot_long = _write_dance_vmd(tmp_path / "long.vmd", n_frames=960)
    out_ai = tmp_path / "long_airef.vmd"
    res_ai = compose_camera(
        mot_long,
        out_ai,
        genre="guofeng_shenyun",
        strategy="auto",
        aspect="9:16",
        target_mode="ai_ref",
        outro_mode="pullback_wide",
        start_frame=0,
        end_frame=959,
    )
    assert res_ai["ok"] is True
    assert res_ai["strategy"] == "intimate_fancam"
    assert len(res_ai["shots"]) >= 5
    assert res_ai["shots"][-1]["brick_id"] == "Pullback_Wide_Outro"

    diag_ai = diagnose_camera(mot_long, out_ai, aspect="9:16", start_frame=0, end_frame=959)
    assert diag_ai["metrics"]["hard_cut_count"] == 0
    assert diag_ai["metrics"]["max_roll_deg"] <= 2.2

    # <= 18s 短片：保持既有 GENRE_DEFAULT_PLANS（strategy="auto" 不展开）
    mot_short = _write_dance_vmd(tmp_path / "short.vmd", n_frames=360)
    out_short = tmp_path / "short_lyrical.vmd"
    res_short = compose_camera(
        mot_short,
        out_short,
        genre="lyrical",
        strategy="auto",
        aspect="9:16",
        target_mode="social",
        start_frame=0,
        end_frame=359,
    )
    assert res_short["ok"] is True
    assert res_short["strategy"] == "auto"
    assert [s["brick_id"] for s in res_short["shots"]] == [
        "Hand_Frame_Intro", "Lyrical_Parallax", "Pullback_Wide_Outro",
    ]


def test_corrupt_beats_json_graceful_fallback_and_explicit_strategy_pullback(tmp_path: Path) -> None:
    """回归审校阻断级 #2/#3/#4：坏 beats_json 安全降级、显式策略 pullback_wide 覆写、短片别名归一化。"""
    mot = _write_dance_vmd(tmp_path / "dance_short.vmd", n_frames=360)

    # 1) 损坏文本 / 非法 UTF-8 字节 / 非 dict JSON 均不得崩溃 compose_camera
    for name, raw_bytes in (
        ("bad_syntax.json", b"{not valid json"),
        ("bad_utf8.json", b"\xff\xfe\x00\x01"),
        ("non_dict.json", b"[1, 2, 3]"),
    ):
        bad_beats = tmp_path / name
        bad_beats.write_bytes(raw_bytes)
        res = compose_camera(
            mot,
            tmp_path / f"cam_{name}.vmd",
            genre="guofeng_shenyun",
            strategy="auto",
            beats_json=bad_beats,
            start_frame=0,
            end_frame=359,
        )
        assert res["ok"] is True
        assert res["beats_aligned"] is False
        # 建议项 #4：<=18s 短片 guofeng_shenyun 归一化为 guofeng，末镜为 Pullback_Wide_Outro
        assert res["shots"][-1]["brick_id"] == "Pullback_Wide_Outro"

    # 2) 显式策略 kpop_power_cut + outro_mode="pullback_wide" 末镜覆写为 Pullback_Wide_Outro
    res_kpop = compose_camera(
        mot,
        tmp_path / "kpop_pullback.vmd",
        strategy="kpop_power_cut",
        outro_mode="pullback_wide",
        start_frame=0,
        end_frame=359,
    )
    assert res_kpop["ok"] is True
    assert res_kpop["shots"][-1]["brick_id"] == "Pullback_Wide_Outro"
    assert res_kpop["shots"][-2]["brick_id"] != "Pullback_Wide_Outro"
