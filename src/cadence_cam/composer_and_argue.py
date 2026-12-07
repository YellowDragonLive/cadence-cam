"""核心导演编排器：老镜头体检 (`diagnose`)、竖屏重构 (`retarget`) 与积木编排 + DP Argue (`compose`)。

核心特性：
  1. 严格守恒全局帧轴 `[start_frame, end_frame]` 不归零；
  2. 支持 `--plan` 导演口述积木 DSL 与语义落点自动吸附（如 `intro:full_body | mid:Low_Power | outro:Ending_Fairy_CU`）；
  3. 内置「会跟导演 Argue 的合格摄影师」协商协议：默认 `--director-mode negotiate` 在违背动力学事实/过密碎切/AI 稳像红线时返回 `verdict="dp_argue"` 与 2 套替代提案，支持 `--force-director` 终裁强制执行。
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from cadence_cam.bricks import (
    BRICK_CATALOG,
    GENRE_DEFAULT_PLANS,
    ShotBrickSpec,
    resolve_brick_id,
    synthesize_brick_segment,
)
from cadence_cam.cue_sheet import (
    check_stunt_crop_objections,
    reconcile_shots_with_cues,
    scan_rehearsal_cues,
    summarize_cues_for_report,
)
from cadence_cam.motion_graph_bank import load_camera_bank, retrieve_master_style
from cadence_cam.platform_paths import get_default_bank_path
from cadence_cam.pmx_rig import read_pmx_rig_metrics
from cadence_cam.projection_and_shield import (
    apply_collision_and_floor_shield,
    compute_true_screen_roll_rad,
    three_pose_to_vmd_cam,
    vmd_cam_to_three_basis,
)
from cadence_cam.retarget_and_diagnose import (
    cam_array_to_keyframes as _cam_array_to_keyframes,
    diagnose_camera,
    parse_aspect_ratio,
    retarget_camera,
)
from cadence_cam.strategies import (
    CameraStrategyProfile, anchor_stunt_windows, build_strategy_brick_items,
    recommend_strategy_for_genre, reconcile_outro_brick_items, resolve_strategy_id,
    validate_camera_responsibility,
)
from cadence_cam.stunt_bricks import blend_camera_transition_spherical
from cadence_cam.skeleton_fk import FK_REQUIRED_BONES, reconstruct_skeleton_trajectory
from cadence_cam.vmd_io import (
    read_vmd_bones,
    read_vmd_cameras,
    sample_camera_30fps,
    write_camera_vmd,
)

FPS = 30.0


def _parse_plan_string(plan_str: str) -> list[dict[str, Any]]:
    """解析导演积木串，如 `intro:Establish_Full | mid:Low_Power | outro:Ending_Fairy_CU` 或 `0-4.5:full | 4.5-10:low_power`。"""
    parts = [p.strip() for p in re.split(r"[|,;]+", plan_str) if p.strip()]
    if not parts:
        raise ValueError("空积木编排计划 --plan")
    parsed: list[dict[str, Any]] = []
    for p in parts:
        if ":" in p:
            slot_raw, brick_raw = p.split(":", 1)
            slot = slot_raw.strip().lower()
            b_tok = brick_raw.strip()
        else:
            slot = "auto"
            b_tok = p.strip()
        pitch_ov = -18.0 if ("from_below" in b_tok.lower() or "仰拍" in b_tok) else None
        spec = resolve_brick_id(b_tok)
        parsed.append({"slot": slot, "spec": spec, "raw": p, "pitch_override": pitch_ov})
    return parsed


def _load_beats_frames(
    beats_json: Path | str | None,
    sf: int,
    n: int,
) -> tuple[list[int], list[int]]:
    """读取 `cadence_beats.v1` JSON，转换为相对 `sf` 的局部拍点与强拍帧号（零音频解码依赖）。"""
    if not beats_json:
        return [], []
    p = Path(beats_json)
    if not p.is_file():
        raise FileNotFoundError(f"拍点网格文件不存在: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return [], []
    if not isinstance(data, dict):
        return [], []
    beats_sec = data.get("beats_sec") or []
    downbeats_sec = data.get("downbeats_sec") or []
    beats_f = sorted({int(round(float(t) * FPS)) - sf for t in beats_sec if 0 < int(round(float(t) * FPS)) - sf < n})
    down_f = sorted({int(round(float(t) * FPS)) - sf for t in downbeats_sec if 0 < int(round(float(t) * FPS)) - sf < n})
    return beats_f, down_f


def _apply_camera_outro_mode(
    cam_s30: np.ndarray,
    outro_mode: str,
    *,
    hard_cuts: list[int] | None = None,
) -> np.ndarray:
    """对通过安全护盾后的 3D 相机轨迹施加短视频收尾协同：
      - `seamless_loop` : 末段 15~18 帧按五次多项式逐帧平滑闭环回首帧三维位姿与滚转角（首尾误差 < 1e-4）
      - `freeze_hold`   : 末段 15 帧平滑阻尼收敛至稳态构图，为重拍定格提供零拖影底片
    """
    mode = (outro_mode or "none").strip().lower()
    n = len(cam_s30)
    if mode not in ("seamless_loop", "freeze_hold") or n < 18:
        return cam_s30

    out = cam_s30.copy()
    cam_pos, tgt, _, _, _, fov = vmd_cam_to_three_basis(out)
    rolls = compute_true_screen_roll_rad(out)
    max_tail_seg = (n - 1 - max(hard_cuts)) if hard_cuts else n

    if mode == "seamless_loop":
        blend = min(18, max(6, min(n // 3, max_tail_seg)))
        u = np.linspace(0.0, 1.0, blend, dtype=np.float64)
        w = (u * u * u * (10.0 + u * (-15.0 + 6.0 * u)))[:, None]
        p_tail = cam_pos[-blend:] * (1.0 - w) + cam_pos[0:1] * w
        # 地板最低安全高度钳位（仅约束中间过渡帧，末帧严格对齐首帧闭环）
        min_safe_y = min(float(cam_pos[-blend, 1]), float(cam_pos[0, 1]), 1.5)
        if blend > 2:
            p_tail[:-1, 1] = np.maximum(p_tail[:-1, 1], max(0.8, min_safe_y))
        t_tail = tgt[-blend:] * (1.0 - w) + tgt[0:1] * w
        f_tail = fov[-blend:] * (1.0 - w[:, 0]) + fov[0] * w[:, 0]
        # 逐帧最短角差向量插值，确保末帧 roll[-1] 严格收敛至 rolls[0]
        diff_r = np.arctan2(np.sin(rolls[0] - rolls[-blend:]), np.cos(rolls[0] - rolls[-blend:]))
        r_tail = rolls[-blend:] + diff_r * w[:, 0]
        out[-blend:] = three_pose_to_vmd_cam(p_tail, t_tail, fov_deg=f_tail, roll_rad=r_tail)
    elif mode == "freeze_hold":
        blend = min(15, max(6, min(n // 3, max_tail_seg)))
        u = np.linspace(0.0, 1.0, blend, dtype=np.float64)
        w = (u * u * u * (10.0 + u * (-15.0 + 6.0 * u)))[:, None]
        anchor_i = n - 1
        p_tail = cam_pos[-blend:] * (1.0 - 0.65 * w) + cam_pos[anchor_i : anchor_i + 1] * (0.65 * w)
        t_tail = tgt[-blend:] * (1.0 - 0.65 * w) + tgt[anchor_i : anchor_i + 1] * (0.65 * w)
        f_tail = fov[-blend:] * (1.0 - 0.65 * w[:, 0]) + fov[anchor_i] * (0.65 * w[:, 0])
        r_tail = rolls[-blend:] * (1.0 - 0.85 * w[:, 0])
        out[-blend:] = three_pose_to_vmd_cam(p_tail, t_tail, fov_deg=f_tail, roll_rad=r_tail)
    return out


def _snap_edge_to_beats(
    edge: int,
    lo: int,
    hi: int,
    beats_f: list[int],
    downbeats_f: list[int],
) -> tuple[int, bool]:
    """在安全驻留范围 [lo, hi] 内将积木切镜边界磁吸至最近强拍（±14帧）或常规拍（±10帧）。"""
    cands_down = [b for b in downbeats_f if lo <= b <= hi and abs(b - edge) <= 14]
    if cands_down:
        return min(cands_down, key=lambda b: abs(b - edge)), True
    cands_beat = [b for b in beats_f if lo <= b <= hi and abs(b - edge) <= 10]
    if cands_beat:
        return min(cands_beat, key=lambda b: abs(b - edge)), True
    return edge, False


def _allocate_brick_windows(
    items: list[dict[str, Any]],
    skel: dict[str, Any],
    *,
    beats_f: list[int] | None = None,
    downbeats_f: list[int] | None = None,
    curtain_win: list[int] | None = None,
) -> list[dict[str, Any]]:
    """将积木列表映射为互不重叠且完整覆盖 `[0, n)` 的相对帧区间，并按动作动力学峰值做语义吸附。"""
    n = skel["total_frames"]
    k_cnt = len(items)
    if n < k_cnt:
        raise ValueError(f"时间窗口过短（共 {n} 帧），无法容纳 {k_cnt} 块积木")
    allocated: list[dict[str, Any]] = []

    range_re = re.compile(r"^(\d+(?:\.\d+)?)\s*[-~]\s*(\d+(?:\.\d+)?)$")
    matches = [range_re.match(it["slot"]) for it in items]
    if any(matches) and not all(matches):
        raise ValueError("禁止在 --plan 中混用精确秒数（如 0-4.5）与语义槽（如 mid），请统一写法")

    if all(matches):
        raw_spans: list[dict[str, Any]] = []
        for it, m in zip(items, matches):
            assert m is not None
            s0 = max(0, min(n - 1, int(round(float(m.group(1)) * FPS))))
            s1 = max(s0 + 1, min(n, int(round(float(m.group(2)) * FPS))))
            raw_spans.append({**it, "s0": s0, "s1": s1})
        raw_spans.sort(key=lambda x: x["s0"])
        cursor = 0
        for seg in raw_spans:
            if seg["s0"] > cursor:
                # 缝隙自动补 Establish_Full，杜绝全零坏帧
                allocated.append({
                    "slot": "gap_fill",
                    "spec": BRICK_CATALOG["Establish_Full"],
                    "raw": "Establish_Full",
                    "pitch_override": None,
                    "s0": cursor,
                    "s1": seg["s0"],
                })
            s0 = max(cursor, seg["s0"])
            s1 = max(s0 + 1, min(n, seg["s1"]))
            if s0 < n:
                allocated.append({**seg, "s0": s0, "s1": s1})
                cursor = s1
        if cursor < n:
            allocated.append({
                "slot": "tail_fill",
                "spec": BRICK_CATALOG["Establish_Full"],
                "raw": "Establish_Full",
                "pitch_override": None,
                "s0": cursor,
                "s1": n,
            })
        return allocated

    # 语义槽均分 + 末镜收尾控长（无谢幕窗时 1.8s~2.4s，有谢幕窗时放宽至最长 ~4.5s） + 动力学峰值微调吸附
    last_is_outro = (
        k_cnt >= 2
        and (n / FPS) >= 12.0
        and items[-1]["spec"].brick_id in ("Ending_Fairy_CU", "Pullback_Wide_Outro", "Contrast_Extreme_Wide_Outro")
    )
    has_curtain = bool(curtain_win and len(curtain_win) >= 2 and last_is_outro)
    if last_is_outro:
        max_outro_f = int(round(4.5 * FPS)) if has_curtain else int(round(2.5 * FPS))
        outro_f = (n - max(n - max_outro_f, int(curtain_win[0]))) if has_curtain else int(round(2.1 * FPS))
        body_end = max(int(round((k_cnt - 1) * 1.6 * FPS)), n - outro_f)
        body_end = min(n - int(round(1.6 * FPS)), body_end)
        edges = [int(round(i * body_end / (k_cnt - 1))) for i in range(k_cnt)] + [n]
    else:
        edges = [int(round(i * n / k_cnt)) for i in range(k_cnt + 1)]
    edges[0], edges[-1] = 0, n
    kin = skel["kinetics"]
    # 对中间带动力学偏好的积木微调边界以包裹局部发力峰（严守相邻积木最短驻留 min_dur_sec）
    for i in range(1, k_cnt):
        prev_spec: ShotBrickSpec = items[i - 1]["spec"]
        next_spec: ShotBrickSpec = items[i]["spec"]
        min_prev = max(24, int(math.ceil(prev_spec.min_dur_sec * FPS)))
        min_next = max(24, int(math.ceil(next_spec.min_dur_sec * FPS)))
        if last_is_outro and i == k_cnt - 1:
            if has_curtain:
                continue
            lo = max(edges[i - 1] + min_prev, n - int(round(2.5 * FPS)))
            hi = min(n - int(round(1.6 * FPS)), n - min_next)
        else:
            lo = max(edges[i - 1] + min_prev, edges[i] - 30)
            hi = min(edges[i + 1] - min_next, edges[i] + 30)
        if hi <= lo + 3:
            continue
        if next_spec.required_kinetic and next_spec.required_kinetic in kin:
            curve = kin[next_spec.required_kinetic]
            best_e, best_val = edges[i], -1.0
            for cand in range(lo, hi + 1, 3):
                val = float(np.mean(curve[cand : edges[i + 1]]))
                if val > best_val:
                    best_val, best_e = val, cand
            edges[i] = best_e
        elif prev_spec.required_kinetic and prev_spec.required_kinetic in kin:
            curve = kin[prev_spec.required_kinetic]
            best_e, best_val = edges[i], -1.0
            for cand in range(lo, hi + 1, 3):
                val = float(np.mean(curve[edges[i - 1] : cand]))
                if val > best_val:
                    best_val, best_e = val, cand
            edges[i] = best_e
        if beats_f or downbeats_f:
            snapped, did_snap = _snap_edge_to_beats(edges[i], lo, hi, beats_f or [], downbeats_f or [])
            if did_snap:
                edges[i] = snapped
                items[i]["beat_snapped"] = True

    for i, it in enumerate(items):
        allocated.append({**it, "s0": edges[i], "s1": edges[i + 1]})
    return allocated


def _evaluate_dp_argue(
    allocated: list[dict[str, Any]],
    skel: dict[str, Any],
    *,
    target_mode: str,
    explicit_director: bool,
    cues: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """合格摄影师审查：检查过密碎切、动作动力学严重失配、下肢大招切腿与 AI 稳像红线冲突。"""
    if not explicit_director:
        return [], []
    kin = skel["kinetics"]
    stunt_objs = {o["segment_index"]: o for o in (check_stunt_crop_objections(allocated, cues) if cues else [])}
    objections: list[dict[str, Any]] = []
    alt_plan_a: list[str] = []
    alt_plan_b: list[str] = []

    for idx, seg in enumerate(allocated):
        spec: ShotBrickSpec = seg["spec"]
        s0, s1 = seg["s0"], seg["s1"]
        dur = (s1 - s0) / FPS
        slot_lbl = seg["slot"] if seg["slot"] != "auto" else f"seg{idx + 1}"

        # 1. 过密碎切拦截
        if dur < spec.min_dur_sec - 0.15:
            objections.append({
                "segment_index": idx,
                "brick": spec.brick_id,
                "code": "SHOT_TOO_SHORT",
                "detail": f"第 {idx + 1} 块积木 `{spec.brick_id}` 仅分配到 {dur:.2f}s（低于最低驻留 {spec.min_dur_sec:.1f}s），镜头过于碎切眩晕。",
            })
            continue

        # 2. 动作动力学严重失配（含绝对能量地板防纯静止动作归一化虚高）
        if spec.required_kinetic and spec.required_kinetic in kin:
            req_k = spec.required_kinetic
            seg_score = float(np.mean(kin[req_k][s0:s1]))
            raw_floors = {
                "leg_power": float(kin.get("raw_leg_mean", 1.0)) < 0.03,
                "hand_detail": float(kin.get("raw_hand_mean", 1.0)) < 0.02,
                "spin_air": float(kin.get("raw_spin_mean", 1.0)) < 0.02,
            }
            eff_score = 0.0 if raw_floors.get(req_k, False) else seg_score
            if eff_score < spec.min_kinetic_score:
                hand_ok = (not raw_floors["hand_detail"]) and float(np.mean(kin["hand_detail"][s0:s1])) >= 0.35
                better = "Killing_Bust_Push" if hand_ok else "Idol_Cowboy"
                objections.append({
                    "segment_index": idx,
                    "brick": spec.brick_id,
                    "code": "KINETIC_MISMATCH",
                    "measured_score": round(eff_score, 3),
                    "required_score": spec.min_kinetic_score,
                    "detail": (
                        f"第 {idx + 1} 段（{s0 / FPS:.1f}s~{s1 / FPS:.1f}s）点名 `{spec.brick_id}`({spec.zh_name})，"
                        f"但该段 `{req_k}` 实测活跃度仅 {eff_score:.2f}（阈值 {spec.min_kinetic_score:.2f}），"
                        f"硬拍会显得静止呆板；建议改用 `{better}`。"
                    ),
                })
                alt_plan_a.append(f"{slot_lbl}:{better}")
                alt_plan_b.append(f"{slot_lbl}:Establish_Full")
                continue

        # 3. AI 稳像红线冲突（ai_ref 下强要高速子弹时间或希区柯克变焦）
        if target_mode == "ai_ref" and spec.brick_id in ("Bullet_Time_Orbit", "Vertigo_Punch"):
            objections.append({
                "segment_index": idx,
                "brick": spec.brick_id,
                "code": "AI_REF_INSTABILITY_RISK",
                "detail": f"当前为 `--target ai_ref`（喂 Seedance/Kling 稳像模式），`{spec.brick_id}` 会诱发 AI 背景拉伸或身份闪烁，建议降级为 `Chorus_Arc` / `Idol_Cowboy`。",
            })
            alt_plan_a.append(f"{slot_lbl}:Idol_Cowboy")
            alt_plan_b.append(f"{slot_lbl}:Establish_Full")
            continue

        # 4. 下肢大招禁切腿拦截（人工显式近景切掉高踢腿/腾空/深蹲）
        if idx in stunt_objs:
            objections.append(stunt_objs[idx])
            alt_plan_a.append(f"{slot_lbl}:Low_Power")
            alt_plan_b.append(f"{slot_lbl}:Establish_Full")
            continue

        alt_plan_a.append(f"{slot_lbl}:{spec.brick_id}")
        alt_plan_b.append(f"{slot_lbl}:{spec.brick_id}")

    proposals: list[dict[str, Any]] = []
    if objections:
        dur_total = skel["total_frames"] / FPS
        max_fit = max(1, int(dur_total // 2.1))
        if any(o["code"] == "SHOT_TOO_SHORT" for o in objections):
            if max_fit <= 1:
                rec_a = "intro:Establish_Full"
                rec_b = "intro:Idol_Cowboy"
            elif max_fit == 2:
                rec_a = "intro:Establish_Full | outro:Ending_Fairy_CU"
                rec_b = "intro:Idol_Cowboy | outro:Establish_Full"
            else:
                kept = alt_plan_a[: max_fit - 1] if alt_plan_a else ["intro:Establish_Full", "mid:Idol_Cowboy"]
                rec_a = " | ".join(kept + ["outro:Ending_Fairy_CU"])
                rec_b = "intro:Establish_Full | mid:Idol_Cowboy | outro:Ending_Fairy_CU"
        else:
            rec_a = " | ".join(alt_plan_a) if alt_plan_a else "intro:Establish_Full"
            rec_b = " | ".join(alt_plan_b) if alt_plan_b else "intro:Establish_Full | outro:Ending_Fairy_CU"
        proposals.append({
            "id": "dp_recommended",
            "title": "摄影师推荐替代方案（贴合动作能量与安全红线）",
            "plan": rec_a,
        })
        proposals.append({
            "id": "dp_conservative",
            "title": "稳妥保底方案（优先全身/七分稳像不出画）",
            "plan": rec_b,
        })
    return objections, proposals


def compose_camera(
    motion_vmd: Path | str,
    out_vmd: Path | str,
    *,
    pmx_path: Path | str | None = None,
    legacy_camera_vmd: Path | str | None = None,
    plan_str: str | None = None,
    genre: str = "kpop",
    strategy: str = "auto",
    edition: int = 0,
    aspect: str | float = "9:16",
    target_mode: str = "social",
    director_mode: str = "negotiate",
    force_director: bool = False,
    start_frame: int | None = None,
    end_frame: int | None = None,
    bank_path: Path | str | None = None,
    beats_json: Path | str | None = None,
    outro_mode: str = "none",
) -> dict[str, Any]:
    """积木化镜头编排主引擎：支持自动排单、导演口述搭积木、`DP Argue` 协商与人类大师 Bezier 注入。"""
    outro_norm = validate_camera_responsibility(motion_vmd, outro_mode)
    rig = read_pmx_rig_metrics(pmx_path)
    bones = read_vmd_bones(motion_vmd, bone_filter=FK_REQUIRED_BONES)
    if not bones and read_vmd_cameras(motion_vmd):
        raise ValueError(f"RESPONSIBILITY_REJECTED [cadence-cam]: 输入 VMD ({Path(motion_vmd).name}) 为纯相机镜头文件（0 骨骼帧），不能作为人体动作编排新镜头；老镜头体检或竖屏重构请改调 diagnose / retarget")
    skel = reconstruct_skeleton_trajectory(bones, rig, start_frame=start_frame, end_frame=end_frame)
    sf, ef = skel["start_frame"], skel["end_frame"]
    n = skel["total_frames"]
    dur_total = n / FPS
    asp = parse_aspect_ratio(aspect)

    explicit_director = bool(plan_str and plan_str.strip())
    resolved_strategy = resolve_strategy_id(strategy)
    strategy_profile: CameraStrategyProfile | None = None
    if explicit_director:
        raw_items = _parse_plan_string(str(plan_str))
    elif resolved_strategy != "auto":
        strategy_profile, raw_items = build_strategy_brick_items(resolved_strategy, n, edition=edition)
    elif dur_total > 18.0:
        auto_strat = recommend_strategy_for_genre(genre, target_mode=target_mode)
        resolved_strategy = auto_strat
        strategy_profile, raw_items = build_strategy_brick_items(auto_strat, n, edition=edition)
    else:
        # 自动排单：17~18s 快歌采用 6 镜紧凑对偶编排（标杆 1 pullback_wide 近起远收 / 标杆 2 远起近收）
        g_alias = {"guofeng_shenyun": "guofeng", "lyrical_grace": "lyrical", "acg_idol": "acg", "pop_street": "kpop"}
        g_low = g_alias.get(genre.strip().lower(), genre.strip().lower())
        if dur_total >= 17.0 and g_low in ("kpop", "jazz", "hiphop"):
            if outro_norm == "pullback_wide":
                chosen = ["Killing_Bust_Push", "Idol_Cowboy", "Low_Power", "Killing_Bust_Push", "Idol_Cowboy", "Pullback_Wide_Outro"]
            else:
                chosen = ["Establish_Full", "Idol_Cowboy", "Low_Power", "Killing_Bust_Push", "Idol_Cowboy", "Ending_Fairy_CU"]
        else:
            base_seq = list(GENRE_DEFAULT_PLANS.get(g_low, GENRE_DEFAULT_PLANS["kpop"]))
            max_bricks = max(1, min(len(base_seq), int(max(1.0, dur_total // 3.4))))
            if max_bricks == 1:
                chosen = [base_seq[0]]
            elif max_bricks == 2:
                chosen = [base_seq[0], base_seq[-1]]
            else:
                chosen = [base_seq[0]] + base_seq[1 : max_bricks - 1] + [base_seq[-1]]
        raw_items = [{"slot": "auto", "spec": BRICK_CATALOG[b], "raw": b, "pitch_override": None} for b in chosen]

    if not explicit_director:
        raw_items = reconcile_outro_brick_items(raw_items, outro_norm, resolved_strategy, BRICK_CATALOG)

    beats_f, downbeats_f = _load_beats_frames(beats_json, sf, n)
    cues = scan_rehearsal_cues(skel, beats_json=beats_json)
    allocated = _allocate_brick_windows(
        raw_items, skel, beats_f=beats_f, downbeats_f=downbeats_f, curtain_win=cues.get("curtain_call_window_frames"),
    )
    if strategy_profile is not None:
        allocated = anchor_stunt_windows(allocated, skel)

    cut_style = strategy_profile.cut_style if strategy_profile is not None else "hard"
    allocated, reconcile_stats = reconcile_shots_with_cues(
        allocated, skel, cues,
        beats_f=beats_f, downbeats_f=downbeats_f,
        explicit_director=explicit_director, cut_style=cut_style, target_mode=target_mode,
    )

    # 合格摄影师 DP Argue 协商关卡
    objections, proposals = _evaluate_dp_argue(
        allocated, skel, target_mode=target_mode, explicit_director=explicit_director, cues=cues,
    )
    if objections and (director_mode == "negotiate") and (not force_director):
        return {
            "ok": False,
            "verdict": "dp_argue",
            "command": "compose",
            "message": "摄影师对当前积木指令提出专业异议（追加 --force-director 可强制按导演原意出片）",
            "objections": objections,
            "counter_proposals": proposals,
            "fix_hint": f"可采纳摄影师推荐方案: --plan \"{proposals[0]['plan']}\" ，或追加 --force-director 强制执行",
            "window": {"start_frame": sf, "end_frame": ef, "total_frames": n},
        }

    # 读取离线人类大神先验库与可选原厂老镜头（严格保留其硬切列表）
    bank = load_camera_bank(bank_path or get_default_bank_path())
    legacy_s30: np.ndarray | None = None
    legacy_cuts: list[int] = []
    needs_legacy = any(seg["spec"].rig_move == "legacy" for seg in allocated)
    if needs_legacy and not (legacy_camera_vmd and Path(legacy_camera_vmd).is_file()):
        raise ValueError("使用了 Keep_Legacy_Slice 积木，必须同时传入有效的 --legacy-camera <原相机.vmd>")
    if legacy_camera_vmd and Path(legacy_camera_vmd).is_file():
        legacy_s30, legacy_cuts = sample_camera_30fps(read_vmd_cameras(legacy_camera_vmd), sf, ef)

    cam_full = np.zeros((n, 8), dtype=np.float64)
    hard_cuts: list[int] = []
    interp_map: dict[int, bytes] = {}
    shot_plan_report: list[dict[str, Any]] = []
    kin = skel["kinetics"]

    for idx, seg in enumerate(allocated):
        spec: ShotBrickSpec = seg["spec"]
        s0, s1 = seg["s0"], seg["s1"]
        dur_s = (s1 - s0) / FPS
        k_vec = (
            float(np.mean(kin["leg_power"][s0:s1])),
            float(np.mean(kin["hand_detail"][s0:s1])),
            float(np.mean(kin["spin_air"][s0:s1])),
        )
        g_req = genre.lower()
        m_style = retrieve_master_style(
            spec.brick_id, dur_s, k_vec, bank,
            genre=("guofeng" if (resolved_strategy == "poetic_scroll" or g_req in ("guofeng", "guofeng_shenyun")) else g_req),
        )

        if spec.rig_move == "legacy" and legacy_s30 is not None:
            seg_leg = legacy_s30[s0:s1].copy()
            if target_mode == "ai_ref" and len(seg_leg) > 0:
                lpos, ltgt, _, _, _, lfov = vmd_cam_to_three_basis(seg_leg)
                lroll = compute_true_screen_roll_rad(seg_leg)
                max_r = math.radians(1.8)
                lroll_safe = max_r * np.tanh(lroll / max(max_r, 1e-4))
                seg_leg = three_pose_to_vmd_cam(lpos, ltgt, fov_deg=lfov, roll_rad=lroll_safe)
            cam_full[s0:s1] = seg_leg
            if target_mode == "social":
                for lc in legacy_cuts:
                    if s0 < lc < s1:
                        hard_cuts.append(lc)
        else:
            # 相邻非特写/非收尾镜头交替施加轻量正反打水平偏角，奇数 edition 自动镜像水平象限实现同舞正交
            az_mirror = -1.0 if (int(edition) % 2 == 1) else 1.0
            is_outro_brick = spec.brick_id in ("Ending_Fairy_CU", "Pullback_Wide_Outro", "Contrast_Extreme_Wide_Outro")
            alt_yaw = (12.0 if (idx % 2 == 0) else -12.0) * az_mirror if (not explicit_director and idx > 0 and not is_outro_brick and spec.focus not in ("face_cu", "hands_face")) else 0.0
            cam_full[s0:s1] = synthesize_brick_segment(
                spec, skel, s0, s1,
                aspect=asp, target_mode=target_mode, master_style=m_style,
                pitch_override_deg=seg.get("pitch_override"), yaw_offset_deg=alt_yaw, azimuth_mirror=az_mirror,
            )

        for fi in range(s0, s1):
            interp_map[fi] = m_style["interp24"]

        if idx > 0:
            use_hard_cut = (target_mode != "ai_ref") and (not seg.get("suppress_hard_cut")) and (
                bool(spec.force_hard_cut)
                or (strategy_profile is None)
                or (strategy_profile.cut_style == "hard")
            )
            if use_hard_cut:
                hard_cuts.append(s0)
            else:
                # 零硬切 / 丝滑长镜头：在球坐标轨道弧线上做五次多项式过渡（绕人弧线永不穿胸且零寄生滚转）
                blend = min(12, (s1 - s0) // 3, (allocated[idx - 1]["s1"] - allocated[idx - 1]["s0"]) // 3)
                blend_camera_transition_spherical(cam_full, s0, blend)

        shot_plan_report.append({
            "index": idx,
            "brick_id": spec.brick_id,
            "zh_name": spec.zh_name,
            "start_frame": sf + s0,
            "end_frame": sf + s1 - 1,
            "duration_sec": round(dur_s, 2),
            "master_style_source": m_style["source"],
            "kinetics_mean": {
                "leg_power": round(k_vec[0], 3),
                "hand_detail": round(k_vec[1], 3),
                "spin_air": round(k_vec[2], 3),
            },
        })

    # 工业级三级防穿帮几何护盾（个人空间胶囊斥力 + 近裁面地板软垫 + 段内双向阻尼）
    shielded, shield_stats = apply_collision_and_floor_shield(
        cam_full, skel, hard_cuts=hard_cuts, smooth_alpha=0.25 if target_mode == "ai_ref" else 0.34,
    )
    shielded = _apply_camera_outro_mode(shielded, outro_norm, hard_cuts=hard_cuts)
    beats_actually_snapped = any(bool(seg.get("beat_snapped")) for seg in allocated)

    rig_baked = rig.source != "standard_tda"
    kfs = _cam_array_to_keyframes(shielded, sf, hard_cuts=hard_cuts, sample_step=3, interp_by_frame=interp_map)
    write_info = write_camera_vmd(kfs, out_vmd, rig_baked=rig_baked)

    plan_json_path = Path(out_vmd).with_suffix(".shotplan.json")
    plan_payload = {
        "schema": "cadence_cam_plan_v1",
        "aspect": str(aspect),
        "target_mode": target_mode,
        "strategy": resolved_strategy,
        "edition": int(edition),
        "outro_mode": str(outro_mode),
        "beats_aligned": beats_actually_snapped,
        "rig": rig.to_dict(),
        "window": {"start_frame": sf, "end_frame": ef, "total_frames": n},
        "shots": shot_plan_report,
        "action_cues": summarize_cues_for_report(cues, sf),
        "reconcile_stats": reconcile_stats,
        "shield_stats": shield_stats,
    }
    plan_json_path.write_text(json.dumps(plan_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "verdict": "forced_director" if (objections and force_director) else "approved",
        "command": "compose",
        "out_vmd": write_info["path"],
        "shotplan_json": str(plan_json_path.resolve()),
        "eof_ok": write_info["eof_ok"],
        "keyframes": write_info["cameras"],
        "aspect": str(aspect),
        "target_mode": target_mode,
        "strategy": resolved_strategy,
        "edition": int(edition),
        "outro_mode": str(outro_mode),
        "beats_aligned": beats_actually_snapped,
        "rig": rig.to_dict(),
        "window": {"start_frame": sf, "end_frame": ef, "total_frames": n},
        "shots": shot_plan_report,
        "action_cues": summarize_cues_for_report(cues, sf),
        "reconcile_stats": reconcile_stats,
        "shield_stats": shield_stats,
        "warnings": objections if force_director else [],
    }
