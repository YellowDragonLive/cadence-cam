"""彩排场记单协议 (`cadence_cues.v1`)、动作-镜头匈牙利最优换位与下肢大招禁切腿硬护栏。"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from cadence_cam.bricks import BRICK_CATALOG, ShotBrickSpec

FPS = 30.0
LOWER_FOCUSES = frozenset({"full_body", "footwork", "thigh_hip"})
UPPER_FOCUSES = frozenset({"face_cu", "hands_face", "waist_up"})
CROP_RISK_FOCUSES = frozenset({"face_cu", "hands_face", "waist_up", "cowboy"})
OUTRO_BRICK_IDS = frozenset({"Ending_Fairy_CU", "Pullback_Wide_Outro", "Contrast_Extreme_Wide_Outro"})


def _extract_runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """提取布尔数组中长度 >= min_len 的连续 True 半开区间 `[s0, s1)`。"""
    if len(mask) == 0 or not np.any(mask):
        return []
    diff = np.diff(np.concatenate(([False], mask.astype(bool), [False])).astype(np.int8))
    return [(int(s), int(e)) for s, e in zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)) if int(e - s) >= min_len]


def load_external_cues(beats_json: Path | str | None, sf: int, n: int) -> dict[str, Any]:
    """读取 `cadence_beats.v1` / `cadence_cues.v1` JSON，转换为相对 `sf` 的局部帧结构。"""
    empty: dict[str, Any] = {"delivery_profile": None, "phrase_cuts_frames": [], "curtain_call_window_frames": None, "action_cues": []}
    if not beats_json or not Path(beats_json).is_file():
        return empty
    try:
        data = json.loads(Path(beats_json).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return empty
    if not isinstance(data, dict):
        return empty

    phrase_cuts = sorted({int(round(float(f))) - sf for f in (data.get("phrase_cuts_frames") or []) if 0 < int(round(float(f))) - sf < n})
    curtain_win: list[int] | None = None
    raw_curtain = data.get("curtain_call_window_frames")
    if isinstance(raw_curtain, (list, tuple)) and len(raw_curtain) >= 2:
        c0, c1 = max(0, min(n, int(round(float(raw_curtain[0]))) - sf)), max(0, min(n, int(round(float(raw_curtain[1]))) - sf))
        if c1 > c0:
            curtain_win = [c0, c1]

    ext_cues: list[dict[str, Any]] = []
    for item in data.get("action_cues") or []:
        if not isinstance(item, dict):
            continue
        if "start_frame" in item and "end_frame" in item:
            s0 = max(0, min(n, int(round(float(item["start_frame"]))) - sf))
            s1 = max(0, min(n, int(round(float(item["end_frame"]))) - sf))
        elif "start_sec" in item and "end_sec" in item:
            s0 = max(0, min(n, int(round(float(item["start_sec"]) * FPS)) - sf))
            s1 = max(0, min(n, int(round(float(item["end_sec"]) * FPS)) - sf))
        else:
            continue
        if s1 <= s0:
            continue
        peak_raw = item.get("peak_frame")
        peak_f = max(s0, min(s1 - 1, int(round(float(peak_raw))) - sf)) if peak_raw is not None else (s0 + s1) // 2
        ext_cues.append({
            "start_frame": s0, "end_frame": s1,
            "kind": str(item.get("kind") or "lower_body_stunt"),
            "subkind": str(item.get("subkind") or "external"),
            "peak_frame": peak_f,
            "min_framing": str(item.get("min_framing") or "full_legs"),
            "score": round(float(1.0 if item.get("score") is None else item["score"]), 3),
        })

    return {
        "delivery_profile": data.get("delivery_profile"),
        "phrase_cuts_frames": phrase_cuts,
        "curtain_call_window_frames": curtain_win,
        "action_cues": ext_cues,
    }


def scan_rehearsal_cues(skel: dict[str, Any], *, beats_json: Path | str | None = None) -> dict[str, Any]:
    """合并外部场记单与 30fps 内生骨骼扫描，生成 `cadence_cues.v1` 结构。"""
    sf, n = int(skel["start_frame"]), int(skel["total_frames"])
    hip_y = max(float(skel["rig"].hip_y), 1.0)
    kin = skel["kinetics"]
    ext = load_external_cues(beats_json, sf, n)

    foot_lift = np.asarray(kin.get("foot_lift_max", np.zeros(n, dtype=np.float64)), dtype=np.float64)
    both_air = np.asarray(kin.get("both_feet_air", np.zeros(n, dtype=np.float64)), dtype=np.float64)
    hip_drop = np.asarray(kin.get("hip_drop_ratio", np.ones(n, dtype=np.float64)), dtype=np.float64)
    hand_det = np.asarray(kin.get("hand_detail", np.zeros(n, dtype=np.float64)), dtype=np.float64)
    spin_air = np.asarray(kin.get("spin_air", np.zeros(n, dtype=np.float64)), dtype=np.float64)

    kick_m, air_m, drop_m = foot_lift >= 0.28 * hip_y, both_air >= 0.12 * hip_y, hip_drop <= 0.70
    stunt_spans: list[dict[str, Any]] = []
    for s0, s1 in _extract_runs(kick_m | air_m | drop_m, min_len=4):
        kv, av, dv = foot_lift[s0:s1] / hip_y, both_air[s0:s1] / hip_y, np.maximum(0.0, 1.0 - hip_drop[s0:s1])
        scores = {
            "high_kick": float(np.max(kv)) if np.any(kick_m[s0:s1]) else 0.0,
            "air_jump": float(np.max(av)) * 2.2 if np.any(air_m[s0:s1]) else 0.0,
            "floor_drop": float(np.max(dv)) * 1.4 if np.any(drop_m[s0:s1]) else 0.0,
        }
        subkind = max(scores, key=lambda k: scores[k])
        peak_arr = kv if subkind == "high_kick" else (av if subkind == "air_jump" else dv)
        stunt_spans.append({
            "start_frame": max(0, s0 - 10), "end_frame": min(n, s1 + 12),
            "kind": "lower_body_stunt", "subkind": subkind,
            "peak_frame": s0 + int(np.argmax(peak_arr)),
            "min_framing": "full_legs", "score": round(max(scores.values()), 3),
        })

    stunt_spans.extend(dict(c) for c in ext["action_cues"] if c["kind"] == "lower_body_stunt")
    stunt_spans.sort(key=lambda x: x["start_frame"])
    merged_stunts: list[dict[str, Any]] = []
    for sp in stunt_spans:
        if merged_stunts and sp["start_frame"] - merged_stunts[-1]["end_frame"] < 12:
            prev = merged_stunts[-1]
            prev["end_frame"] = max(prev["end_frame"], sp["end_frame"])
            if sp["score"] > prev["score"]:
                prev["subkind"], prev["peak_frame"], prev["score"] = sp["subkind"], sp["peak_frame"], sp["score"]
        else:
            merged_stunts.append(sp)

    stunt_mask = np.zeros(n, dtype=bool)
    for sp in merged_stunts:
        stunt_mask[sp["start_frame"] : sp["end_frame"]] = True

    action_cues: list[dict[str, Any]] = list(merged_stunts)
    if float(kin.get("raw_hand_mean", 0.0)) >= 0.03:
        hand_m = (~stunt_mask) & (foot_lift < 0.16 * hip_y) & (hand_det >= 0.42)
        for s0, s1 in _extract_runs(hand_m, min_len=12):
            action_cues.append({
                "start_frame": s0, "end_frame": s1, "kind": "hands_face_micro", "subkind": "hand_gesture",
                "peak_frame": s0 + int(np.argmax(hand_det[s0:s1])), "min_framing": "hands_face",
                "score": round(float(np.max(hand_det[s0:s1])), 3),
            })

    if float(kin.get("raw_spin_mean", 0.0)) >= 0.02:
        for s0, s1 in _extract_runs(spin_air >= 0.55, min_len=6):
            action_cues.append({
                "start_frame": s0, "end_frame": s1, "kind": "fast_spin", "subkind": "spin",
                "peak_frame": s0 + int(np.argmax(spin_air[s0:s1])), "min_framing": "waist_up",
                "score": round(float(np.max(spin_air[s0:s1])), 3),
            })

    action_cues.extend(dict(c) for c in ext["action_cues"] if c["kind"] != "lower_body_stunt")
    action_cues.sort(key=lambda x: (x["start_frame"], x["kind"]))

    # 若未传外部谢幕窗且总长 >= 8s，扫描末尾 <= 5s 内直达末帧且 >= 1.5s 的原地收势段
    curtain_win = ext["curtain_call_window_frames"]
    if (
        curtain_win is None
        and n >= 240
        and all(k in skel for k in ("hip", "l_foot", "r_foot"))
    ):
        sc_h = max(float(skel["rig"].height_scale), 0.2)
        hip_arr = np.asarray(skel["hip"], dtype=np.float64)
        lf_arr = np.asarray(skel["l_foot"], dtype=np.float64)
        rf_arr = np.asarray(skel["r_foot"], dtype=np.float64)
        hip_xz_vel = np.linalg.norm(np.diff(hip_arr[:, [0, 2]], axis=0, prepend=hip_arr[:1, [0, 2]]), axis=-1)
        lf_xz_vel = np.linalg.norm(np.diff(lf_arr[:, [0, 2]], axis=0, prepend=lf_arr[:1, [0, 2]]), axis=-1)
        rf_xz_vel = np.linalg.norm(np.diff(rf_arr[:, [0, 2]], axis=0, prepend=rf_arr[:1, [0, 2]]), axis=-1)
        foot_xz_vel = np.maximum(lf_xz_vel, rf_xz_vel)
        still_m = (foot_lift < 0.12 * hip_y) & (hip_xz_vel < 0.06 * sc_h) & (foot_xz_vel < 0.06 * sc_h)

        tail_s0 = max(0, n - 150)
        tail_still = still_m[tail_s0:n].copy()
        t_len = len(tail_still)
        idx_t = 0
        while idx_t < t_len:
            if not tail_still[idx_t]:
                j_t = idx_t
                while j_t < t_len and not tail_still[j_t]:
                    j_t += 1
                if idx_t > 0 and j_t < t_len and (j_t - idx_t) <= 4:
                    tail_still[idx_t:j_t] = True
                idx_t = j_t
            else:
                idx_t += 1
        if t_len >= 45 and int(np.sum(tail_still[-8:])) >= 5:
            last_true = t_len - 1
            while last_true >= 0 and not tail_still[last_true]:
                last_true -= 1
            if (t_len - 1 - last_true) <= 3:
                c0_rel = last_true
                while c0_rel > 0 and tail_still[c0_rel - 1]:
                    c0_rel -= 1
                if (t_len - c0_rel) >= 45:
                    curtain_win = [tail_s0 + c0_rel, n]

    return {
        "cues_schema": "cadence_cues.v1",
        "delivery_profile": ext["delivery_profile"],
        "phrase_cuts_frames": ext["phrase_cuts_frames"],
        "curtain_call_window_frames": curtain_win,
        "stunt_mask": stunt_mask,
        "action_cues": action_cues,
    }


def _snap_split_before_stunt(k0: int, lo: int, beats_f: list[int], downbeats_f: list[int]) -> int:
    """在 [lo, k0] 内将拆分点磁吸至 k0 之前最近的强拍（<=14帧）或常规拍（<=10帧）。"""
    c_down = [b for b in downbeats_f if lo <= b <= k0 and (k0 - b) <= 14]
    if c_down:
        return max(c_down)
    c_beat = [b for b in beats_f if lo <= b <= k0 and (k0 - b) <= 10]
    return max(c_beat) if c_beat else k0


def reconcile_shots_with_cues(
    allocated: list[dict[str, Any]],
    skel: dict[str, Any],
    cues: dict[str, Any],
    *,
    beats_f: list[int] | None = None,
    downbeats_f: list[int] | None = None,
    explicit_director: bool = False,
    cut_style: str = "hard",
    target_mode: str = "social",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """按彩排场记单对自动排镜执行边界对齐、匈牙利最优换位、大招禁切腿硬护栏与深弯腰保护。"""
    stats: dict[str, Any] = {
        "reconciled": False, "curtain_aligned": False, "phrase_snaps": 0,
        "swaps": 0, "stunt_splits": 0, "stunt_upgrades": 0, "bend_downgrades": 0,
    }
    if explicit_director or not allocated:
        return allocated, stats

    segs = [dict(seg) for seg in allocated]
    n, hip_y, sc_h = int(skel["total_frames"]), max(float(skel["rig"].hip_y), 1.0), float(skel["rig"].height_scale)
    kin = skel["kinetics"]
    raw_sm = cues.get("stunt_mask")
    stunt_mask = np.asarray(raw_sm, dtype=bool) if raw_sm is not None else np.zeros(n, dtype=bool)
    foot_lift = np.asarray(kin.get("foot_lift_max", np.zeros(n, dtype=np.float64)), dtype=np.float64)
    raw_hand = float(kin.get("raw_hand_mean", 0.0))
    raw_leg = float(kin.get("raw_leg_mean", 0.0))
    raw_spin = float(kin.get("raw_spin_mean", 0.0))

    hand_mask = np.zeros(n, dtype=bool)
    for c in cues.get("action_cues") or []:
        if c.get("kind") == "hands_face_micro":
            hand_mask[int(c["start_frame"]) : int(c["end_frame"])] = True

    # ① 谢幕窗与换句边界对齐（放宽尾镜对齐上限至 ~4.5s 舞台谢幕窗，并保障前置段 min_dur_sec）
    curtain_win = cues.get("curtain_call_window_frames")
    if curtain_win and len(segs) >= 2 and segs[-1]["spec"].brick_id in OUTRO_BRICK_IDS:
        max_outro_cover = int(round(4.5 * FPS))
        min_last = max(24, int(math.ceil(segs[-1]["spec"].min_dur_sec * FPS)))
        hi = segs[-1]["s1"] - min_last
        min_durs = [max(24, int(math.ceil(s["spec"].min_dur_sec * FPS))) for s in segs[:-1]]
        min_total_body = segs[0]["s0"] + sum(min_durs)
        if min_total_body <= hi:
            raw_target = max(int(curtain_win[0]), segs[-1]["s1"] - max_outro_cover)
            new_e = max(min_total_body, min(hi, raw_target))
            # 若目标边界早于倒数第二镜的最短终点，按顺序向上游压缩前置镜（严守各自 min_dur_sec）
            need_end = new_e
            for k in range(len(segs) - 2, 0, -1):
                if segs[k]["s0"] <= need_end - min_durs[k]:
                    break
                segs[k]["s0"] = need_end - min_durs[k]
                segs[k - 1]["s1"] = segs[k]["s0"]
                need_end = segs[k]["s0"]
            segs[-2]["s1"], segs[-1]["s0"], stats["curtain_aligned"] = new_e, new_e, True

    phrase_cuts = cues.get("phrase_cuts_frames") or []
    for i in range(1, len(segs)):
        if not phrase_cuts or (stats["curtain_aligned"] and i == len(segs) - 1):
            continue
        lo = segs[i - 1]["s0"] + max(24, int(math.ceil(segs[i - 1]["spec"].min_dur_sec * FPS)))
        hi = segs[i]["s1"] - max(24, int(math.ceil(segs[i]["spec"].min_dur_sec * FPS)))
        edge = segs[i]["s0"]
        cands = [pf for pf in phrase_cuts if lo <= pf <= hi and abs(pf - edge) <= 12]
        if cands:
            best_pf = min(cands, key=lambda pf: abs(pf - edge))
            if best_pf != edge:
                segs[i - 1]["s1"], segs[i]["s0"] = best_pf, best_pf
                stats["phrase_snaps"] += 1

    # ② 中段积木匈牙利最优换位
    if len(segs) >= 4:
        mid_idx = list(range(1, len(segs) - 1))
        mid_foc = [segs[idx]["spec"].focus for idx in mid_idx]
        hand_vs = [float(np.mean(kin["hand_detail"][segs[k]["s0"] : segs[k]["s1"]])) if segs[k]["s1"] > segs[k]["s0"] else 0.0 for k in mid_idx]
        leg_vs = [float(np.mean(kin["leg_power"][segs[k]["s0"] : segs[k]["s1"]])) if segs[k]["s1"] > segs[k]["s0"] else 0.0 for k in mid_idx]
        has_contrast = (
            any(f in LOWER_FOCUSES for f in mid_foc) and any(f in UPPER_FOCUSES for f in mid_foc)
            and raw_hand >= 0.03 and raw_leg >= 0.03
            and (max(hand_vs) - min(hand_vs) >= 0.15 or max(leg_vs) - min(leg_vs) >= 0.15)
        )
        if bool(np.any(stunt_mask)) or has_contrast:
            m = len(mid_idx)
            mat = np.zeros((m, m), dtype=np.float64)
            for i, w_idx in enumerate(mid_idx):
                s0, s1 = segs[w_idx]["s0"], segs[w_idx]["s1"]
                st_r = float(np.mean(stunt_mask[s0:s1])) if s1 > s0 else 0.0
                pk_r = float(np.max(foot_lift[s0:s1]) / hip_y) if s1 > s0 else 0.0
                lg_m = float(np.mean(kin["leg_power"][s0:s1])) if s1 > s0 else 0.0
                hd_m = float(np.mean(kin["hand_detail"][s0:s1])) if (s1 > s0 and raw_hand >= 0.02) else 0.0
                sp_m = float(np.mean(kin["spin_air"][s0:s1])) if (s1 > s0 and raw_spin >= 0.02) else 0.0
                ph_r = float(np.mean(hand_mask[s0:s1])) if s1 > s0 else 0.0
                for j, b_idx in enumerate(mid_idx):
                    foc = segs[b_idx]["spec"].focus
                    if foc in LOWER_FOCUSES:
                        sc = 3.8 * st_r + 1.4 * pk_r + 0.8 * lg_m - 0.9 * ph_r
                    elif foc in UPPER_FOCUSES:
                        sc = -6.5 * st_r + 2.2 * hd_m * (1.0 - st_r)
                    else:
                        sc = -2.0 * st_r + 0.6 * hd_m + 0.4 * sp_m
                    mat[i, j] = sc + (0.15 if i == j else 0.0)
            row_ind, col_ind = linear_sum_assignment(-mat)
            if any(int(r) != int(c) for r, c in zip(row_ind, col_ind)):
                had_adj_dup = any(
                    segs[k]["spec"].brick_id == segs[k - 1]["spec"].brick_id
                    for k in range(1, len(segs))
                )
                orig = [(segs[mid_idx[j]]["spec"], segs[mid_idx[j]]["raw"], segs[mid_idx[j]].get("pitch_override")) for j in range(m)]
                for r, c in zip(row_ind, col_ind):
                    if int(r) != int(c):
                        stats["swaps"] += 1
                    tgt = segs[mid_idx[int(r)]]
                    tgt["spec"], tgt["raw"], tgt["pitch_override"] = orig[int(c)]
                # 若原排单相邻不重复，换位后出现相邻同积木则在 mid_idx 内局部修复去重
                if not had_adj_dup:
                    for _ in range(2):
                        fixed_any = False
                        for pos in range(1, len(segs)):
                            if segs[pos]["spec"].brick_id != segs[pos - 1]["spec"].brick_id:
                                continue
                            target_k = pos if pos in mid_idx else (pos - 1 if (pos - 1) in mid_idx else -1)
                            if target_k < 0:
                                continue
                            b_cur = segs[target_k]["spec"].brick_id
                            for alt_k in mid_idx:
                                if alt_k == target_k:
                                    continue
                                b_alt = segs[alt_k]["spec"].brick_id
                                if b_alt == b_cur:
                                    continue
                                ok_t = (target_k == 0 or segs[target_k - 1]["spec"].brick_id != b_alt) and (
                                    target_k + 1 >= len(segs) or segs[target_k + 1]["spec"].brick_id != b_alt
                                )
                                ok_a = (alt_k == 0 or segs[alt_k - 1]["spec"].brick_id != b_cur) and (
                                    alt_k + 1 >= len(segs) or segs[alt_k + 1]["spec"].brick_id != b_cur
                                )
                                if ok_t and ok_a:
                                    segs[target_k]["spec"], segs[alt_k]["spec"] = segs[alt_k]["spec"], segs[target_k]["spec"]
                                    segs[target_k]["raw"], segs[alt_k]["raw"] = segs[alt_k]["raw"], segs[target_k]["raw"]
                                    segs[target_k]["pitch_override"], segs[alt_k]["pitch_override"] = (
                                        segs[alt_k].get("pitch_override"),
                                        segs[target_k].get("pitch_override"),
                                    )
                                    fixed_any = True
                                    break
                        if not fixed_any:
                            break

    # ③ 大招禁切腿硬护栏（100% 兜底）
    guarded: list[dict[str, Any]] = []
    bf_list, df_list = beats_f or [], downbeats_f or []
    for idx_seg, seg in enumerate(segs):
        spec: ShotBrickSpec = seg["spec"]
        s0, s1 = seg["s0"], seg["s1"]
        if spec.focus in CROP_RISK_FOCUSES and s1 > s0 and int(np.sum(stunt_mask[s0:s1])) >= 6:
            k0 = s0 + int(np.argmax(stunt_mask[s0:s1]))
            if cut_style == "hard" and target_mode != "ai_ref" and (k0 - s0) >= 48:
                split_f = _snap_split_before_stunt(k0, s0 + 48, bf_list, df_list)
                if (s1 - split_f) >= 48:
                    guarded.append({**seg, "s0": s0, "s1": split_f})
                    guarded.append({
                        **seg, "slot": f"{seg.get('slot', 'auto')}_stunt", "spec": BRICK_CATALOG["Low_Power"],
                        "raw": "Low_Power", "pitch_override": None, "s0": split_f, "s1": s1,
                    })
                    stats["stunt_splits"] += 1
                    continue
            if cut_style == "hard" and target_mode != "ai_ref":
                fb = "Low_Power"
            elif str(seg.get("slot", "")).startswith("poetic_scroll"):
                prev_bid = guarded[-1]["spec"].brick_id if guarded else ""
                next_bid = segs[idx_seg + 1]["spec"].brick_id if idx_seg + 1 < len(segs) else ""
                fb_pool = ("Scroll_Thirds_Lead", "Lyrical_Parallax", "Establish_Full")
                fb = next(
                    (b for b in fb_pool if b != prev_bid and b != next_bid),
                    next((b for b in fb_pool if b != prev_bid), "Scroll_Thirds_Lead"),
                )
            else:
                fb = "Establish_Full"
            guarded.append({**seg, "spec": BRICK_CATALOG[fb], "raw": fb, "pitch_override": None})
            stats["stunt_upgrades"] += 1
        else:
            guarded.append(seg)

    # ④ 通用深弯腰禁怼脸保护（扩展至所有非特技 face_cu / hands_face 积木）
    for seg in guarded:
        spec = seg["spec"]
        s0_c, s1_c = seg["s0"], seg["s1"]
        if s1_c > s0_c and spec.focus in ("face_cu", "hands_face") and spec.brick_id not in ("Hand_Frame_Intro", "Whip_Orbit_Snap_CU"):
            min_fh = float(np.min(skel["face"][s0_c:s1_c, 1] - skel["hip"][s0_c:s1_c, 1]))
            min_hf_y = float(np.min(skel["head_forward"][s0_c:s1_c, 1])) if "head_forward" in skel else 0.0
            if min_fh < 4.3 * sc_h or min_hf_y < -0.52:
                fb = "Establish_Full" if int(np.sum(stunt_mask[s0_c:s1_c])) >= 6 else "Idol_Cowboy"
                seg["spec"], seg["raw"] = BRICK_CATALOG[fb], fb
                stats["bend_downgrades"] += 1

    stats["reconciled"] = any(bool(stats[k]) for k in ("curtain_aligned", "phrase_snaps", "swaps", "stunt_splits", "stunt_upgrades", "bend_downgrades"))
    return guarded, stats


def check_stunt_crop_objections(allocated: list[dict[str, Any]], cues: dict[str, Any]) -> list[dict[str, Any]]:
    """人工显式 `--plan` 时检查胸脸近景是否腰斩下肢大招，生成 `LOWER_BODY_STUNT_CROPPED` 异议。"""
    stunt_mask = cues.get("stunt_mask")
    if stunt_mask is None or not np.any(stunt_mask):
        return []
    objections: list[dict[str, Any]] = []
    for idx, seg in enumerate(allocated):
        spec: ShotBrickSpec = seg["spec"]
        s0, s1 = seg["s0"], seg["s1"]
        if spec.focus not in UPPER_FOCUSES or s1 <= s0:
            continue
        stunt_cnt = int(np.sum(stunt_mask[s0:s1]))
        if stunt_cnt >= 8:
            objections.append({
                "segment_index": idx, "brick": spec.brick_id, "code": "LOWER_BODY_STUNT_CROPPED",
                "stunt_frames": stunt_cnt, "recommended_brick": "Low_Power",
                "detail": (
                    f"第 {idx + 1} 段（{s0 / FPS:.1f}s~{s1 / FPS:.1f}s）点名 `{spec.brick_id}`({spec.zh_name})，"
                    f"但该段包含 {stunt_cnt} 帧高踢腿/腾空/深蹲大招，胸脸近景会严重切腿；建议改用 `Low_Power`。"
                ),
            })
    return objections


def summarize_cues_for_report(cues: dict[str, Any], sf: int) -> list[dict[str, Any]]:
    """将内部局部帧 `action_cues` 转为全局帧可序列化摘要列表，供 `.shotplan.json` 落盘。"""
    return [
        {
            "kind": c["kind"], "subkind": c["subkind"],
            "start_frame": sf + int(c["start_frame"]), "end_frame": sf + int(c["end_frame"]),
            "peak_frame": sf + int(c["peak_frame"]), "min_framing": c["min_framing"], "score": float(c["score"]),
        }
        for c in (cues.get("action_cues") or [])
    ]
