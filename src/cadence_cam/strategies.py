"""5 大电影级氛围运镜策略（Strategy Profiles）与同舞多版本正交生成器。

核心价值：同一支舞蹈只需切换 `--strategy`（或 `--edition 0|1|2` / `compose_strategy_pack`），
即可产出氛围截然不同、绝不撞机位的多套电影级运镜 .vmd：
  1. `cinema_shenhe`   : 电影宿命神镜版（85mm 长焦手势破焦 -> 脊柱斜角 -> 借转身甩镜冲脸急刹 -> Δ1帧硬切极远景孤影）
  2. `intimate_fancam` : 女友眼神直拍版（0 硬切一镜到底呼吸追焦 + 近距眉眼互动）
  3. `kpop_power_cut`  : 打歌导播炸场版（强拍跳切 + 低机位仰拍微震 + 胸上急推 + 希区柯克冲击）
  4. `poetic_scroll`   : 古风画卷慢轨版（超慢横移视差 + 78°侧颜轮廓杀 + 背影回眸 + 远景留白）
  5. `ensemble_stage`  : 编舞全景稳像版（0 硬切 Deadzone 稳像全景跟拍，兼顾教学与多人群像基座）
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from cadence_cam.bricks import BRICK_CATALOG, ShotBrickSpec

FPS = 30.0


@dataclass(frozen=True)
class CameraStrategyProfile:
    """单套电影氛围运镜策略契约。"""

    strategy_id: str
    zh_name: str
    vibe_tagline: str
    cut_style: str  # hard | smooth | hybrid
    bricks: tuple[str, ...]
    edition_variants: tuple[tuple[str, ...], ...]
    recommended_genres: tuple[str, ...]
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "zh_name": self.zh_name,
            "vibe_tagline": self.vibe_tagline,
            "cut_style": self.cut_style,
            "bricks": list(self.bricks),
            "recommended_genres": list(self.recommended_genres),
            "description": self.description,
        }


CAMERA_STRATEGY_PROFILES: dict[str, CameraStrategyProfile] = {
    "cinema_shenhe": CameraStrategyProfile(
        strategy_id="cinema_shenhe",
        zh_name="电影宿命神镜版",
        vibe_tagline="85mm 长焦呼吸 · 脊柱跟随斜角 · 借转身甩镜冲脸 · 尾拍硬切极远景孤影",
        cut_style="hybrid",
        bricks=(
            "Hand_Frame_Intro",
            "Spine_Dutch_Groove",
            "Whip_Orbit_Snap_CU",
            "Ending_Fairy_CU",
            "Contrast_Extreme_Wide_Outro",
        ),
        edition_variants=(
            ("Hand_Frame_Intro", "Spine_Dutch_Groove", "Whip_Orbit_Snap_CU", "Ending_Fairy_CU", "Contrast_Extreme_Wide_Outro"),
            ("Back_Turn_Reveal", "Spine_Dutch_Groove", "Whip_Orbit_Snap_CU", "Silhouette_Rim_Profile", "Contrast_Extreme_Wide_Outro"),
            ("Hand_Frame_Intro", "Silhouette_Rim_Profile", "Whip_Orbit_Snap_CU", "Ending_Fairy_CU", "Pullback_Wide_Outro"),
        ),
        recommended_genres=("guofeng", "acg", "jazz", "kpop"),
        description="复刻雨夜古街电影运镜范式：窄角长焦压缩景深，动态锚定转身峰值执行高位甩镜冲脸急刹，尾拍 Δ1帧 硬切极远景孤影留白。",
    ),
    "intimate_fancam": CameraStrategyProfile(
        strategy_id="intimate_fancam",
        zh_name="女友眼神直拍版",
        vibe_tagline="零硬切一镜到底 · 亲密呼吸追焦 · 近距眉眼互动定场",
        cut_style="smooth",
        bricks=(
            "Stage_Interaction_POV",
            "Idol_Cowboy",
            "Killing_Bust_Push",
            "Ending_Fairy_CU",
        ),
        edition_variants=(
            ("Stage_Interaction_POV", "Idol_Cowboy", "Killing_Bust_Push", "Ending_Fairy_CU"),
            ("Hand_Frame_Intro", "Stage_Interaction_POV", "Idol_Cowboy", "Ending_Fairy_CU"),
            ("Idol_Cowboy", "Stage_Interaction_POV", "Spine_Dutch_Groove", "Ending_Fairy_CU"),
        ),
        recommended_genres=("acg", "kpop", "jazz", "guofeng"),
        description="全程零硬切丝滑推拉，贴近人物呼吸节律与眼神交流，兼具成片直出与 AI 连续参考片极高稳像友好度。",
    ),
    "kpop_power_cut": CameraStrategyProfile(
        strategy_id="kpop_power_cut",
        zh_name="打歌导播炸场版",
        vibe_tagline="强拍跳切 · 低机位仰拍微震 · 胸上急推 · 希区柯克冲击",
        cut_style="hard",
        bricks=(
            "Establish_Full",
            "Low_Power",
            "Killing_Bust_Push",
            "Vertigo_Punch",
            "Ending_Fairy_CU",
        ),
        edition_variants=(
            ("Establish_Full", "Low_Power", "Killing_Bust_Push", "Vertigo_Punch", "Ending_Fairy_CU"),
            ("Body_Scan_Up", "Low_Power", "Chorus_Arc", "Killing_Bust_Push", "Ending_Fairy_CU"),
            ("Crane_Drop", "Footwork_Track", "Low_Power", "Vertigo_Punch", "Ending_Fairy_CU"),
        ),
        recommended_genres=("kpop", "hiphop", "jazz"),
        description="音综多机位导播切镜语言：强拍干净跳切配合低机位大腿发力仰拍与希区柯克变焦冲击，力量感拉满。",
    ),
    "poetic_scroll": CameraStrategyProfile(
        strategy_id="poetic_scroll",
        zh_name="古风画卷慢轨版",
        vibe_tagline="画卷三分留白 · 兰花指追袖 · 慢轨反移视差 · 78°侧颜轮廓杀 · 远景留白收势",
        cut_style="smooth",
        bricks=(
            "Scroll_Thirds_Lead",
            "Sleeve_Finger_Follow",
            "Lyrical_Parallax",
            "Silhouette_Rim_Profile",
            "Back_Turn_Reveal",
            "Pullback_Wide_Outro",
        ),
        edition_variants=(
            ("Scroll_Thirds_Lead", "Sleeve_Finger_Follow", "Lyrical_Parallax", "Silhouette_Rim_Profile", "Back_Turn_Reveal", "Pullback_Wide_Outro"),
            ("Establish_Full", "Scroll_Thirds_Lead", "Sleeve_Finger_Follow", "Lyrical_Parallax", "Silhouette_Rim_Profile", "Pullback_Wide_Outro"),
            ("Back_Turn_Reveal", "Scroll_Thirds_Lead", "Lyrical_Parallax", "Sleeve_Finger_Follow", "Silhouette_Rim_Profile", "Pullback_Wide_Outro"),
        ),
        recommended_genres=("guofeng", "acg"),
        description="单镜舒展悠长、严控机位角速度，融合画卷三分留白、兰花指追袖特写、长焦反移视差与侧逆光轮廓呈现国风意境与衣袂飘动。",
    ),
    "ensemble_stage": CameraStrategyProfile(
        strategy_id="ensemble_stage",
        zh_name="编舞全景稳像版",
        vibe_tagline="Deadzone 稳像全景 · 完整交代全身舞步与走位队形",
        cut_style="smooth",
        bricks=(
            "Establish_Full",
            "Chorus_Arc",
            "Establish_Full",
        ),
        edition_variants=(
            ("Establish_Full", "Chorus_Arc", "Establish_Full"),
            ("Establish_Full", "Idol_Cowboy", "Establish_Full"),
            ("Crane_Drop", "Establish_Full", "Pullback_Wide_Outro"),
        ),
        recommended_genres=("kpop", "hiphop", "guofeng", "acg", "jazz"),
        description="纯稳像舞台全景基座：零跳切、低角速度，完整保留舞步走位与地面接触，亦适配多人群像与动作教学。",
    ),
}

# 主仓工作台 8 预设与常用中文别名的统一映射表
STRATEGY_ALIASES: dict[str, str] = {
    "auto": "auto",
    "shenhe": "cinema_shenhe",
    "cinema": "cinema_shenhe",
    "神镜": "cinema_shenhe",
    "电影神镜": "cinema_shenhe",
    "fancam": "intimate_fancam",
    "intimate": "intimate_fancam",
    "tiktok": "intimate_fancam",
    "ai_continuous": "intimate_fancam",
    "女友视角": "intimate_fancam",
    "直拍": "intimate_fancam",
    "kpop": "kpop_power_cut",
    "power": "kpop_power_cut",
    "mv_cuts": "kpop_power_cut",
    "打歌": "kpop_power_cut",
    "炸场": "kpop_power_cut",
    "poetic": "poetic_scroll",
    "scroll": "poetic_scroll",
    "guofeng": "poetic_scroll",
    "steady": "poetic_scroll",
    "古风": "poetic_scroll",
    "画卷": "poetic_scroll",
    "ensemble": "ensemble_stage",
    "stage": "ensemble_stage",
    "medium": "ensemble_stage",
    "稳像": "ensemble_stage",
    "全景": "ensemble_stage",
}


def resolve_strategy_id(name: str | None) -> str:
    """将策略名、工作台预设名或中文口述词解析为规范策略 ID（或 `'auto'`）。"""
    raw = str(name or "auto").strip()
    if not raw or raw.lower() == "auto":
        return "auto"
    if raw in CAMERA_STRATEGY_PROFILES:
        return raw
    low = raw.lower().replace("-", "_")
    if low in CAMERA_STRATEGY_PROFILES:
        return low
    if low in STRATEGY_ALIASES:
        return STRATEGY_ALIASES[low]
    if raw in STRATEGY_ALIASES:
        return STRATEGY_ALIASES[raw]
    valid = ", ".join(["auto", *CAMERA_STRATEGY_PROFILES.keys()])
    raise ValueError(f"未知运镜策略: {raw!r}，可用策略: {valid}")


def build_strategy_brick_items(
    strategy_id: str,
    total_frames: int,
    *,
    edition: int = 0,
) -> tuple[CameraStrategyProfile, list[dict[str, Any]]]:
    """按策略规格、片段时长与版本号生成适配时长的积木项列表。"""
    prof = CAMERA_STRATEGY_PROFILES[strategy_id]
    ed = max(0, int(edition))
    variants = prof.edition_variants or (prof.bricks,)
    chosen = list(variants[ed % len(variants)])

    dur_sec = total_frames / FPS
    # 短片（<=18s）兜底裁剪，严格保证 1 <= len(chosen) <= total_frames
    if total_frames < 3:
        chosen = [chosen[0]]
    elif total_frames < 45:
        chosen = [chosen[0], chosen[-1]] if len(chosen) >= 2 else chosen[:1]
    elif dur_sec < 9.5 and len(chosen) > 3:
        chosen = [chosen[0], chosen[len(chosen) // 2], chosen[-1]]
    elif dur_sec < 12.5 and len(chosen) > 4:
        chosen = [chosen[0], chosen[1], chosen[2], chosen[-1]]
    elif dur_sec <= 18.0 and len(chosen) > 5 and dur_sec < 15.5:
        chosen = [chosen[0], chosen[1], chosen[2], chosen[3], chosen[-1]]
    elif dur_sec > 18.0 and len(chosen) >= 2:
        # 中长片（18s~240s）多乐章呼吸展开：首末镜定场收势，中段按舒适单镜时长轮转填充且相邻严禁重复
        ideal_sec_map = {
            "poetic_scroll": 6.2,
            "ensemble_stage": 6.2,
            "intimate_fancam": 5.5,
            "cinema_shenhe": 4.5,
            "kpop_power_cut": 4.5,
        }
        ideal_sec = ideal_sec_map.get(strategy_id, 5.5)
        target_shots = max(len(chosen), min(40, int(round(dur_sec / ideal_sec))))
        if target_shots > len(chosen):
            first_b, last_b = chosen[0], chosen[-1]
            mid_pool: list[str] = []
            for b in chosen[1:-1]:
                if b not in mid_pool:
                    mid_pool.append(b)
            for var in variants:
                for b in var[1:-1]:
                    if b not in mid_pool:
                        mid_pool.append(b)
            for var in variants:
                for b in var:
                    if b not in mid_pool:
                        mid_pool.append(b)

            expanded: list[str] = [first_b]
            need_mid = target_shots - 2
            seed_mid = list(chosen[1:-1])
            cursor = 0
            for idx_m in range(need_mid):
                prev_b = expanded[-1]
                is_before_last = idx_m == (need_mid - 1)
                cand: str | None = None
                if idx_m < len(seed_mid):
                    s_b = seed_mid[idx_m]
                    if s_b != prev_b and (not is_before_last or s_b != last_b):
                        cand = s_b
                if cand is None and mid_pool:
                    for step in range(len(mid_pool)):
                        p_b = mid_pool[(cursor + step) % len(mid_pool)]
                        if p_b != prev_b and (not is_before_last or p_b != last_b):
                            cand = p_b
                            cursor = (cursor + step + 1) % len(mid_pool)
                            break
                if cand is None:
                    cand = next((b for b in mid_pool if b != prev_b), first_b)
                expanded.append(cand)
            expanded.append(last_b)
            chosen = expanded

    if len(chosen) > max(1, total_frames):
        chosen = chosen[: max(1, total_frames)]

    items: list[dict[str, Any]] = []
    for idx, bid in enumerate(chosen):
        spec: ShotBrickSpec = BRICK_CATALOG[bid]
        items.append({
            "slot": f"{strategy_id}_{idx}",
            "spec": spec,
            "raw": bid,
            "pitch_override": None,
            "s0": None,
            "s1": None,
        })
    return prof, items


def anchor_stunt_windows(
    allocated: list[dict[str, Any]],
    skel: dict[str, Any],
) -> list[dict[str, Any]]:
    """将 `Whip_Orbit_Snap_CU` 窗口智能微调锚定到中段最强转身峰值处（保证全片连续无缝隙）。"""
    if len(allocated) < 3:
        return allocated
    kin = skel["kinetics"]
    yaw_vel = np.abs(kin.get("yaw_vel_signed", np.zeros(skel["total_frames"], dtype=np.float64)))
    spin_curve = 0.65 * kin["spin_air"] + 0.35 * (yaw_vel / max(float(np.max(yaw_vel)), 1e-4))
    n = skel["total_frames"]

    for idx in range(1, len(allocated) - 1):
        spec: ShotBrickSpec = allocated[idx]["spec"]
        if spec.brick_id != "Whip_Orbit_Snap_CU":
            continue
        prev_seg = allocated[idx - 1]
        cur_seg = allocated[idx]
        next_seg = allocated[idx + 1]

        min_prev = max(24, int(round(prev_seg["spec"].min_dur_sec * FPS)))
        min_cur = max(45, int(round(spec.min_dur_sec * FPS)))
        min_next = max(24, int(round(next_seg["spec"].min_dur_sec * FPS)))

        search_lo = prev_seg["s0"] + min_prev
        search_hi = next_seg["s1"] - min_next - min_cur
        if search_hi <= search_lo + 6:
            continue

        # 扫描转身峰值，将峰值安排在 Whip_Orbit_Snap_CU 的 35% 甩镜加速中段
        win_len = max(min_cur, cur_seg["s1"] - cur_seg["s0"])
        best_s0 = cur_seg["s0"]
        best_score = -1.0
        for cand_s0 in range(search_lo, min(search_hi, n - min_next - min_cur) + 1, 3):
            cand_s1 = min(next_seg["s1"] - min_next, cand_s0 + win_len)
            if cand_s1 - cand_s0 < min_cur:
                continue
            whip_end = cand_s0 + int(round((cand_s1 - cand_s0) * 0.62))
            sc_val = float(np.mean(spin_curve[cand_s0:whip_end]))
            if sc_val > best_score:
                best_score = sc_val
                best_s0 = cand_s0
        new_s1 = min(next_seg["s1"] - min_next, best_s0 + win_len)
        if best_score >= 0.0 and new_s1 - best_s0 >= min_cur and best_s0 >= prev_seg["s0"] + min_prev and new_s1 <= next_seg["s1"] - min_next:
            prev_seg["s1"] = best_s0
            cur_seg["s0"] = best_s0
            cur_seg["s1"] = new_s1
            next_seg["s0"] = new_s1
    return allocated


def compose_strategy_pack(
    motion_vmd: str | Path,
    out_dir: str | Path,
    *,
    strategies: Sequence[str] | None = None,
    pmx_path: str | Path | None = None,
    aspect: str = "9:16",
    target_mode: str = "social",
    start_frame: int | None = None,
    end_frame: int | None = None,
    beats_json: str | Path | None = None,
    outro_mode: str = "none",
    render_sheets: bool = True,
) -> dict[str, Any]:
    """一键为同一支舞蹈生成多套截然不同氛围感的正交运镜包（默认 3 套）+ 汇总清单。"""
    from cadence_cam.composer_and_argue import compose_camera
    from cadence_cam.viewfinder_sheet import render_viewfinder_sheet

    strat_list = [resolve_strategy_id(s) for s in (strategies or ("cinema_shenhe", "intimate_fancam", "kpop_power_cut"))]
    strat_list = [s for s in strat_list if s != "auto"]
    if not strat_list:
        strat_list = ["cinema_shenhe", "intimate_fancam", "kpop_power_cut"]

    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    stem = Path(motion_vmd).stem
    editions_out: list[dict[str, Any]] = []

    for idx, sid in enumerate(strat_list):
        prof = CAMERA_STRATEGY_PROFILES[sid]
        vmd_p = out_root / f"{idx + 1:02d}_{stem}_{sid}.vmd"
        res = compose_camera(
            motion_vmd,
            vmd_p,
            pmx_path=pmx_path,
            strategy=sid,
            edition=idx,
            aspect=aspect,
            target_mode=target_mode,
            start_frame=start_frame,
            end_frame=end_frame,
            beats_json=beats_json,
            outro_mode=outro_mode,
        )
        sheet_path = ""
        if render_sheets and res.get("ok"):
            sh = render_viewfinder_sheet(
                motion_vmd,
                vmd_p,
                vmd_p.with_suffix(".sheet.png"),
                pmx_path=pmx_path,
                aspect=aspect,
                start_frame=res["window"]["start_frame"],
                end_frame=res["window"]["end_frame"],
            )
            sheet_path = sh["sheet_path"]
        editions_out.append({
            "index": idx,
            "strategy": sid,
            "zh_name": prof.zh_name,
            "vibe_tagline": prof.vibe_tagline,
            "edition": idx,
            "out_vmd": res["out_vmd"],
            "shotplan_json": res["shotplan_json"],
            "sheet_path": sheet_path,
            "shots": [s["brick_id"] for s in res["shots"]],
            "keyframes": res["keyframes"],
        })

    manifest_p = out_root / "pack_manifest.json"
    payload = {
        "ok": True,
        "command": "compose_pack",
        "motion_vmd": str(Path(motion_vmd).resolve()),
        "out_dir": str(out_root),
        "aspect": str(aspect),
        "target_mode": str(target_mode),
        "count": len(editions_out),
        "editions": editions_out,
    }
    manifest_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    payload["manifest_json"] = str(manifest_p)
    return payload
