"""12 块工业界黄金积木 + 4 块高光独特积木（4 维正交卡扣 + 屏幕约束求解）。

严格遵循：
  1. 影视「不切关节铁律」：裁剪线落在头顶留白/锁骨/腰/大腿中段/鞋底投影，绝不切脖子/膝盖/脚踝正中；
  2. 双终端差异化安全区：`social`（抖音顶部 13%/底部 28% UI 避让）vs `ai_ref`（零抖、Roll<=2°、保双脚触地）；
  3. 角色真实身高自适应：全部垂直切分点与包围盒均基于 `--pmx` 真实 `RigMetrics` 骨骼实时计算。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from cadence_cam.projection_and_shield import three_pose_to_vmd_cam
from cadence_cam.stunt_bricks import STUNT_RIG_MOVES, synthesize_stunt_brick


@dataclass(frozen=True)
class ShotBrickSpec:
    """单块镜头积木的 4 维正交规格。"""

    brick_id: str
    zh_name: str
    category: str  # base | power | emotion | chorus | special
    focus: str  # full_body | cowboy | waist_up | thigh_hip | footwork | hands_face | face_cu
    pitch_deg: float  # 机位相对目标俯仰角（负值=仰拍 from below，正值=俯拍）
    yaw_deg: float  # 相对角色正前方的水平方位角（0=正前，±25=立体斜侧，±80=侧颜，145=背影）
    fov_deg: float
    fill_ratio: float  # 目标部位在垂直视口中的占屏比
    rig_move: str  # deadzone | dolly_in | dolly_out | pedestal_up | truck_lr | arc_orbit | crane_drop | pov_interact | bullet_orbit | vertigo | legacy
    move_strength: float = 0.12
    accent: str = "none"  # none | bounce_sync | breath | roll_subtle
    min_dur_sec: float = 1.8
    required_kinetic: str | None = None  # leg_power | hand_detail | spin_air
    min_kinetic_score: float = 0.0
    ai_safe_move: str | None = None  # ai_ref 模式下自动降级的安全运动方式
    force_hard_cut: bool = False  # True 时在非 ai_ref 模式下于段首强制 Δ1帧 硬切


BRICK_CATALOG: dict[str, ShotBrickSpec] = {
    # ---- 12 块工业界黄金成品积木 ----
    "Establish_Full": ShotBrickSpec(
        "Establish_Full", "开场定场全身", "base", "full_body",
        pitch_deg=-5.0, yaw_deg=0.0, fov_deg=32.0, fill_ratio=0.72,
        rig_move="deadzone", move_strength=0.06, min_dur_sec=2.0,
    ),
    "Idol_Cowboy": ShotBrickSpec(
        "Idol_Cowboy", "美式七分直拍", "base", "cowboy",
        pitch_deg=-6.0, yaw_deg=8.0, fov_deg=32.0, fill_ratio=0.76,
        rig_move="deadzone", move_strength=0.08, min_dur_sec=2.0,
    ),
    "Low_Power": ShotBrickSpec(
        "Low_Power", "低机位力量仰拍(from below)", "power", "thigh_hip",
        pitch_deg=-17.0, yaw_deg=-14.0, fov_deg=35.0, fill_ratio=0.74,
        rig_move="dolly_in", move_strength=0.14, accent="bounce_sync",
        min_dur_sec=1.8, required_kinetic="leg_power", min_kinetic_score=0.22,
    ),
    "Body_Scan_Up": ShotBrickSpec(
        "Body_Scan_Up", "电梯式垂直扫身", "power", "full_body",
        pitch_deg=-8.0, yaw_deg=6.0, fov_deg=32.0, fill_ratio=0.68,
        rig_move="pedestal_up", move_strength=0.22, min_dur_sec=2.2,
    ),
    "Footwork_Track": ShotBrickSpec(
        "Footwork_Track", "下盘步法横移跟拍", "power", "footwork",
        pitch_deg=-12.0, yaw_deg=12.0, fov_deg=34.0, fill_ratio=0.72,
        rig_move="truck_lr", move_strength=0.18, min_dur_sec=1.8,
        required_kinetic="leg_power", min_kinetic_score=0.25,
    ),
    "Killing_Bust_Push": ShotBrickSpec(
        "Killing_Bust_Push", "胸上急推抓点", "emotion", "hands_face",
        pitch_deg=-3.0, yaw_deg=-8.0, fov_deg=30.0, fill_ratio=0.76,
        rig_move="dolly_in", move_strength=0.20, min_dur_sec=1.5,
        required_kinetic="hand_detail", min_kinetic_score=0.20,
    ),
    "Back_Turn_Reveal": ShotBrickSpec(
        "Back_Turn_Reveal", "背影回眸揭晓", "emotion", "waist_up",
        pitch_deg=-2.0, yaw_deg=135.0, fov_deg=30.0, fill_ratio=0.74,
        rig_move="arc_orbit", move_strength=0.35, min_dur_sec=2.0,
    ),
    "Ending_Fairy_CU": ShotBrickSpec(
        "Ending_Fairy_CU", "打歌结尾妖精怼脸", "emotion", "face_cu",
        pitch_deg=0.0, yaw_deg=0.0, fov_deg=28.0, fill_ratio=0.70,
        rig_move="dolly_in", move_strength=0.14, accent="breath", min_dur_sec=1.6,
    ),
    "Pullback_Wide_Outro": ShotBrickSpec(
        "Pullback_Wide_Outro", "尾句远景留白收势", "emotion", "full_body",
        pitch_deg=-4.0, yaw_deg=12.0, fov_deg=33.0, fill_ratio=0.64,
        rig_move="dolly_out", move_strength=0.14, min_dur_sec=1.4,
    ),
    "Chorus_Arc": ShotBrickSpec(
        "Chorus_Arc", "副歌圆弧绕行", "chorus", "full_body",
        pitch_deg=-6.0, yaw_deg=-20.0, fov_deg=33.0, fill_ratio=0.74,
        rig_move="arc_orbit", move_strength=0.28, min_dur_sec=2.2,
    ),
    "Crane_Drop": ShotBrickSpec(
        "Crane_Drop", "摇臂俯冲落定", "chorus", "cowboy",
        pitch_deg=14.0, yaw_deg=10.0, fov_deg=34.0, fill_ratio=0.74,
        rig_move="crane_drop", move_strength=0.30, min_dur_sec=2.0,
    ),
    "Lyrical_Parallax": ShotBrickSpec(
        "Lyrical_Parallax", "古风慢轨反移留白", "chorus", "full_body",
        pitch_deg=0.0, yaw_deg=14.0, fov_deg=26.0, fill_ratio=0.70,
        rig_move="truck_lr", move_strength=0.16, min_dur_sec=2.8,
    ),
    "Vertigo_Punch": ShotBrickSpec(
        "Vertigo_Punch", "重拍希区柯克冲击", "chorus", "cowboy",
        pitch_deg=-8.0, yaw_deg=0.0, fov_deg=34.0, fill_ratio=0.74,
        rig_move="vertigo", move_strength=0.26, min_dur_sec=1.4,
        ai_safe_move="dolly_in",
    ),
    # ---- 4 块高光独特创意积木 (Special Hero Bricks) ----
    "Stage_Interaction_POV": ShotBrickSpec(
        "Stage_Interaction_POV", "第一人称男友/舞台互动视角(POV)", "special", "waist_up",
        pitch_deg=3.0, yaw_deg=0.0, fov_deg=36.0, fill_ratio=0.78,
        rig_move="pov_interact", move_strength=0.18, accent="breath", min_dur_sec=2.0,
    ),
    "Bullet_Time_Orbit": ShotBrickSpec(
        "Bullet_Time_Orbit", "环绕定格子弹时间(Bullet-Time)", "special", "full_body",
        pitch_deg=-8.0, yaw_deg=-35.0, fov_deg=34.0, fill_ratio=0.72,
        rig_move="bullet_orbit", move_strength=0.65, min_dur_sec=1.0,
        required_kinetic="spin_air", min_kinetic_score=0.25,
        ai_safe_move="arc_orbit",
    ),
    "Keep_Legacy_Slice": ShotBrickSpec(
        "Keep_Legacy_Slice", "2010s 原厂神镜切片混搭", "special", "full_body",
        pitch_deg=0.0, yaw_deg=0.0, fov_deg=32.0, fill_ratio=0.72,
        rig_move="legacy", move_strength=0.0, min_dur_sec=1.5,
    ),
    "Silhouette_Rim_Profile": ShotBrickSpec(
        "Silhouette_Rim_Profile", "侧逆光轮廓/侧颜剪影杀", "special", "cowboy",
        pitch_deg=-4.0, yaw_deg=78.0, fov_deg=26.0, fill_ratio=0.74,
        rig_move="dolly_in", move_strength=0.10, min_dur_sec=2.0,
    ),
    # ---- 4 块电影级特技名场面积木 (Cinematic Stunt Bricks v0.2) ----
    "Hand_Frame_Intro": ShotBrickSpec(
        "Hand_Frame_Intro", "前景手势破焦开场(85mm长焦)", "special", "face_cu",
        pitch_deg=-1.5, yaw_deg=7.0, fov_deg=23.0, fill_ratio=0.66,
        rig_move="hand_frame", move_strength=0.14, accent="breath", min_dur_sec=1.5,
    ),
    "Spine_Dutch_Groove": ShotBrickSpec(
        "Spine_Dutch_Groove", "脊柱跟随荷兰斜角(Dutch Roll)", "special", "waist_up",
        pitch_deg=-7.0, yaw_deg=18.0, fov_deg=26.0, fill_ratio=0.74,
        rig_move="spine_dutch", move_strength=0.16, accent="roll_subtle", min_dur_sec=1.6,
    ),
    "Whip_Orbit_Snap_CU": ShotBrickSpec(
        "Whip_Orbit_Snap_CU", "借转身高位甩镜冲脸急刹", "special", "face_cu",
        pitch_deg=8.0, yaw_deg=12.0, fov_deg=24.0, fill_ratio=0.68,
        rig_move="whip_snap_cu", move_strength=0.65, min_dur_sec=1.8,
        required_kinetic="spin_air", min_kinetic_score=0.0,
    ),
    "Contrast_Extreme_Wide_Outro": ShotBrickSpec(
        "Contrast_Extreme_Wide_Outro", "尾拍硬切极远景孤影留白", "emotion", "full_body",
        pitch_deg=3.5, yaw_deg=0.0, fov_deg=26.0, fill_ratio=0.36,
        rig_move="extreme_wide_hold", move_strength=0.05, min_dur_sec=1.4,
        force_hard_cut=True,
    ),
    # ---- 2 块中国画意境国风专属积木 (Guofeng Poetic Bricks v0.3) ----
    "Scroll_Thirds_Lead": ShotBrickSpec(
        "Scroll_Thirds_Lead", "画卷三分留白慢摇", "chorus", "full_body",
        pitch_deg=-2.5, yaw_deg=16.0, fov_deg=25.0, fill_ratio=0.68,
        rig_move="scroll_thirds", move_strength=0.16, min_dur_sec=3.0,
    ),
    "Sleeve_Finger_Follow": ShotBrickSpec(
        "Sleeve_Finger_Follow", "兰花指追袖特写", "special", "waist_up",
        pitch_deg=-1.5, yaw_deg=-18.0, fov_deg=26.0, fill_ratio=0.74,
        rig_move="sleeve_follow", move_strength=0.15, min_dur_sec=2.4,
        required_kinetic="hand_detail", min_kinetic_score=0.12,
    ),
}

BRICK_ALIASES: dict[str, str] = {
    "full": "Establish_Full",
    "full_body": "Establish_Full",
    "establish": "Establish_Full",
    "全身": "Establish_Full",
    "cowboy": "Idol_Cowboy",
    "knee": "Idol_Cowboy",
    "knee_up": "Idol_Cowboy",
    "七分": "Idol_Cowboy",
    "low_power": "Low_Power",
    "from_below": "Low_Power",
    "thigh_hip": "Low_Power",
    "thigh_power": "Low_Power",
    "大腿发力": "Low_Power",
    "大腿仰拍": "Low_Power",
    "body_scan": "Body_Scan_Up",
    "scan_up": "Body_Scan_Up",
    "扫身": "Body_Scan_Up",
    "footwork": "Footwork_Track",
    "步法": "Footwork_Track",
    "bust": "Killing_Bust_Push",
    "hands_face": "Killing_Bust_Push",
    "killing_part": "Killing_Bust_Push",
    "手势特写": "Killing_Bust_Push",
    "back_reveal": "Back_Turn_Reveal",
    "背影回眸": "Back_Turn_Reveal",
    "ending_fairy": "Ending_Fairy_CU",
    "face_cu": "Ending_Fairy_CU",
    "closeup": "Ending_Fairy_CU",
    "脸部特写": "Ending_Fairy_CU",
    "特写": "Ending_Fairy_CU",
    "pullback_outro": "Pullback_Wide_Outro",
    "wide_outro": "Pullback_Wide_Outro",
    "远景留白": "Pullback_Wide_Outro",
    "chorus_arc": "Chorus_Arc",
    "orbit": "Chorus_Arc",
    "crane_drop": "Crane_Drop",
    "lyrical": "Lyrical_Parallax",
    "guofeng": "Lyrical_Parallax",
    "古风": "Lyrical_Parallax",
    "vertigo": "Vertigo_Punch",
    "pov": "Stage_Interaction_POV",
    "boyfriend_pov": "Stage_Interaction_POV",
    "男友视角": "Stage_Interaction_POV",
    "互动视角": "Stage_Interaction_POV",
    "bullet_time": "Bullet_Time_Orbit",
    "子弹时间": "Bullet_Time_Orbit",
    "legacy": "Keep_Legacy_Slice",
    "keep_legacy": "Keep_Legacy_Slice",
    "silhouette": "Silhouette_Rim_Profile",
    "profile": "Silhouette_Rim_Profile",
    "侧颜": "Silhouette_Rim_Profile",
    "hand_frame": "Hand_Frame_Intro",
    "手势破焦": "Hand_Frame_Intro",
    "前景手势": "Hand_Frame_Intro",
    "spine_dutch": "Spine_Dutch_Groove",
    "dutch": "Spine_Dutch_Groove",
    "脊柱斜角": "Spine_Dutch_Groove",
    "荷兰斜角": "Spine_Dutch_Groove",
    "whip_snap": "Whip_Orbit_Snap_CU",
    "whip_orbit": "Whip_Orbit_Snap_CU",
    "甩镜冲脸": "Whip_Orbit_Snap_CU",
    "转身甩镜": "Whip_Orbit_Snap_CU",
    "extreme_wide": "Contrast_Extreme_Wide_Outro",
    "extreme_wide_outro": "Contrast_Extreme_Wide_Outro",
    "极远景硬切": "Contrast_Extreme_Wide_Outro",
    "孤影留白": "Contrast_Extreme_Wide_Outro",
    "scroll_thirds": "Scroll_Thirds_Lead",
    "三分留白": "Scroll_Thirds_Lead",
    "画卷留白": "Scroll_Thirds_Lead",
    "sleeve_follow": "Sleeve_Finger_Follow",
    "追袖": "Sleeve_Finger_Follow",
    "兰花指特写": "Sleeve_Finger_Follow",
}


def resolve_brick_id(name: str) -> ShotBrickSpec:
    """将标准积木 ID、英文简写或中文导演口述词解析为 `ShotBrickSpec`。"""
    raw = str(name or "").strip()
    if raw in BRICK_CATALOG:
        return BRICK_CATALOG[raw]
    low = raw.lower().replace("-", "_").split("@")[0].strip()
    for k, spec in BRICK_CATALOG.items():
        if k.lower() == low:
            return spec
    if low in BRICK_ALIASES:
        return BRICK_CATALOG[BRICK_ALIASES[low]]
    if raw in BRICK_ALIASES:
        return BRICK_CATALOG[BRICK_ALIASES[raw]]
    raise ValueError(f"未知镜头积木: {raw!r}，可用积木: {', '.join(BRICK_CATALOG.keys())}")


def _focus_bounds_three(
    skel: dict[str, Any],
    focus: str,
    s0: int,
    s1: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """根据 `focus` 部位锚点返回该区间 Three.js 坐标下的 `(target_center, span_h, span_w)`。"""
    def _t(k: str) -> np.ndarray:
        arr = skel[k][s0:s1]
        return np.stack([-arr[:, 0], arr[:, 1], arr[:, 2]], axis=-1)

    head_top = _t("head_top")
    face = _t("face")
    chest = _t("chest")
    hip = _t("hip")
    thigh_mid = _t("thigh_mid")
    knee_mid = _t("knee_mid")
    l_hand, r_hand = _t("l_hand"), _t("r_hand")
    l_foot, r_foot = _t("l_foot"), _t("r_foot")
    feet_mid = _t("feet_mid")
    sc = skel["rig"].height_scale

    if focus == "face_cu":
        top_y = np.maximum(head_top[:, 1] + 0.65 * sc, face[:, 1] + 1.4 * sc)
        bot_y = np.minimum(chest[:, 1] - 0.35 * sc, face[:, 1] - 2.4 * sc)
        cx = 0.80 * face[:, 0] + 0.20 * chest[:, 0]
        cz = 0.80 * face[:, 2] + 0.20 * chest[:, 2]
        span_w = np.maximum(4.8 * sc, np.abs(l_hand[:, 0] - r_hand[:, 0]) * 0.45 + 3.8 * sc)
    elif focus == "hands_face":
        top_y = np.maximum(head_top[:, 1] + 0.5 * sc, np.maximum(l_hand[:, 1], r_hand[:, 1]) + 0.6 * sc)
        bot_y = hip[:, 1] + 0.8 * sc
        cx = 0.6 * face[:, 0] + 0.2 * l_hand[:, 0] + 0.2 * r_hand[:, 0]
        cz = 0.6 * face[:, 2] + 0.4 * chest[:, 2]
        span_w = np.maximum(5.5 * sc, np.abs(l_hand[:, 0] - r_hand[:, 0]) + 2.4 * sc)
    elif focus == "waist_up":
        top_y = head_top[:, 1] + 0.8 * sc
        bot_y = hip[:, 1] - 0.5 * sc
        cx = 0.55 * chest[:, 0] + 0.45 * hip[:, 0]
        cz = 0.55 * chest[:, 2] + 0.45 * hip[:, 2]
        span_w = np.maximum(6.8 * sc, np.abs(l_hand[:, 0] - r_hand[:, 0]) + 2.2 * sc)
    elif focus == "cowboy":
        top_y = head_top[:, 1] + 0.9 * sc
        bot_y = thigh_mid[:, 1]
        cx = 0.45 * chest[:, 0] + 0.55 * hip[:, 0]
        cz = 0.45 * chest[:, 2] + 0.55 * hip[:, 2]
        span_w = np.maximum(7.5 * sc, np.abs(l_hand[:, 0] - r_hand[:, 0]) + 2.4 * sc)
    elif focus == "thigh_hip":
        has_stunt = bool(
            len(hip) > 0
            and (
                float(np.max(np.maximum(l_foot[:, 1], r_foot[:, 1]))) >= 0.26 * skel["rig"].hip_y
                or float(np.min(hip[:, 1])) <= 0.72 * skel["rig"].hip_y
            )
        )
        if has_stunt:
            top_y = np.maximum(
                head_top[:, 1] + 0.80 * sc,
                np.maximum(l_hand[:, 1], r_hand[:, 1]) + 0.6 * sc,
            )
            bot_y = np.minimum(0.0, np.minimum(l_foot[:, 1], r_foot[:, 1])) - 0.55 * sc
        else:
            top_y = head_top[:, 1] + 0.70 * sc
            bot_y = np.maximum(0.0, knee_mid[:, 1] - 1.2 * sc)
        cx = 0.55 * hip[:, 0] + 0.25 * thigh_mid[:, 0] + 0.20 * face[:, 0]
        cz = 0.55 * hip[:, 2] + 0.25 * thigh_mid[:, 2] + 0.20 * face[:, 2]
        span_w = np.maximum(
            7.0 * sc,
            np.maximum(np.abs(l_hand[:, 0] - r_hand[:, 0]), np.abs(l_foot[:, 0] - r_foot[:, 0])) + 2.6 * sc,
        )
    elif focus == "footwork":
        top_y = head_top[:, 1] + 0.75 * sc
        bot_y = np.minimum(0.0, np.minimum(l_foot[:, 1], r_foot[:, 1])) - 0.55 * sc
        cx = 0.50 * hip[:, 0] + 0.50 * feet_mid[:, 0]
        cz = 0.50 * hip[:, 2] + 0.50 * feet_mid[:, 2]
        span_w = np.maximum(
            7.8 * sc,
            np.maximum(np.abs(l_hand[:, 0] - r_hand[:, 0]), np.abs(l_foot[:, 0] - r_foot[:, 0])) + 2.8 * sc,
        )
    else:  # full_body
        top_y = np.maximum(head_top[:, 1] + 1.0 * sc, np.maximum(l_hand[:, 1], r_hand[:, 1]) + 0.8 * sc)
        bot_y = np.minimum(0.0, np.minimum(l_foot[:, 1], r_foot[:, 1])) - 0.6 * sc
        cx = 0.45 * hip[:, 0] + 0.35 * chest[:, 0] + 0.20 * feet_mid[:, 0]
        cz = 0.45 * hip[:, 2] + 0.35 * chest[:, 2] + 0.20 * feet_mid[:, 2]
        span_w = np.maximum(
            8.2 * sc,
            np.maximum(np.abs(l_hand[:, 0] - r_hand[:, 0]), np.abs(l_foot[:, 0] - r_foot[:, 0])) + 3.0 * sc,
        )

    span_h = np.maximum(3.5 * sc, top_y - bot_y)
    cy = 0.5 * (top_y + bot_y)
    return np.stack([cx, cy, cz], axis=-1), span_h, span_w


def _dist_segment_to_ray_3d(
    seg_a: np.ndarray,
    seg_b: np.ndarray,
    ray_orig: np.ndarray,
    ray_dir: np.ndarray,
    *,
    min_ray_t: float = 0.15,
) -> float:
    """计算 3D 线段 [seg_a, seg_b] 与射线 R(t)=ray_orig+t*ray_dir (t>=min_ray_t) 的最短欧氏距离。"""
    u_grid = np.linspace(0.0, 1.0, 9, dtype=np.float64)[:, None]
    pts = seg_a[None, :] + u_grid * (seg_b - seg_a)[None, :]
    rel = pts - ray_orig[None, :]
    t = rel @ ray_dir
    mask = t >= float(min_ray_t)
    if not np.any(mask):
        return 1e6
    proj = ray_orig[None, :] + t[mask, None] * ray_dir[None, :]
    dists = np.linalg.norm(pts[mask] - proj, axis=-1)
    return float(np.min(dists))


def _solve_unoccluded_face_yaw_deg(
    skel: dict[str, Any],
    s0: int,
    s1: int,
    base_yaw_deg: float,
) -> float:
    """基于 3D 头部朝向与四段手臂胶囊体视线遮挡检测，求解无遮挡正脸相机水平方位角（Three.js 坐标系）。"""
    if s1 <= s0:
        return float(base_yaw_deg)
    sc = float(skel["rig"].height_scale)
    seg_len = max(1, s1 - s0)
    tail_len = min(12, max(4, seg_len // 4))
    r0 = max(s0, s1 - tail_len)

    def _m3(k: str) -> np.ndarray:
        arr = skel[k][r0:s1]
        m = np.mean(arr, axis=0)
        return np.array([-float(m[0]), float(m[1]), float(m[2])], dtype=np.float64)

    face3 = _m3("face")
    eye3 = (0.60 * face3 + 0.40 * _m3("head_top")) if "head_top" in skel else face3
    hf3 = _m3("head_forward") if "head_forward" in skel else np.array([0.0, 0.0, -1.0])
    bf3 = _m3("body_forward") if "body_forward" in skel else np.array([0.0, 0.0, -1.0])

    hf_xz = np.array([hf3[0], 0.0, hf3[2]], dtype=np.float64)
    hf_n = float(np.linalg.norm(hf_xz))
    hf_valid = ("head_forward" in skel) and hf_n > 1e-5
    hf_xz = hf_xz / hf_n if hf_valid else np.array([0.0, 0.0, -1.0])

    bf_xz = np.array([bf3[0], 0.0, bf3[2]], dtype=np.float64)
    bf_n = float(np.linalg.norm(bf_xz))
    bf_valid = ("body_forward" in skel) and bf_n > 1e-5
    bf_xz = bf_xz / bf_n if bf_valid else np.array([0.0, 0.0, -1.0])

    if hf_valid and bf_valid:
        front_xz = 0.55 * hf_xz + 0.45 * bf_xz
        fn = float(np.linalg.norm(front_xz))
        front_xz = front_xz / fn if fn > 1e-5 else hf_xz
    elif hf_valid:
        front_xz = hf_xz
    elif bf_valid:
        front_xz = bf_xz
    else:
        front_xz = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    subject_yaw_deg = math.degrees(math.atan2(front_xz[0], -front_xz[2]))
    center_deg = subject_yaw_deg + float(base_yaw_deg)

    arm_segs: list[tuple[np.ndarray, np.ndarray]] = []
    for k_a, k_b in (("l_sh", "l_elbow"), ("l_elbow", "l_hand"), ("r_sh", "r_elbow"), ("r_elbow", "r_hand")):
        if k_a in skel and k_b in skel:
            arm_segs.append((_m3(k_a), _m3(k_b)))

    clear_r = 1.45 * sc
    best_deg = center_deg
    best_score = -1e9
    for offset in range(-95, 96, 5):
        cand_deg = center_deg + float(offset)
        rad = math.radians(cand_deg)
        to_cam = np.array([math.sin(rad), 0.0, -math.cos(rad)], dtype=np.float64)
        face_align = float(np.dot(to_cam, hf_xz))
        body_align = float(np.dot(to_cam, bf_xz))

        back_pen = (2.0 if face_align < 0.25 else 0.0) + (2.0 if body_align < 0.0 else 0.0)

        occ_pen = 0.0
        for pa, pb in arm_segs:
            if max(float(pa[1]), float(pb[1])) < float(eye3[1]) - 2.6 * sc:
                continue
            d_seg = _dist_segment_to_ray_3d(pa, pb, eye3, to_cam, min_ray_t=0.10 * sc)
            if d_seg < clear_r:
                ratio = (clear_r - d_seg) / max(clear_r, 1e-5)
                occ_pen += 4.2 * (ratio ** 2)

        pref_pen = 0.05 * abs(float(offset)) / 60.0
        score = 0.85 * face_align + 0.75 * body_align - back_pen - occ_pen - pref_pen
        if score > best_score:
            best_score = score
            best_deg = cand_deg
    norm_deg = (best_deg + 180.0) % 360.0 - 180.0
    if norm_deg == -180.0 and best_deg > 0.0:
        norm_deg = 180.0
    return float(norm_deg)


def synthesize_brick_segment(
    spec: ShotBrickSpec,
    skel: dict[str, Any],
    s0: int,
    s1: int,
    *,
    aspect: float = 720.0 / 1280.0,
    target_mode: str = "social",
    master_style: dict[str, Any] | None = None,
    pitch_override_deg: float | None = None,
    yaw_offset_deg: float = 0.0,
    azimuth_mirror: float = 1.0,
) -> np.ndarray:
    """将单块 `ShotBrickSpec` 结合 Toric 屏幕约束与人类大师韵律参数求解为 `(L, 8)` VMD 相机轨。"""
    if s1 <= s0:
        return np.zeros((0, 8), dtype=np.float64)
    if spec.rig_move in STUNT_RIG_MOVES:
        return synthesize_stunt_brick(
            spec,
            skel,
            s0,
            s1,
            aspect=aspect,
            target_mode=target_mode,
            pitch_override_deg=pitch_override_deg,
            yaw_offset_deg=yaw_offset_deg,
            azimuth_mirror=azimuth_mirror,
        )
    length = int(s1 - s0)
    u = np.linspace(0.0, 1.0, length, dtype=np.float64)
    # 丝滑五次多项式时间推进曲线（模仿人类摄影师起停缓震）
    u_smooth = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))

    tgt_raw, span_h, span_w = _focus_bounds_three(skel, spec.focus, s0, s1)
    # 抖音竖屏 9:16 UI 避让偏置：把人物整体上抬一点点避开底部 28% 文案区；16:9 横屏上紧下松收紧头顶留白
    if target_mode == "social" and aspect < 0.8 and spec.focus in ("full_body", "cowboy", "footwork"):
        tgt_raw[:, 1] -= 0.08 * span_h
    elif aspect >= 1.2:
        if spec.focus in ("cowboy", "waist_up", "thigh_hip", "hands_face", "face_cu"):
            tgt_raw[:, 1] -= 0.06 * span_h
        elif spec.focus == "full_body":
            tgt_raw[:, 1] -= 0.03 * span_h
    elif target_mode == "ai_ref" and spec.focus == "full_body":
        tgt_raw[:, 1] -= 0.02 * span_h

    # Deadzone 水平柔跟（全身/七分人小动镜不动；近景锁脸/手势紧跟真实面部防弯腰拍头顶与侧身出框）
    tgt_smooth = tgt_raw.copy()
    if length >= 4:
        tight_face = spec.focus in ("face_cu", "hands_face")
        dead_r = (0.22 if tight_face else 0.85) * skel["rig"].height_scale
        pull_gain = 0.68 if tight_face else 0.25
        y_gain = 0.62 if tight_face else 0.22
        cur = tgt_raw[0].copy()
        for i in range(1, length):
            delta = tgt_raw[i] - cur
            horiz = math.hypot(float(delta[0]), float(delta[2]))
            if horiz > dead_r:
                pull = (horiz - dead_r) / max(horiz, 1e-6)
                cur[0] += delta[0] * pull * pull_gain
                cur[2] += delta[2] * pull * pull_gain
            cur[1] += (tgt_raw[i, 1] - cur[1]) * y_gain
            tgt_smooth[i] = cur

    fov_base = float(spec.fov_deg)
    if target_mode == "ai_ref":
        fov_base = float(np.clip(fov_base, 28.0, 36.0))
    fov_arr = np.full(length, fov_base, dtype=np.float64)

    # Toric 屏幕占屏比反解精确距离：同时保障垂直占屏与水平不切手脚
    tan_v = np.tan(np.radians(fov_arr * 0.5))
    dist_v = (span_h / max(spec.fill_ratio, 0.35)) / (2.0 * tan_v)
    h_fill = 0.84 if target_mode == "ai_ref" else 0.88
    dist_h = (span_w / h_fill) / (2.0 * tan_v * max(aspect, 0.35))
    dist_base = np.maximum(dist_v, dist_h)
    # 若检索到人类大师同类片段的距离倍率微调，柔和融合 25% 人类大师呼吸感
    if master_style and "dist_ratio_curve" in master_style:
        ms_curve = np.interp(u, np.linspace(0.0, 1.0, len(master_style["dist_ratio_curve"])), master_style["dist_ratio_curve"])
        dist_base = dist_base * (0.75 + 0.25 * np.clip(ms_curve, 0.78, 1.28))

    mirror = -1.0 if azimuth_mirror < 0 else 1.0
    base_yaw_deg = float(spec.yaw_deg) * mirror
    if pitch_override_deg is not None:
        pitch_deg = float(pitch_override_deg)
    elif aspect >= 1.2 and spec.brick_id == "Stage_Interaction_POV":
        pitch_deg = -2.0
    else:
        pitch_deg = float(spec.pitch_deg)
    if (
        (spec.focus in ("face_cu", "hands_face", "waist_up") and abs(base_yaw_deg) < 45.0)
        or spec.brick_id in ("Pullback_Wide_Outro", "Contrast_Extreme_Wide_Outro")
    ):
        yaw_deg = _solve_unoccluded_face_yaw_deg(skel, s0, s1, base_yaw_deg + float(yaw_offset_deg))
    else:
        yaw_deg = base_yaw_deg + float(yaw_offset_deg)
    move = spec.ai_safe_move if (target_mode == "ai_ref" and spec.ai_safe_move) else spec.rig_move
    strength = float(spec.move_strength) * (0.65 if target_mode == "ai_ref" else 1.0)

    pitch_arr = np.full(length, math.radians(pitch_deg), dtype=np.float64)
    yaw_arr = np.full(length, math.radians(yaw_deg), dtype=np.float64)
    dist_arr = dist_base.copy()
    roll_arr = np.zeros(length, dtype=np.float64)

    if move == "dolly_in":
        dist_arr = dist_base * (1.0 + 0.5 * strength - strength * u_smooth)
    elif move == "dolly_out":
        dist_arr = dist_base * (1.0 - 0.5 * strength + strength * u_smooth)
    elif move == "pedestal_up":
        # 电梯式垂直扫身：从腰胯中心平滑升至胸脸中心并微推景别，避免起始帧头顶出画
        rig = skel["rig"]
        y_lo = 0.60 * rig.hip_y + 0.40 * rig.chest_y
        y_hi = 0.60 * rig.eye_y + 0.40 * rig.chest_y
        tgt_smooth[:, 1] = y_lo + (y_hi - y_lo) * u_smooth
        dist_arr = dist_base * (0.98 - 0.16 * u_smooth)
    elif move == "truck_lr":
        yaw_arr = math.radians(yaw_deg) + math.radians(24.0 * strength) * (2.0 * u_smooth - 1.0)
    elif move == "arc_orbit":
        span_deg = 26.0 if target_mode == "ai_ref" else (48.0 * max(0.6, strength / 0.28))
        yaw_arr = math.radians(yaw_deg) + math.radians(span_deg) * (u_smooth - 0.5)
    elif move == "crane_drop":
        pitch_arr = math.radians(pitch_deg) * (1.0 - u_smooth) + math.radians(-5.0) * u_smooth
        dist_arr = dist_base * (1.28 - 0.28 * u_smooth)
    elif move == "vertigo":
        fov_arr = np.clip(fov_base + 10.0 * u_smooth - 4.0, 22.0, 46.0)
        dist_arr = dist_base * (np.tan(np.radians(fov_base * 0.5)) / np.tan(np.radians(fov_arr * 0.5)))
    elif move == "pov_interact":
        # 第一人称男友/前排互动视角：角色前冲时微退，保持眼神锁定；横屏防怼胸截腰适当拉远
        app = skel["kinetics"]["approach_vel"][s0:s1]
        if aspect >= 1.2:
            dist_arr = dist_base * (1.02 + 0.14 * app - 0.06 * u_smooth)
        else:
            dist_arr = dist_base * (0.88 + 0.16 * app - 0.08 * u_smooth)
        if target_mode == "social":
            pitch_arr += np.radians(1.2) * np.sin(2.0 * math.pi * 0.25 * (np.arange(length) / 30.0))
    elif move == "bullet_orbit":
        span_deg = 30.0 if target_mode == "ai_ref" else 85.0
        yaw_arr = math.radians(yaw_deg) + math.radians(span_deg) * u_smooth
        dist_arr = dist_base * 0.94

    # 节拍修饰：重心呼吸耦合（bounce_sync）
    if spec.accent == "bounce_sync" and target_mode == "social":
        lp = skel["kinetics"]["leg_power"][s0:s1]
        tgt_smooth[:, 1] -= 0.45 * skel["rig"].height_scale * lp
        roll_arr = np.radians(4.5) * np.sin(np.pi * u) * lp

    if target_mode == "ai_ref":
        roll_arr = np.clip(roll_arr, -math.radians(2.0), math.radians(2.0))
    else:
        roll_arr = np.clip(roll_arr, -math.radians(10.0), math.radians(10.0))

    # 球坐标 -> Three.js 相机世界坐标（角色默认面向 -Z，故 yaw=0 在目标的 -Z 侧）
    cam_pos = np.zeros((length, 3), dtype=np.float64)
    cos_p = np.cos(pitch_arr)
    cam_pos[:, 0] = tgt_smooth[:, 0] + dist_arr * cos_p * np.sin(yaw_arr)
    cam_pos[:, 1] = tgt_smooth[:, 1] + dist_arr * np.sin(pitch_arr)
    cam_pos[:, 2] = tgt_smooth[:, 2] - dist_arr * cos_p * np.cos(yaw_arr)

    return three_pose_to_vmd_cam(cam_pos, tgt_smooth, fov_deg=fov_arr, roll_rad=roll_arr)


GENRE_DEFAULT_PLANS: dict[str, tuple[str, ...]] = {
    "kpop": ("Establish_Full", "Idol_Cowboy", "Low_Power", "Killing_Bust_Push", "Ending_Fairy_CU"),
    "jazz": ("Body_Scan_Up", "Low_Power", "Silhouette_Rim_Profile", "Stage_Interaction_POV", "Ending_Fairy_CU"),
    "hiphop": ("Establish_Full", "Low_Power", "Footwork_Track", "Chorus_Arc", "Ending_Fairy_CU"),
    "guofeng": ("Scroll_Thirds_Lead", "Sleeve_Finger_Follow", "Lyrical_Parallax", "Back_Turn_Reveal", "Pullback_Wide_Outro"),
    "acg": ("Establish_Full", "Idol_Cowboy", "Stage_Interaction_POV", "Ending_Fairy_CU"),
    "groove": ("Establish_Full", "Footwork_Track", "Low_Power", "Chorus_Arc", "Ending_Fairy_CU"),
    "trendy_light": ("Establish_Full", "Footwork_Track", "Low_Power", "Chorus_Arc", "Ending_Fairy_CU"),
    "electronic": ("Establish_Full", "Low_Power", "Vertigo_Punch", "Killing_Bust_Push", "Ending_Fairy_CU"),
    "lyrical": ("Hand_Frame_Intro", "Lyrical_Parallax", "Silhouette_Rim_Profile", "Pullback_Wide_Outro"),
}
