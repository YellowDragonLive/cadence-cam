"""SIGGRAPH *Camera Motion Graphs* 非大模型人类大神运镜模仿学习引擎。

核心流程（零大模型、纯 NumPy/SciPy 统计几何）：
  1. 离线挖掘 (`learn_human_camera_corpus`)：递归扫描动作库中的 2010s 人类手 K (motion.vmd, camera.vmd)，
     按硬切切分为原子镜头片段，剔除出画/穿地/倒立坏段，剥离世界绝对坐标，
     提取「身高归一化相对距离曲线 + 真实 24 字节 Bezier 手柄 + 4 维动作动力学耦合特征」，
     持久化为轻量 `human_camera_bank.npz`；
  2. 在线检索 (`retrieve_master_style`)：运行期 <50ms k-NN 检索最贴合当前积木与舞段动力学的真实大师片段，
     直接注入其 24 字节 Bezier 手柄与呼吸推进韵律，彻底告别僵硬程序味。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from cadence_cam.pmx_rig import STANDARD_TDA_RIG
from cadence_cam.projection_and_shield import compute_true_screen_roll_rad, vmd_cam_to_three_basis
from cadence_cam.skeleton_fk import FK_REQUIRED_BONES, reconstruct_skeleton_trajectory
from cadence_cam.vmd_io import (
    CAM_INTERP_EASE,
    CAM_INTERP_LINEAR,
    CAM_INTERP_SNAP_IN,
    CAM_INTERP_SOFT_OUT,
    read_vmd_bones,
    read_vmd_cameras,
    sample_camera_30fps,
)

# 内置兜底大师 Bezier 原型库（无离线 .npz 时保证单元测试与极简部署 100% 可用）
BUILTIN_MASTER_BEZIERS: dict[str, bytes] = {
    "Establish_Full": CAM_INTERP_SOFT_OUT,
    "Idol_Cowboy": CAM_INTERP_EASE,
    "Low_Power": CAM_INTERP_SNAP_IN,
    "Body_Scan_Up": CAM_INTERP_EASE,
    "Footwork_Track": CAM_INTERP_LINEAR,
    "Killing_Bust_Push": CAM_INTERP_SNAP_IN,
    "Back_Turn_Reveal": CAM_INTERP_SOFT_OUT,
    "Ending_Fairy_CU": CAM_INTERP_SOFT_OUT,
    "Chorus_Arc": CAM_INTERP_EASE,
    "Crane_Drop": CAM_INTERP_SNAP_IN,
    "Lyrical_Parallax": CAM_INTERP_SOFT_OUT,
    "Vertigo_Punch": CAM_INTERP_SNAP_IN,
    "Stage_Interaction_POV": CAM_INTERP_SOFT_OUT,
    "Bullet_Time_Orbit": CAM_INTERP_SNAP_IN,
    "Keep_Legacy_Slice": CAM_INTERP_LINEAR,
    "Silhouette_Rim_Profile": CAM_INTERP_SOFT_OUT,
    "Scroll_Thirds_Lead": CAM_INTERP_SOFT_OUT,
    "Sleeve_Finger_Follow": CAM_INTERP_SOFT_OUT,
}

_GUOFENG_KEYWORDS: tuple[str, ...] = (
    "古风", "国风", "兰若", "锦鲤", "扇", "伞", "相思", "红昭",
    "寄明月", "千灯", "广寒", "琵琶", "筝", "琴", "长安", "江南",
    "桃花", "青蛇", "丽人行", "霜降", "风月", "行云令", "醉伶", "倾杯",
    "春庭", "牵丝", "四合庄", "明月天涯", "千里邀月", "浪人琵琶", "遗世蒹葭",
    "霍元甲", "横竖撇点折",
)


def _infer_folder_genre(folder: Path) -> str:
    """根据目录路径/文件名中的古风特征词推断语料风格桶（`guofeng` 或 `pop`）。"""
    text = str(folder)
    if any(kw in text for kw in _GUOFENG_KEYWORDS):
        return "guofeng"
    return "pop"


def _classify_human_shot(mean_dist: float, mean_pitch_deg: float, mean_ty: float, fov: float) -> str:
    """将人类大神镜头片段自动归类到标准积木桶，便于检索对齐。"""
    if mean_dist < 18.0 and mean_ty > 13.5:
        return "Ending_Fairy_CU"
    if mean_pitch_deg < -10.0 and mean_ty < 12.5:
        return "Low_Power"
    if mean_dist < 28.0 and mean_ty > 12.0:
        return "Killing_Bust_Push"
    if mean_dist < 36.0:
        return "Idol_Cowboy"
    if fov <= 27.0:
        return "Lyrical_Parallax"
    return "Establish_Full"


def _discover_motion_camera_pairs(corpus_dir: Path, max_dances: int = 260) -> list[tuple[Path, Path]]:
    """在只读动作库目录中分层均衡配对 `(motion.vmd, camera.vmd)`，优先 100% 纳入古风再均匀采样 pop。"""
    if not corpus_dir.is_dir() or max_dances <= 0:
        return []
    # 按目录分组扫描 .vmd
    by_dir: dict[Path, list[Path]] = {}
    for p in corpus_dir.rglob("*.vmd"):
        by_dir.setdefault(p.parent, []).append(p)

    guofeng_pairs: list[tuple[Path, Path]] = []
    pop_pairs: list[tuple[Path, Path]] = []
    for folder in sorted(by_dir.keys()):
        vmds = sorted(by_dir[folder], key=lambda x: x.stat().st_size, reverse=True)
        if len(vmds) < 2:
            continue
        cam_cand: Path | None = None
        mot_cand: Path | None = None
        for v in vmds:
            low = v.name.lower()
            if cam_cand is None and any(k in low for k in ("cam", "カメラ", "镜头", "camera")):
                cam_cand = v
            elif mot_cand is None and not any(k in low for k in ("face", "lip", "mouth", "表情", "口", "cam", "カメラ")):
                mot_cand = v
        if cam_cand and mot_cand:
            g = _infer_folder_genre(folder)
            if g != "guofeng" and (
                _infer_folder_genre(mot_cand) == "guofeng" or _infer_folder_genre(cam_cand) == "guofeng"
            ):
                g = "guofeng"
            if g == "guofeng":
                guofeng_pairs.append((mot_cand, cam_cand))
            else:
                pop_pairs.append((mot_cand, cam_cand))

    selected: list[tuple[Path, Path]] = list(guofeng_pairs[:max_dances])
    rem = max_dances - len(selected)
    if rem > 0 and pop_pairs:
        if len(pop_pairs) <= rem:
            selected.extend(pop_pairs)
        else:
            pick_idxs = np.linspace(0, len(pop_pairs) - 1, rem, dtype=int)
            seen: set[int] = set()
            for idx in pick_idxs.tolist():
                if idx not in seen:
                    seen.add(idx)
                    selected.append(pop_pairs[idx])
    return selected


def learn_human_camera_corpus(
    corpus_dir: Path | str,
    out_npz: Path | str,
    *,
    max_dances: int = 260,
    max_clips: int = 2400,
) -> dict[str, Any]:
    """扫描真实 2010s 人类手 K 镜头语料库，提炼 Toric 相对距离曲线与 24B Bezier 原型并落盘 `.npz`。"""
    root = Path(corpus_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"语料库目录不存在: {root}")
    pairs = _discover_motion_camera_pairs(root, max_dances=max_dances)

    clip_labels: list[str] = []
    clip_genres: list[str] = []
    clip_kinetics: list[list[float]] = []  # [leg_power, hand_detail, spin_air, dur_sec]
    clip_dist_curves: list[list[float]] = []  # 16 点归一化距离曲线
    clip_beziers: list[list[int]] = []  # 24 字节 Bezier 手柄

    dances_ok = 0
    for mot_p, cam_p in pairs:
        if len(clip_labels) >= max_clips:
            break
        pair_genre = _infer_folder_genre(mot_p.parent)
        if pair_genre != "guofeng" and (
            _infer_folder_genre(mot_p) == "guofeng" or _infer_folder_genre(cam_p) == "guofeng"
        ):
            pair_genre = "guofeng"
        try:
            cams = read_vmd_cameras(cam_p)
            if len(cams) < 8:
                continue
            bones = read_vmd_bones(mot_p, bone_filter=FK_REQUIRED_BONES)
            if not bones:
                continue
            max_f = min(cams[-1].frame, 3600)
            if max_f < 90:
                continue
            skel = reconstruct_skeleton_trajectory(bones, STANDARD_TDA_RIG, start_frame=0, end_frame=max_f)
            cam_s30, cuts = sample_camera_30fps(cams, 0, max_f)
            cam_pos, tgt_pos, _, _, _, fov = vmd_cam_to_three_basis(cam_s30)

            bounds = [0] + [c for c in cuts if 0 < c < max_f] + [max_f]
            dances_ok += 1
            for i in range(len(bounds) - 1):
                if len(clip_labels) >= max_clips:
                    break
                s0, s1 = bounds[i], bounds[i + 1]
                span = s1 - s0
                if span < 45 or span > 240:  # 1.5s ~ 8.0s 有效镜头段
                    continue
                seg_cam = cam_s30[s0:s1]
                seg_pos = cam_pos[s0:s1]
                seg_tgt = tgt_pos[s0:s1]
                if not (np.all(np.isfinite(seg_cam)) and np.all(np.isfinite(seg_pos))):
                    continue
                # 剔除穿地板或 180° 倒立畸变坏段（基于真实屏幕地平线滚转角）
                if float(np.min(seg_pos[:, 1])) < 0.3:
                    continue
                true_roll_deg = np.abs(np.degrees(compute_true_screen_roll_rad(seg_cam)))
                if float(np.max(true_roll_deg)) > 25.0:
                    continue
                dists = np.abs(seg_cam[:, 0])
                mean_d = float(np.mean(dists))
                if mean_d < 5.0 or mean_d > 110.0:
                    continue

                diff = seg_tgt - seg_pos
                pitch_deg = float(np.degrees(np.mean(np.arcsin(np.clip(diff[:, 1] / np.maximum(np.linalg.norm(diff, axis=-1), 1e-4), -0.99, 0.99)))))
                label = _classify_human_shot(mean_d, -pitch_deg, float(np.mean(seg_tgt[:, 1])), float(np.mean(fov[s0:s1])))

                # 提取 16 点归一化距离韵律曲线
                d_norm = np.interp(np.linspace(0.0, 1.0, 16), np.linspace(0.0, 1.0, span), dists / max(mean_d, 1e-4))
                # 提取该段内代表性人类手 K 24B Bezier 手柄
                mid_f = (s0 + s1) // 2
                seg_kfs = [k for k in cams if s0 < k.frame <= s1]
                rep_kf = min(seg_kfs, key=lambda k: abs(k.frame - mid_f)) if seg_kfs else cams[0]
                bez = list(rep_kf.interp24[:24]) if len(rep_kf.interp24) == 24 else list(CAM_INTERP_EASE)

                kin = skel["kinetics"]
                k_vec = [
                    float(np.mean(kin["leg_power"][s0:s1])),
                    float(np.mean(kin["hand_detail"][s0:s1])),
                    float(np.mean(kin["spin_air"][s0:s1])),
                    round(span / 30.0, 3),
                ]
                clip_labels.append(label)
                clip_genres.append(pair_genre)
                clip_kinetics.append(k_vec)
                clip_dist_curves.append([round(float(x), 4) for x in d_norm])
                clip_beziers.append(bez)
        except Exception:  # noqa: BLE001
            continue

    dst = Path(out_npz).expanduser().resolve()
    if not clip_labels and dst.is_file() and dst.stat().st_size > 1024:
        raise ValueError(f"未在 {root} 中挖掘到有效人类镜头片段，已拒绝覆写现有先验库: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dst,
        labels=np.array(clip_labels, dtype="U32"),
        genres=np.array(clip_genres, dtype="U16"),
        kinetics=np.array(clip_kinetics, dtype=np.float32) if clip_kinetics else np.zeros((0, 4), dtype=np.float32),
        dist_curves=np.array(clip_dist_curves, dtype=np.float32) if clip_dist_curves else np.zeros((0, 16), dtype=np.float32),
        beziers=np.array(clip_beziers, dtype=np.uint8) if clip_beziers else np.zeros((0, 24), dtype=np.uint8),
    )

    label_hist: dict[str, int] = {}
    for lb in clip_labels:
        label_hist[lb] = label_hist.get(lb, 0) + 1
    genre_hist: dict[str, int] = {}
    for gn in clip_genres:
        genre_hist[gn] = genre_hist.get(gn, 0) + 1

    return {
        "ok": True,
        "command": "learn",
        "corpus_dir": str(root),
        "bank_path": str(dst),
        "pairs_found": len(pairs),
        "dances_mined": dances_ok,
        "clips_saved": len(clip_labels),
        "bank_size_kb": round(dst.stat().st_size / 1024.0, 2),
        "label_distribution": label_hist,
        "genre_distribution": genre_hist,
    }


def load_camera_bank(bank_path: Path | str | None) -> dict[str, np.ndarray] | None:
    if bank_path is None:
        return None
    p = Path(bank_path).expanduser()
    if not p.is_file():
        return None
    try:
        with np.load(p, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}
    except Exception:  # noqa: BLE001
        return None


def retrieve_master_style(
    brick_id: str,
    dur_sec: float,
    kinetic_vec: tuple[float, float, float],
    bank: dict[str, np.ndarray] | None,
    *,
    genre: str = "kpop",
) -> dict[str, Any]:
    """k-NN 检索最匹配当前积木与舞段动力学的真实人类手 K Bezier 曲线与距离韵律。"""
    fallback_bez = BUILTIN_MASTER_BEZIERS.get(brick_id, CAM_INTERP_EASE)
    if not bank or len(bank.get("labels", [])) == 0:
        return {"source": "builtin_archetype", "interp24": fallback_bez, "dist_ratio_curve": np.ones(16)}

    labels = bank["labels"]
    kinetics = bank["kinetics"]
    dist_curves = bank["dist_curves"]
    beziers = bank["beziers"]
    genres_arr = bank.get("genres")
    has_genres = genres_arr is not None and len(genres_arr) == len(labels)
    g_req = str(genre or "kpop").strip().lower()

    idxs = np.array([], dtype=np.int64)
    matched_genre = "any"
    if has_genres and g_req == "guofeng":
        gf_mask = genres_arr == "guofeng"
        idxs = np.where(gf_mask & (labels == brick_id))[0]
        if len(idxs) > 0:
            matched_genre = "guofeng"
        else:
            idxs = np.where(gf_mask)[0]
            if len(idxs) > 0:
                matched_genre = "guofeng"

    if len(idxs) == 0:
        idxs = np.where(labels == brick_id)[0]
    if len(idxs) == 0:
        idxs = np.arange(len(labels))

    q = np.array([kinetic_vec[0], kinetic_vec[1], kinetic_vec[2], float(dur_sec)], dtype=np.float64)
    weights = np.array([1.2, 1.2, 1.0, 0.25], dtype=np.float64)
    cand_k = kinetics[idxs].astype(np.float64)
    dists = np.linalg.norm((cand_k - q[None, :]) * weights[None, :], axis=-1)
    best_local = int(np.argmin(dists))
    best_idx = int(idxs[best_local])

    return {
        "source": "human_camera_bank",
        "matched_index": best_idx,
        "matched_genre": str(genres_arr[best_idx]) if has_genres else matched_genre,
        "match_distance": round(float(dists[best_local]), 4),
        "interp24": bytes(beziers[best_idx].tolist()),
        "dist_ratio_curve": dist_curves[best_idx].astype(np.float64),
    }
