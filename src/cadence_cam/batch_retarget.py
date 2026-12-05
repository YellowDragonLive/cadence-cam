"""语料库批量 9:16 竖屏相机重构（幂等跳过、原生竖屏免打扰、零退化熔断与 clean 无损回滚）。"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SKIP_PREFIXES = ("cam_track_", "cam_director_", "cam_fixed_")


def batch_retarget_corpus(
    pairs: list[dict[str, Any]],
    *,
    manifest_path: Path | str | None = None,
    aspect: str | float = "9:16",
    target_mode: str = "social",
    dry_run: bool = False,
    clean: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """批量安全转换语料库相机（支持幂等跳过、原生竖屏免打扰、零退化熔断与 clean 无损回滚）。"""
    from cadence_cam.retarget_and_diagnose import diagnose_camera, retarget_camera

    mp = Path(manifest_path).resolve() if manifest_path else None
    now_iso = datetime.now(timezone.utc).isoformat()

    if clean:
        removed_files: list[str] = []
        if mp and mp.is_file():
            try:
                old = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                old = {}
            for rec in old.get("records") or []:
                if rec.get("status") != "converted":
                    continue
                out_str = str(rec.get("out_vmd") or "")
                if not out_str:
                    continue
                p = Path(out_str)
                if p.is_file() and p.name.lower().endswith("_9x16.vmd"):
                    p.unlink()
                    removed_files.append(str(p))
            cleaned_payload = {
                "ok": True,
                "command": "batch_retarget",
                "mode": "clean",
                "timestamp": now_iso,
                "total": 0,
                "counts": {"converted": 0, "already_portrait": 0, "skipped": 0, "failed": 0},
                "removed_count": len(removed_files),
                "removed_files": removed_files,
                "records": [],
            }
            mp.parent.mkdir(parents=True, exist_ok=True)
            mp.write_text(json.dumps(cleaned_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "ok": True,
            "command": "batch_retarget",
            "mode": "clean",
            "timestamp": now_iso,
            "manifest_path": str(mp) if mp else "",
            "removed_count": len(removed_files),
            "removed_files": removed_files,
        }

    records: list[dict[str, Any]] = []
    counts = {"converted": 0, "already_portrait": 0, "skipped": 0, "failed": 0}

    for item in pairs:
        mot_raw = item.get("motion_vmd") or item.get("motion") or ""
        cam_raw = item.get("camera_vmd") or item.get("camera") or ""
        pmx_raw = item.get("pmx_path") or item.get("pmx") or None
        out_raw = item.get("out_vmd") or item.get("out") or ""

        cam_p = Path(cam_raw)
        cam_name_low = cam_p.name.lower()
        out_p = Path(out_raw) if out_raw else cam_p.with_name(f"{cam_p.stem}_9x16.vmd")

        if cam_name_low.endswith("_9x16.vmd") or cam_name_low.startswith(_SKIP_PREFIXES):
            counts["skipped"] += 1
            records.append({
                "motion_vmd": str(mot_raw),
                "camera_vmd": str(cam_raw),
                "out_vmd": "",
                "status": "skipped_generated",
            })
            continue

        if out_p.resolve() == cam_p.resolve():
            counts["failed"] += 1
            records.append({
                "motion_vmd": str(mot_raw),
                "camera_vmd": str(cam_raw),
                "out_vmd": "",
                "status": "failed",
                "error": "输出路径不得与源相机 VMD 相同，已拦截以防覆写或误删源文件",
            })
            continue

        if out_p.is_file() and not overwrite:
            counts["skipped"] += 1
            records.append({
                "motion_vmd": str(mot_raw),
                "camera_vmd": str(cam_raw),
                "out_vmd": str(out_p.resolve()),
                "status": "skipped_exists",
            })
            continue

        try:
            diag = diagnose_camera(mot_raw, cam_raw, pmx_path=pmx_raw, aspect=aspect)
            bm = diag["metrics"]
            if (
                bm["core_lost_pct"] <= 1.5
                and bm["full_limb_cut_pct"] <= 5.0
                and bm["max_roll_deg"] <= 20.0
            ):
                counts["already_portrait"] += 1
                records.append({
                    "motion_vmd": diag["motion_vmd"],
                    "camera_vmd": diag["camera_vmd"],
                    "out_vmd": "",
                    "status": "already_portrait",
                    "before_metrics": bm,
                })
                continue

            if dry_run:
                counts["skipped"] += 1
                records.append({
                    "motion_vmd": diag["motion_vmd"],
                    "camera_vmd": diag["camera_vmd"],
                    "out_vmd": str(out_p),
                    "status": "dry_run_convert",
                    "before_metrics": bm,
                })
                continue

            tmp_out = out_p.with_name(f".{out_p.stem}.retarget_tmp.vmd")
            try:
                rt = retarget_camera(
                    mot_raw,
                    cam_raw,
                    tmp_out,
                    pmx_path=pmx_raw,
                    aspect=aspect,
                    target_mode=target_mode,
                )
                am = rt["after_metrics"]
                if am["core_lost_pct"] > bm["core_lost_pct"] + 0.5:
                    counts["skipped"] += 1
                    records.append({
                        "motion_vmd": diag["motion_vmd"],
                        "camera_vmd": diag["camera_vmd"],
                        "out_vmd": "",
                        "status": "skipped_no_gain",
                        "before_metrics": bm,
                        "after_metrics": am,
                    })
                    continue

                out_p.parent.mkdir(parents=True, exist_ok=True)
                tmp_out.replace(out_p)
                counts["converted"] += 1
                records.append({
                    "motion_vmd": diag["motion_vmd"],
                    "camera_vmd": diag["camera_vmd"],
                    "out_vmd": str(out_p.resolve()),
                    "status": "converted",
                    "before_metrics": bm,
                    "after_metrics": am,
                })
            finally:
                if tmp_out.is_file():
                    tmp_out.unlink()
        except Exception as exc:  # noqa: BLE001
            counts["failed"] += 1
            records.append({
                "motion_vmd": str(mot_raw),
                "camera_vmd": str(cam_raw),
                "out_vmd": "",
                "status": "failed",
                "error": str(exc),
            })

    payload: dict[str, Any] = {
        "ok": True,
        "command": "batch_retarget",
        "mode": "dry_run" if dry_run else "convert",
        "timestamp": now_iso,
        "aspect": str(aspect),
        "target_mode": target_mode,
        "total": len(pairs),
        "counts": counts,
        "records": records,
    }
    if mp is not None:
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        payload["manifest_path"] = str(mp)
    return payload
