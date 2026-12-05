"""cadence-cam Agent-Native 跨平台 Headless CLI（6 大子命令 + 统一 `--json` 信封）。"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any

from cadence_cam.bricks import BRICK_CATALOG
from cadence_cam.composer_and_argue import compose_camera, diagnose_camera, retarget_camera
from cadence_cam.motion_graph_bank import learn_human_camera_corpus
from cadence_cam.platform_paths import get_default_bank_path
from cadence_cam.retarget_and_diagnose import batch_retarget_corpus
from cadence_cam.session_state import get_state_file_path, load_session_state, update_session_state
from cadence_cam.strategies import CAMERA_STRATEGY_PROFILES, compose_strategy_pack
from cadence_cam.viewfinder_sheet import render_viewfinder_sheet


class _JsonAwareParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise argparse.ArgumentError(None, message)


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False))
        return
    if not payload.get("ok"):
        print(f"[{payload.get('verdict', 'ERROR')}] {payload.get('message') or payload.get('error')}")
        for obj in payload.get("objections") or []:
            print(f"  - {obj.get('detail')}")
        if payload.get("fix_hint"):
            print(f"  fix_hint: {payload['fix_hint']}")
        return
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _cmd_learn(args: argparse.Namespace) -> int:
    out_npz = Path(args.out) if args.out else get_default_bank_path()
    res = learn_human_camera_corpus(
        args.corpus_dir,
        out_npz,
        max_dances=int(args.max_dances),
        max_clips=int(args.max_clips),
    )
    update_session_state(last_command="learn", last_bank_path=res["bank_path"])
    _emit(res, bool(args.json))
    return 0


def _cmd_diagnose(args: argparse.Namespace) -> int:
    res = diagnose_camera(
        args.motion,
        args.camera,
        pmx_path=args.pmx or None,
        aspect=args.aspect,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
    )
    update_session_state(
        last_command="diagnose",
        last_motion=res["motion_vmd"],
        last_camera=res["camera_vmd"],
        last_pmx=str(Path(args.pmx).expanduser().resolve()) if args.pmx else "",
    )
    _emit(res, bool(args.json))
    return 0


def _cmd_retarget(args: argparse.Namespace) -> int:
    res = retarget_camera(
        args.motion,
        args.camera,
        args.out,
        pmx_path=args.pmx or None,
        aspect=args.aspect,
        target_mode=args.target,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
    )
    if args.sheet:
        sheet_p = Path(res["out_vmd"]).with_suffix(".sheet.png")
        sh = render_viewfinder_sheet(
            args.motion,
            res["out_vmd"],
            sheet_p,
            pmx_path=args.pmx or None,
            aspect=args.aspect,
            start_frame=res["window"]["start_frame"],
            end_frame=res["window"]["end_frame"],
        )
        res["sheet_path"] = sh["sheet_path"]
    update_session_state(
        last_command="retarget",
        last_motion=str(Path(args.motion).resolve()),
        last_camera=res["out_vmd"],
        last_pmx=str(Path(args.pmx).expanduser().resolve()) if args.pmx else "",
    )
    _emit(res, bool(args.json))
    return 0


def _cmd_batch_retarget(args: argparse.Namespace) -> int:
    pairs: list[dict[str, Any]] = []
    if not args.clean:
        if not args.pairs_json:
            raise ValueError("batch-retarget 需要提供 --pairs-json（或在回滚时使用 --clean --manifest）")
        p = Path(args.pairs_json)
        if not p.is_file():
            raise FileNotFoundError(f"输入 pairs JSON 不存在: {p}")
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("--pairs-json 内容必须为 JSON 列表")
        pairs = raw
    res = batch_retarget_corpus(
        pairs,
        manifest_path=args.manifest or None,
        aspect=args.aspect,
        target_mode=args.target,
        dry_run=bool(args.dry_run),
        clean=bool(args.clean),
        overwrite=bool(args.overwrite),
    )
    _emit(res, bool(args.json))
    return 0


def _cmd_compose(args: argparse.Namespace) -> int:
    if args.pack_out_dir:
        strats = [s.strip() for s in str(args.pack_strategies or "").split(",") if s.strip()] or None
        pack_res = compose_strategy_pack(
            args.motion,
            args.pack_out_dir,
            strategies=strats,
            pmx_path=args.pmx or None,
            aspect=args.aspect,
            target_mode=args.target,
            start_frame=args.start_frame,
            end_frame=args.end_frame,
            beats_json=args.beats_json or None,
            outro_mode=args.outro_mode,
            render_sheets=bool(args.sheet),
        )
        _emit(pack_res, bool(args.json))
        return 0

    if not args.out:
        raise ValueError("单镜头编排必须提供 -o/--out 输出路径（或使用 --pack-out-dir 批量生成多策略包）")

    res = compose_camera(
        args.motion,
        args.out,
        pmx_path=args.pmx or None,
        legacy_camera_vmd=args.legacy_camera or None,
        plan_str=args.plan or None,
        genre=args.genre,
        strategy=args.strategy,
        edition=int(args.edition),
        aspect=args.aspect,
        target_mode=args.target,
        director_mode=args.director_mode,
        force_director=bool(args.force_director),
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        bank_path=args.bank or None,
        beats_json=args.beats_json or None,
        outro_mode=args.outro_mode,
    )
    if res.get("verdict") == "dp_argue":
        _emit(res, bool(args.json))
        return 3
    if args.sheet:
        sheet_p = Path(res["out_vmd"]).with_suffix(".sheet.png")
        sh = render_viewfinder_sheet(
            args.motion,
            res["out_vmd"],
            sheet_p,
            pmx_path=args.pmx or None,
            aspect=args.aspect,
            start_frame=res["window"]["start_frame"],
            end_frame=res["window"]["end_frame"],
        )
        res["sheet_path"] = sh["sheet_path"]
    update_session_state(
        last_command="compose",
        last_motion=str(Path(args.motion).resolve()),
        last_camera=res["out_vmd"],
        last_pmx=str(Path(args.pmx).expanduser().resolve()) if args.pmx else "",
    )
    _emit(res, bool(args.json))
    return 0


def _cmd_sheet(args: argparse.Namespace) -> int:
    st = load_session_state() if args.last else {}
    mot = args.motion or st.get("last_motion")
    cam = args.camera or st.get("last_camera")
    pmx = args.pmx or st.get("last_pmx")
    if not mot or not cam:
        raise ValueError("请指定 motion.vmd 与 camera.vmd，或传 --last 接续上一轮结果")
    out_png = Path(args.out) if args.out else Path(cam).with_suffix(".sheet.png")
    res = render_viewfinder_sheet(
        mot,
        cam,
        out_png,
        pmx_path=pmx or None,
        aspect=args.aspect,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        panels=int(args.panels),
    )
    _emit(res, bool(args.json))
    return 0


def _cmd_session(args: argparse.Namespace) -> int:
    _emit(
        {
            "ok": True,
            "command": "session",
            "state_file": str(get_state_file_path()),
            "default_bank": str(get_default_bank_path()),
            "state": load_session_state(),
        },
        bool(args.json),
    )
    return 0


def _cmd_strategies(args: argparse.Namespace) -> int:
    _emit(
        {
            "ok": True,
            "command": "strategies",
            "strategy_count": len(CAMERA_STRATEGY_PROFILES),
            "brick_count": len(BRICK_CATALOG),
            "strategies": [p.to_dict() for p in CAMERA_STRATEGY_PROFILES.values()],
            "bricks": [
                {
                    "brick_id": b.brick_id,
                    "zh_name": b.zh_name,
                    "category": b.category,
                    "focus": b.focus,
                    "rig_move": b.rig_move,
                    "force_hard_cut": b.force_hard_cut,
                }
                for b in BRICK_CATALOG.values()
            ],
        },
        bool(args.json),
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = _JsonAwareParser(
        prog="cadence-cam",
        description="Cadence-Cam 跨平台 3D 虚拟摄影指导（积木镜头 + 人类运镜模仿学习 + DP Argue + 0.3s 线框取景器）",
    )
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=_JsonAwareParser)

    p_ln = sub.add_parser("learn", help="非大模型离线挖掘 2010s 人类手 K 镜头语料库 -> human_camera_bank.npz")
    p_ln.add_argument("--corpus-dir", required=True, help="动作库根目录（只读扫描）")
    p_ln.add_argument("-o", "--out", default="", help="输出 .npz 先验库路径（默认 data/human_camera_bank.npz）")
    p_ln.add_argument("--max-dances", type=int, default=120)
    p_ln.add_argument("--max-clips", type=int, default=1200)
    p_ln.add_argument("--json", action="store_true")
    p_ln.set_defaults(func=_cmd_learn)

    p_dg = sub.add_parser("diagnose", help="体检老镜头在 9:16/16:9 下的出画率、切手脚率、Roll 与穿地风险")
    p_dg.add_argument("motion", help="人体动作 .vmd 路径")
    p_dg.add_argument("camera", help="相机 .vmd 路径")
    p_dg.add_argument("--pmx", default="", help="角色 .pmx 路径（精确读取真实身高）")
    p_dg.add_argument("--aspect", default="9:16", help="目标画幅（9:16 / 16:9 / 1:1）")
    p_dg.add_argument("--start-frame", type=int, default=None)
    p_dg.add_argument("--end-frame", type=int, default=None)
    p_dg.add_argument("--json", action="store_true")
    p_dg.set_defaults(func=_cmd_diagnose)

    p_rt = sub.add_parser("retarget", help="将 2010s 16:9 老镜头安全重构为 9:16 竖屏相机 VMD")
    p_rt.add_argument("motion", help="人体动作 .vmd 路径")
    p_rt.add_argument("camera", help="原相机 .vmd 路径")
    p_rt.add_argument("-o", "--out", required=True, help="输出重构相机 .vmd 路径")
    p_rt.add_argument("--pmx", default="", help="角色 .pmx 路径")
    p_rt.add_argument("--aspect", default="9:16")
    p_rt.add_argument("--target", choices=("social", "ai_ref"), default="social")
    p_rt.add_argument("--start-frame", type=int, default=None)
    p_rt.add_argument("--end-frame", type=int, default=None)
    p_rt.add_argument("--sheet", action=argparse.BooleanOptionalAction, default=True)
    p_rt.add_argument("--json", action="store_true")
    p_rt.set_defaults(func=_cmd_retarget)

    p_br = sub.add_parser("batch-retarget", help="批量将语料库 16:9 相机安全重构为 9:16 竖屏相机 VMD（含门禁与 clean 回滚）")
    p_br.add_argument("--pairs-json", default="", help="输入 JSON 列表文件，每项含 motion_vmd/camera_vmd(/pmx_path/out_vmd)")
    p_br.add_argument("--manifest", default="", help="输出/回滚清单 JSON 路径")
    p_br.add_argument("--aspect", default="9:16")
    p_br.add_argument("--target", choices=("social", "ai_ref"), default="social")
    p_br.add_argument("--dry-run", action="store_true")
    p_br.add_argument("--clean", action="store_true", help="按 --manifest 安全清理已生成的 *_9x16.vmd 并清空清单")
    p_br.add_argument("--overwrite", action="store_true")
    p_br.add_argument("--json", action="store_true")
    p_br.set_defaults(func=_cmd_batch_retarget)

    p_cp = sub.add_parser("compose", help="积木化编排全新镜头 VMD（支持 5 大氛围策略 / 同舞多版本 / 导演 --plan / DP Argue）")
    p_cp.add_argument("motion", help="人体动作 .vmd 路径")
    p_cp.add_argument("-o", "--out", default="", help="输出相机 .vmd 路径（与 --pack-out-dir 二选一）")
    p_cp.add_argument("--pmx", default="", help="角色 .pmx 路径（精确读取真实身高）")
    p_cp.add_argument("--legacy-camera", default="", help="可选：原厂相机 .vmd（供 Keep_Legacy_Slice 混搭）")
    p_cp.add_argument("--plan", default="", help="导演积木串（如 'intro:Establish_Full | mid:Low_Power | outro:Ending_Fairy_CU'）")
    p_cp.add_argument("--genre", choices=("kpop", "jazz", "hiphop", "guofeng", "acg"), default="kpop")
    p_cp.add_argument("--strategy", default="auto", help="电影氛围策略（auto/cinema_shenhe/intimate_fancam/kpop_power_cut/poetic_scroll/ensemble_stage）")
    p_cp.add_argument("--edition", type=int, default=0, help="同舞多版本序号（0/1/2...，自动镜像机位象限并轮换变体积木）")
    p_cp.add_argument("--pack-out-dir", default="", help="可选：一键输出同舞多策略镜头包目录（默认 3 套正交氛围）")
    p_cp.add_argument("--pack-strategies", default="", help="配合 --pack-out-dir 逗号分隔指定策略列表")
    p_cp.add_argument("--aspect", default="9:16")
    p_cp.add_argument("--target", choices=("social", "ai_ref"), default="social")
    p_cp.add_argument("--director-mode", choices=("negotiate", "strict"), default="negotiate")
    p_cp.add_argument("--force-director", action="store_true", help="无视摄影师异议强制按导演原意出片")
    p_cp.add_argument("--start-frame", type=int, default=None)
    p_cp.add_argument("--end-frame", type=int, default=None)
    p_cp.add_argument("--bank", default="", help="可选：指定人类运镜先验库 .npz 路径")
    p_cp.add_argument("--beats-json", default="", help="可选：上游 cadence-cut 导出的拍点网格 JSON（cadence_beats.v1）用于强拍磁吸切镜")
    p_cp.add_argument("--outro-mode", choices=("none", "seamless_loop", "freeze_hold", "pullback_wide"), default="none", help="可选：3D 相机收尾协同模式")
    p_cp.add_argument("--sheet", action=argparse.BooleanOptionalAction, default=True)
    p_cp.add_argument("--json", action="store_true")
    p_cp.set_defaults(func=_cmd_compose)

    p_sh = sub.add_parser("sheet", help="0.3 秒纯 CPU 渲染 5 宫格 2D 线框取景器接触表 PNG")
    p_sh.add_argument("motion", nargs="?", default="")
    p_sh.add_argument("camera", nargs="?", default="")
    p_sh.add_argument("-o", "--out", default="")
    p_sh.add_argument("--pmx", default="")
    p_sh.add_argument("--aspect", default="9:16")
    p_sh.add_argument("--start-frame", type=int, default=None)
    p_sh.add_argument("--end-frame", type=int, default=None)
    p_sh.add_argument("--panels", type=int, default=5)
    p_sh.add_argument("--last", action="store_true")
    p_sh.add_argument("--json", action="store_true")
    p_sh.set_defaults(func=_cmd_sheet)

    p_se = sub.add_parser("session", help="查看会话记忆与默认先验库路径")
    p_se.add_argument("--json", action="store_true")
    p_se.set_defaults(func=_cmd_session)

    p_st = sub.add_parser("strategies", help="列出全部 5 大氛围运镜策略与 21 块镜头积木目录")
    p_st.add_argument("--json", action="store_true")
    p_st.set_defaults(func=_cmd_strategies)

    return ap


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in raw_argv
    ap = build_parser()
    try:
        args = ap.parse_args(raw_argv)
        as_json = bool(getattr(args, "json", as_json))
        return int(args.func(args))
    except argparse.ArgumentError as exc:
        _emit({"ok": False, "error_type": "ArgumentError", "error": str(exc), "fix_hint": "请运行 bin/cadence-cam --help 查看合法参数"}, as_json)
        return 2
    except SystemExit as exc:
        code = int(exc.code) if isinstance(exc.code, int) else 1
        if code == 0:
            return 0
        _emit({"ok": False, "error_type": "ArgumentError", "error": f"CLI 参数退出 (exit={code})", "fix_hint": "请运行 bin/cadence-cam --help"}, as_json)
        return code
    except (FileNotFoundError, ValueError) as exc:
        _emit({"ok": False, "error_type": type(exc).__name__, "error": str(exc), "fix_hint": "请核对输入 VMD/PMX 路径与积木参数后重试"}, as_json)
        return 2
    except Exception as exc:  # noqa: BLE001
        _emit({"ok": False, "error_type": type(exc).__name__, "error": str(exc), "fix_hint": "请检查输入文件完整性或改用 --json 查看详细堆栈"}, as_json)
        return 1
