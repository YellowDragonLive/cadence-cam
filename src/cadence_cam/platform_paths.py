"""三端跨平台路径与环境定位真源（Windows / macOS / Linux 零硬编码盘符）。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "cadence-cam"


def get_repo_root() -> Path:
    """返回 cadence-cam 仓库根目录（源码安装或可编辑安装均有效）。"""
    return Path(__file__).resolve().parents[2]


def get_app_state_dir(app_name: str = APP_NAME) -> Path:
    """按操作系统惯例返回应用状态持久化目录（不污染仓库工作区）。"""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA", "").strip()
        root = Path(base) if base else (Path.home() / "AppData" / "Local")
        return (root / app_name).resolve()
    if sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support" / app_name).resolve()
    xdg = os.environ.get("XDG_STATE_HOME", "").strip() or os.environ.get("XDG_DATA_HOME", "").strip()
    root = Path(xdg) if xdg else (Path.home() / ".local" / "share")
    return (root / app_name).resolve()


def get_default_bank_path() -> Path:
    """返回离线人类大神运镜先验库默认路径，支持环境变量 CADENCE_CAM_BANK 覆盖。"""
    env_p = os.environ.get("CADENCE_CAM_BANK", "").strip()
    if env_p:
        return Path(env_p).expanduser().resolve()
    return (get_repo_root() / "data" / "human_camera_bank.npz").resolve()


def resolve_venv_python(repo_dir: Path) -> Path | None:
    """跨平台定位指定仓库的 .venv Python 解释器（Win Scripts vs POSIX bin）。"""
    if sys.platform == "win32":
        cand = repo_dir / ".venv" / "Scripts" / "python.exe"
    else:
        cand = repo_dir / ".venv" / "bin" / "python"
    return cand if cand.is_file() else None
