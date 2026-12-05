"""跨平台原子写入会话记忆（`last_session.json`，供 `--last` 跨回合接续）。"""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from cadence_cam.platform_paths import get_app_state_dir


def get_state_file_path() -> Path:
    override = os.environ.get("CADENCE_CAM_STATE_FILE", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return (get_app_state_dir() / "last_session.json").resolve()


def load_session_state() -> dict[str, Any]:
    path = get_state_file_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def update_session_state(**fields: Any) -> dict[str, Any]:
    state = load_session_state()
    for k, v in fields.items():
        if v is not None:
            state[k] = v
    state["updated_at"] = round(time.time(), 3)
    path = get_state_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return state
