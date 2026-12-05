"""跨平台工程契约与代码卫生守卫测试（Windows / macOS / Linux 三端同构）。"""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_dual_launchers_byte_contracts() -> None:
    """守卫同名双生启动器：bin/cadence-cam 为纯 LF POSIX sh，bin/cadence-cam.cmd 为纯 ASCII + CRLF。"""
    sh_p = REPO_ROOT / "bin" / "cadence-cam"
    cmd_p = REPO_ROOT / "bin" / "cadence-cam.cmd"
    assert sh_p.is_file() and cmd_p.is_file()

    sh_raw = sh_p.read_bytes()
    assert sh_raw.startswith(b"#!/usr/bin/env sh\n"), "POSIX 启动器必须以 #!/usr/bin/env sh LF 开头"
    assert b"\r" not in sh_raw, "POSIX bin/cadence-cam 严禁包含 CR 字节"

    cmd_raw = cmd_p.read_bytes()
    assert all(b <= 127 for b in cmd_raw), "Windows bin/cadence-cam.cmd 必须 100% 纯 ASCII"
    assert b"\r\n" in cmd_raw, "Windows bin/cadence-cam.cmd 必须使用 CRLF"
    assert b"\n" not in cmd_raw.replace(b"\r\n", b""), "Windows bin/cadence-cam.cmd 存在孤立 LF"


def test_src_zero_hardcoded_os_paths_and_line_budget() -> None:
    """守卫 src/ 下严禁出现硬编码盘符、cmd.exe 或超 650 行巨石文件。"""
    src_root = REPO_ROOT / "src" / "cadence_cam"
    forbidden = re.compile(r"(?:[A-Za-z]:\\|cmd\.exe|taskkill|powershell\.exe)")
    for py in sorted(src_root.rglob("*.py")):
        txt = py.read_text(encoding="utf-8")
        lines = txt.splitlines()
        assert len(lines) < 650, f"{py.name} 行数超标 ({len(lines)} >= 650)"
        assert "\r\n" not in txt, f"{py.name} 必须为纯 LF 行尾"
        m = forbidden.search(txt)
        assert m is None, f"{py.name} 存在禁止的 Windows 硬编码耦合: {m.group(0)!r}"


def test_skill_md_concise_and_cross_platform() -> None:
    """守卫 skill/SKILL.md 严格 < 80 行且统一示范三端无后缀 bin/cadence-cam 命令。"""
    sk = REPO_ROOT / "skill" / "SKILL.md"
    assert sk.is_file()
    txt = sk.read_text(encoding="utf-8")
    lines = txt.splitlines()
    assert len(lines) < 80, f"skill/SKILL.md 超过 80 行限制: {len(lines)}"
    assert "bin/cadence-cam " in txt
    assert ".cmd" not in txt, "SKILL.md 命令示例应使用三端通用无后缀 bin/cadence-cam"
    assert "dp_argue" in txt and "--pmx" in txt
