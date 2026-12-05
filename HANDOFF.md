# Cadence-Cam 项目交接与契约锚点 (`HANDOFF.md`)

- **仓库根**：`X:\ai_tool\cadence-cam` · 远端 `https://github.com/YellowDragonLive/cadence-cam.git`
- **跨平台标准**：
  - `bin/cadence-cam`（纯 LF POSIX sh）+ `bin/cadence-cam.cmd`（纯 ASCII + CRLF）+ `pyproject.toml [project.scripts]`；
  - 源码仅依赖 `numpy` / `scipy`，严禁硬编码盘符、`cmd.exe` 或 `Scripts\python.exe`；
  - 单文件 `< 650` 行，`skill/SKILL.md` `< 80` 行。
- **必跑验证**：`.venv/Scripts/python.exe -m pytest tests -v`（POSIX: `.venv/bin/python -m pytest tests -v`）。
- **设计总纲**：`docs/架构规约与镜头积木图鉴_v0.1.md`。
