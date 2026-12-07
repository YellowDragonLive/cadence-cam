# Cadence-Cam 项目交接与契约锚点 (`HANDOFF.md`)

- **仓库根**：`X:\ai_tool\cadence-cam` · 远端 `https://github.com/YellowDragonLive/cadence-cam.git`
- **跨平台标准**：
  - `bin/cadence-cam`（纯 LF POSIX sh）+ `bin/cadence-cam.cmd`（纯 ASCII + CRLF）+ `pyproject.toml [project.scripts]`；
  - 源码仅依赖 `numpy` / `scipy`，严禁硬编码盘符、`cmd.exe` 或 `Scripts\python.exe`；
  - 单文件 `< 650` 行，`skill/SKILL.md` `< 80` 行。
- **职责边界与拒单铁律**：仅负责 3D 虚拟摄影指导（人体动作 `.vmd` + 可选 `.pmx` + `--beats-json` -> 相机 `.vmd`）；原生支持 `--outro-mode none|pullback_wide|freeze_hold|seamless_loop`（其中 `seamless_loop` 自动对齐首尾同景别、末镜零硬切并五次多项式闭环回首帧）。凡越界传入音视频、PMX 错位、纯相机 `.vmd` 或非相机收尾模式，统一抛出带前缀 `RESPONSIBILITY_REJECTED [cadence-cam -> <correct_owner>]: ` 的 `ValueError` 并反馈正确归属模块。
- **必跑验证**：`.venv/Scripts/python.exe -m pytest tests -v`（POSIX: `.venv/bin/python -m pytest tests -v`）。
- **设计总纲**：`docs/架构规约与镜头积木图鉴_v0.1.md`。
