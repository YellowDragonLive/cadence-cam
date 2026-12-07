---
name: cadence-cam
description: 跨平台 3D 舞蹈虚拟摄影指导（Win/macOS/Linux 统一 `bin/cadence-cam`）。支持 2010s 老镜头竖屏 9:16 重构、21 块镜头积木编排（含申鹤同款手势破焦/脊柱斜角/转身甩镜冲脸/尾拍硬切极远景孤影）、5 大氛围运镜策略与同舞多版本正交发包、DP Argue 协商与 0.3s 线框取景器审查。不用于音频切歌（交 cadence-cut）、视频后期特效（交 cadence-post）或 3D 渲染（交 vmd-studio）。
---

# Cadence-Cam · 跨平台 3D 舞蹈虚拟摄影指导

**三端统一入口**（Windows / macOS / Linux 统一 `bin/cadence-cam`，自动锁 `.venv`）：
`bin/cadence-cam <子命令> [参数] --json`
> **唯一职责与拒单铁律**：3D 虚拟摄影指导——只吃人体 `.vmd` + `.pmx` + 可选 `--beats-json`，产出防穿帮相机 `.vmd`（支持强拍磁吸与 `--outro-mode none|pullback_wide|freeze_hold|seamless_loop`，其中 `seamless_loop` 原生首尾同景别零硬切闭环）及 0.3s 线框表；**绝不解码音频、绝不改人体骨骼、绝不碰渲染与 2D 滤镜**。越界输入（音视频 / PMX 错位 / 纯相机 VMD / 非法收尾档位）一律抛出 `RESPONSIBILITY_REJECTED [cadence-cam -> <correct_owner>]: ` 拒单并指明正确归属模块。

## 意图路由表

| 用户意图 | 标准命令 |
| :--- | :--- |
| 离线学习 2010s 人类手 K 镜头库 | `bin/cadence-cam learn --corpus-dir <library_dir> --json` |
| 体检老镜头在 9:16 下是否出画/倒立 | `bin/cadence-cam diagnose <motion.vmd> <cam.vmd> --pmx <role.pmx> --aspect 9:16 --json` |
| 将老 16:9 镜头重构为 9:16 竖屏 | `bin/cadence-cam retarget <motion.vmd> <cam.vmd> -o <out.vmd> --pmx <role.pmx> --target social\|ai_ref --json` |
| 按氛围策略一键出片（5 大策略） | `bin/cadence-cam compose <motion.vmd> -o <out.vmd> --pmx <role.pmx> --strategy cinema_shenhe --edition 0 --json` |
| 同舞一键出 3 套正交氛围镜头包 | `bin/cadence-cam compose <motion.vmd> --pack-out-dir <dir> --pmx <role.pmx> --aspect 9:16 --json` |
| 查看全部 5 大策略与 21 块积木 | `bin/cadence-cam strategies --json` |
| 有导演要求：按积木串搭镜头 | `bin/cadence-cam compose <motion.vmd> -o <out.vmd> --pmx <role.pmx> --plan "intro:Hand_Frame_Intro \| mid:Whip_Orbit_Snap_CU \| outro:Contrast_Extreme_Wide_Outro" --json` |
| 0.3s 线框取景器肉眼审镜 | `bin/cadence-cam sheet <motion.vmd> <cam.vmd> --pmx <role.pmx> --aspect 9:16 --json` |

## DP Argue 协商与 Fatal Veto 红线
1. **必须传 `--pmx`**：已知角色模型时必传 `--pmx <role.pmx>` 读取真实骨骼身高（萝莉与御姐身高差可达 30cm）。
2. **尊重摄影师 Argue**：若 `compose` 返回 `verdict: "dp_argue"`（退出码 `3`），必须将 `objections` 与 `counter_proposals` 呈现给用户决策，严禁未经确认私自加 `--force-director`。
3. **双终端铁律**：喂 Seedance 2.0 / AI 参考片必传 `--target ai_ref`（0 硬切、Roll $\le 2^\circ$、零抖）；直发抖音/B站传 `--target social`。
4. **先看 `sheet.png` 再进 3D 渲染**：任何新生成的 `camera.vmd` 必看 0.3s 线框接触表，确认头/手/脚均在安全区内。

更多积木代号速查与防穿帮细则见 `reference/PITFALLS.md`。
