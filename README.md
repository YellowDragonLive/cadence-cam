# Cadence-Cam · 跨平台 3D 舞蹈虚拟摄影指导引擎

> **Win / macOS / Linux 三端原生同构** · 仅依赖 `numpy + scipy` · 零大模型纯几何示范学习 · 0.3s 纯 CPU 线框取景器预览

## 🧭 五仓星型架构定位与职责边界（Architecture & Boundaries）

- **本仓唯一职责（3D 虚拟摄影指导 DP）**：专注单人 3D 舞蹈运镜——积木化分镜编排、2010s 人类大师运镜模仿学习、角色真实骨高自适应、三级防穿帮护盾、强拍切镜磁吸（`--beats-json`）与 3D 相机收尾协同（`--outro-mode seamless_loop|freeze_hold`）。
- **标准输入契约**：人体骨骼动作 `.vmd` + 角色 `.pmx`（读真实身高）+ 可选原厂相机 `.vmd` + 可选上游拍点网格 `--beats-json`（`cadence_beats.v1`）。
- **标准输出契约**：不穿帮相机轨迹 `.vmd` + `0.3s` 纯 CPU 线框取景器接触表 `.png` + `DP Argue` 结构化 JSON 报告。
- **绝对禁区（绝不越界）**：**绝不解码音频波形、绝不修改人体动作骨骼、绝不碰 Three.js 渲染与 2D 像素滤镜、绝不横向依赖其它四仓**。双平台入口：`bin/cadence-cam`（POSIX）/ `bin/cadence-cam.cmd`（Windows）。

## 核心特性
- **积木化编排（Composable Shot Bricks）**：内置 12 块工业界黄金积木（含 `Low_Power` 大腿发力 from below、`Body_Scan_Up`、`Ending_Fairy_CU`）+ 4 块独特创意积木（`Stage_Interaction_POV` 第一人称男友视角、`Bullet_Time_Orbit` 环绕子弹时间、`Keep_Legacy_Slice`、`Silhouette_Rim_Profile`）。
- **非大模型人类大师运镜模仿学习（SIGGRAPH *Camera Motion Graphs*）**：`learn` 子命令离线挖掘 2010s 人类手 K 镜头语料库，提纯 24 字节 Bezier 加减速手柄与 Toric 相对距离韵律，`< 50ms` 纯 CPU k-NN 检索复用。
- **`--pmx` 真实骨骼身高自适应**：毫秒级读取 `.pmx` 静息骨骼高度，完美适配 148cm 萝莉与 175cm+ 高跟御姐。
- **工业级三级防穿帮护盾**：个人空间三胶囊径向推远斥力 + 近裁面视锥下沿 Softplus 地板气垫 + 离线段内双向预判弹簧阻尼。
- **合格摄影师 `DP Argue` 协商协议**：违背动作动力学或 AI 稳像红线时主动反驳导演并递上 2 套替代提案（支持 `--force-director` 终裁）。

## 快速开始（三端统一命令）
```sh
# 1. 创建环境（Windows / macOS / Linux 通用）
uv venv .venv && uv pip install -e ".[dev]"

# 2. 体检 2010s 老镜头在 9:16 竖屏下的问题
bin/cadence-cam diagnose motion.vmd camera.vmd --pmx role.pmx --aspect 9:16 --json

# 3. 竖屏安全重构（消除出画与 180° 倒立滚转）
bin/cadence-cam retarget motion.vmd camera.vmd -o fixed_9x16.vmd --pmx role.pmx --target social --json

# 4. 导演搭积木（自动语义吸附发力峰值 + 0.3s 线框接触表）
bin/cadence-cam compose motion.vmd -o bricks.vmd --pmx role.pmx \
  --plan "intro:Establish_Full | mid:Low_Power | outro:Ending_Fairy_CU" --json
```
