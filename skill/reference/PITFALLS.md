# Cadence-Cam 积木代号速查与工程防坑手册

## 一、12 块工业界黄金积木 + 4 块高光独特积木

- **基础底盘**：`Establish_Full`（开场定场全身）、`Idol_Cowboy`（美式七分直拍，大腿中段以上不切膝盖）
- **力量与性感**：`Low_Power`（大腿发力 from below 仰拍）、`Body_Scan_Up`（电梯式从脚扫到脸）、`Footwork_Track`（下盘步法横移）
- **情绪与神态**：`Killing_Bust_Push`（胸上急推抓手势/眼神）、`Back_Turn_Reveal`（背影回眸）、`Ending_Fairy_CU`（片尾打歌妖精怼脸）
- **副歌大招**：`Chorus_Arc`（副歌圆弧绕行）、`Crane_Drop`（摇臂俯冲落定）、`Lyrical_Parallax`（古风慢轨反移留白）、`Vertigo_Punch`（希区柯克变焦）
- **独特创意积木**：`Stage_Interaction_POV`（第一人称男友/舞台互动视角）、`Bullet_Time_Orbit`（环绕定格子弹时间）、`Keep_Legacy_Slice`（2010s 原厂神镜切片混搭）、`Silhouette_Rim_Profile`（侧逆光轮廓/侧颜剪影杀）

## 二、常见避坑红线

1. **绝不跨硬切平滑**：$\Delta f \le 1$ 硬切帧两侧严禁做低通滤波，否则切镜会变成晕眩高速横甩。
2. **全局帧号严守 `[start_frame, end_frame]`**：写出的 `camera.vmd` 保留源动作全局帧号，禁止归零裁切，确保与 `vmd-studio` `[AR-05]` 零拷贝时间线 100% 咬合。
3. **三级防穿帮护盾默认开启**：头部/躯干三胶囊径向推远斥力 + 近裁面视锥下沿 `softplus` 地板气垫 + 段内双向预判弹簧阻尼。
4. **三端跨平台红线**：`bin/cadence-cam` 保持纯 LF POSIX sh，`bin/cadence-cam.cmd` 保持纯 ASCII + CRLF；源码严禁出现盘符硬编码或 `cmd.exe`。
