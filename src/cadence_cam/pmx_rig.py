"""纯 Python 毫秒级 `--pmx` 静态骨骼树读取器（真实角色身高自适应）。

支持 PMX 2.0 / 2.1（UTF-16LE 与 UTF-8，任意索引字节宽），仅跳过顶点/面/材质段读取骨骼静息坐标，
兼顾 148cm 萝莉角色（如千夏 Chika）与 175cm+ 高跟御姐角色（如耀嘉音 Astra），杜绝特写拍歪。
"""
from __future__ import annotations

import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RigMetrics:
    """角色静息关键解剖高度（MMD 单位，1 单位 ≈ 8cm）。"""

    source: str
    model_name: str
    head_top_y: float
    eye_y: float
    neck_y: float
    chest_y: float
    hip_y: float
    thigh_mid_y: float
    knee_y: float
    ankle_y: float
    shoulder_half_w: float
    arm_upper_len: float
    arm_lower_len: float

    @property
    def total_height(self) -> float:
        return max(12.0, self.head_top_y)

    @property
    def height_scale(self) -> float:
        return self.total_height / 19.6

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_height"] = round(self.total_height, 3)
        d["height_scale"] = round(self.height_scale, 4)
        d["rig_baked"] = self.source != "standard_tda"
        return d


STANDARD_TDA_RIG = RigMetrics(
    source="standard_tda",
    model_name="Standard_TDA_158cm",
    head_top_y=19.6,
    eye_y=17.0,
    neck_y=15.6,
    chest_y=14.0,
    hip_y=11.2,
    thigh_mid_y=8.2,
    knee_y=5.6,
    ankle_y=1.1,
    shoulder_half_w=1.6,
    arm_upper_len=2.56,
    arm_lower_len=2.56,
)


class _PmxReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 4
        self.encoding = "utf-16le"
        self.add_uv = 0
        self.v_idx = 2
        self.t_idx = 1
        self.m_idx = 1
        self.b_idx = 2

    def u8(self) -> int:
        v = self.data[self.pos]
        self.pos += 1
        return v

    def i32(self) -> int:
        v = struct.unpack_from("<i", self.data, self.pos)[0]
        self.pos += 4
        return int(v)

    def f32(self) -> float:
        v = struct.unpack_from("<f", self.data, self.pos)[0]
        self.pos += 4
        return float(v)

    def vec3(self) -> tuple[float, float, float]:
        x, y, z = struct.unpack_from("<3f", self.data, self.pos)
        self.pos += 12
        return (float(x), float(y), float(z))

    def skip(self, n: int) -> None:
        if n < 0 or self.pos + n > len(self.data):
            raise IndexError("PMX 二进制越界")
        self.pos += n

    def text(self) -> str:
        length = self.i32()
        if length <= 0:
            return ""
        raw = self.data[self.pos : self.pos + length]
        self.skip(length)
        return raw.decode(self.encoding, errors="replace")

    def signed_index(self, size: int) -> int:
        fmt = {1: "<b", 2: "<h", 4: "<i"}.get(size, "<i")
        v = struct.unpack_from(fmt, self.data, self.pos)[0]
        self.pos += size
        return int(v)


def _dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return float(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5)


def read_pmx_rig_metrics(pmx_path: Path | str | None = None) -> RigMetrics:
    """读取 `.pmx` 模型真实静态骨骼高度；未传路径时返回标准 TDA 基准。"""
    if pmx_path is None or not str(pmx_path).strip():
        return STANDARD_TDA_RIG
    src = Path(pmx_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"PMX 角色模型不存在: {src}")

    data = src.read_bytes()
    if len(data) < 32 or data[:4] != b"PMX ":
        raise ValueError(f"非法 PMX 文件头: {src.name}")

    r = _PmxReader(data)
    _ver = r.f32()
    g_cnt = r.u8()
    g = [r.u8() for _ in range(g_cnt)]
    r.encoding = "utf-16le" if (g[0] if g_cnt > 0 else 0) == 0 else "utf-8"
    r.add_uv = g[1] if g_cnt > 1 else 0
    r.v_idx = g[2] if g_cnt > 2 else 2
    r.t_idx = g[3] if g_cnt > 3 else 1
    r.m_idx = g[4] if g_cnt > 4 else 1
    r.b_idx = g[5] if g_cnt > 5 else 2

    model_name = r.text() or src.stem
    r.text()  # name_en
    r.text()  # comment
    r.text()  # comment_en

    # 跳过顶点、面、贴图、材质段
    v_cnt = r.i32()
    for _ in range(v_cnt):
        r.skip(32 + r.add_uv * 16)
        wt = r.u8()
        if wt == 0:
            r.skip(r.b_idx)
        elif wt == 1:
            r.skip(r.b_idx * 2 + 4)
        elif wt in (2, 4):
            r.skip(r.b_idx * 4 + 16)
        elif wt == 3:
            r.skip(r.b_idx * 2 + 40)
        else:
            raise ValueError(f"未知 PMX 顶点权重类型: {wt}")
        r.skip(4)

    surf_cnt = r.i32()
    r.skip(surf_cnt * r.v_idx)
    for _ in range(r.i32()):
        r.text()
    for _ in range(r.i32()):
        r.text()
        r.text()
        r.skip(16 + 12 + 4 + 12 + 1 + 16 + 4 + r.t_idx * 2 + 1)
        toon_ref = r.u8()
        r.skip(r.t_idx if toon_ref == 0 else 1)
        r.text()
        r.i32()

    # 读取骨骼表
    b_cnt = r.i32()
    bone_pos: dict[str, tuple[float, float, float]] = {}
    for _ in range(b_cnt):
        b_name = r.text()
        r.text()
        pos = r.vec3()
        r.signed_index(r.b_idx)  # parent
        r.skip(4)  # layer
        flags = struct.unpack_from("<H", r.data, r.pos)[0]
        r.pos += 2
        if flags & 0x0001:
            r.signed_index(r.b_idx)
        else:
            r.skip(12)
        if flags & 0x0300:
            r.signed_index(r.b_idx)
            r.skip(4)
        if flags & 0x0400:
            r.skip(12)
        if flags & 0x0800:
            r.skip(24)
        if flags & 0x2000:
            r.skip(4)
        if flags & 0x0020:  # IK
            r.signed_index(r.b_idx)
            r.skip(8)
            for _ in range(r.i32()):
                r.signed_index(r.b_idx)
                if r.u8():
                    r.skip(24)
        if b_name and b_name not in bone_pos:
            bone_pos[b_name] = pos

    def _y(names: tuple[str, ...], fallback: float) -> float:
        vals = [bone_pos[k][1] for k in names if k in bone_pos and bone_pos[k][1] > 0.1]
        return float(sum(vals) / len(vals)) if vals else fallback

    hip_y = _y(("下半身", "腰", "センター"), STANDARD_TDA_RIG.hip_y)
    scale = max(0.65, min(1.5, hip_y / STANDARD_TDA_RIG.hip_y))
    chest_y = _y(("上半身2", "上半身"), hip_y + 2.8 * scale)
    neck_y = _y(("首",), chest_y + 1.6 * scale)
    head_y = _y(("頭",), neck_y + 0.9 * scale)
    eye_y = _y(("左目", "右目", "両目"), head_y + 0.9 * scale)
    head_top_y = max(eye_y + 1.5 * scale, head_y + 2.3 * scale)
    knee_y = _y(("左ひざ", "右ひざ"), hip_y * 0.50)
    ankle_y = _y(("左足首", "右足首"), hip_y * 0.10)
    thigh_mid_y = 0.5 * (hip_y + knee_y)

    # 手臂真实长度
    sh_w = STANDARD_TDA_RIG.shoulder_half_w * scale
    if "左腕" in bone_pos and "右腕" in bone_pos:
        sh_w = max(0.8, 0.5 * abs(bone_pos["左腕"][0] - bone_pos["右腕"][0]))
    arm_u = STANDARD_TDA_RIG.arm_upper_len * scale
    arm_l = STANDARD_TDA_RIG.arm_lower_len * scale
    if "左腕" in bone_pos and "左ひじ" in bone_pos:
        arm_u = max(1.2, _dist3(bone_pos["左腕"], bone_pos["左ひじ"]))
    if "左ひじ" in bone_pos and "左手首" in bone_pos:
        arm_l = max(1.2, _dist3(bone_pos["左ひじ"], bone_pos["左手首"]))

    return RigMetrics(
        source=str(src),
        model_name=model_name,
        head_top_y=round(head_top_y, 3),
        eye_y=round(eye_y, 3),
        neck_y=round(neck_y, 3),
        chest_y=round(chest_y, 3),
        hip_y=round(hip_y, 3),
        thigh_mid_y=round(thigh_mid_y, 3),
        knee_y=round(knee_y, 3),
        ankle_y=round(ankle_y, 3),
        shoulder_half_w=round(sh_w, 3),
        arm_upper_len=round(arm_u, 3),
        arm_lower_len=round(arm_l, 3),
    )
