"""纯 Python 强类型 VMD 0002 骨骼与相机二进制读写器（跨平台零外部依赖）。

核心契约：
  1. 相机关键帧严格按帧号升序去重（同帧后者覆盖前者），修复 2010s MMD 乱序保存问题；
  2. 写出标准 6 段式 VMD 0002（默认 Shift-JIS `カメラ・照明`，`rig_baked=True` 时写 `カメラ・照明@PMX`），写出后强校验 EOF 字节守恒；
  3. 24 字节相机 Bezier 曲线 `[x1, x2, y1, y2]` 精确求值，且 Δf <= 1 硬切严格保留不插值。
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

VMD_HEADER_0002 = b"Vocaloid Motion Data 0002\x00".ljust(30, b"\x00")
VMD_CAM_MODEL_NAME = "カメラ・照明".encode("shift_jis").ljust(20, b"\x00")
VMD_CAM_MODEL_NAME_PMX_BAKED = "カメラ・照明@PMX".encode("shift_jis").ljust(20, b"\x00")

CAM_INTERP_LINEAR = bytes([20, 107, 20, 107] * 6)
CAM_INTERP_EASE = bytes([45, 82, 20, 107] * 6)
CAM_INTERP_SNAP_IN = bytes([12, 118, 86, 127] * 6)
CAM_INTERP_SOFT_OUT = bytes([38, 122, 6, 120] * 6)


@dataclass(frozen=True)
class VmdBoneFrame:
    frame: int
    pos: tuple[float, float, float]
    rot: tuple[float, float, float, float]  # (qx, qy, qz, qw)


@dataclass(frozen=True)
class VmdCameraFrame:
    frame: int
    dist: float
    pos: tuple[float, float, float]
    rot: tuple[float, float, float]  # (rx, ry, rz) rad
    fov: int = 32
    perspective: int = 0
    interp24: bytes = CAM_INTERP_LINEAR


def _decode_sjis(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("shift_jis", errors="replace").rstrip("\ufffd")


def _scan_vmd_sections(data: bytes) -> dict[str, int]:
    """定位 VMD 6 段偏移量（骨骼、表情、相机、照明、自影、显示IK）。"""
    n = len(data)
    if n < 54 or not data[:30].startswith(b"Vocaloid Motion Data"):
        raise ValueError("非法 VMD 文件头（缺少 Vocaloid Motion Data 魔数）")
    off = 50
    bone_count = struct.unpack_from("<I", data, off)[0]
    off += 4
    bone_off = off
    off += bone_count * 111
    if off + 4 > n:
        return {"bone_count": bone_count, "bone_off": bone_off, "morph_count": 0, "camera_count": 0, "camera_off": n}

    morph_count = struct.unpack_from("<I", data, off)[0]
    off += 4
    off += morph_count * 23
    if off + 4 > n:
        return {"bone_count": bone_count, "bone_off": bone_off, "morph_count": morph_count, "camera_count": 0, "camera_off": n}

    cam_count = struct.unpack_from("<I", data, off)[0]
    off += 4
    cam_off = off
    return {
        "bone_count": bone_count,
        "bone_off": bone_off,
        "morph_count": morph_count,
        "camera_count": cam_count,
        "camera_off": cam_off,
    }


def read_vmd_bones(path: Path | str, *, bone_filter: set[str] | None = None) -> dict[str, list[VmdBoneFrame]]:
    """读取 VMD 骨骼关键帧，按骨骼名分组并按帧号升序去重。"""
    data = Path(path).read_bytes()
    info = _scan_vmd_sections(data)
    count = info["bone_count"]
    off = info["bone_off"]
    grouped: dict[str, dict[int, VmdBoneFrame]] = {}
    end_limit = len(data)
    for _ in range(count):
        if off + 111 > end_limit:
            break
        name = _decode_sjis(data[off : off + 15])
        if bone_filter is None or name in bone_filter:
            f_idx, px, py, pz, qx, qy, qz, qw = struct.unpack_from("<I7f", data, off + 15)
            bucket = grouped.setdefault(name, {})
            bucket[int(f_idx)] = VmdBoneFrame(
                frame=int(f_idx),
                pos=(float(px), float(py), float(pz)),
                rot=(float(qx), float(qy), float(qz), float(qw)),
            )
        off += 111
    return {name: [bucket[k] for k in sorted(bucket.keys())] for name, bucket in grouped.items()}


def read_vmd_cameras(path: Path | str) -> list[VmdCameraFrame]:
    """读取 VMD 相机关键帧（61B/帧），强制按帧号升序去重（后者覆盖前者）。"""
    data = Path(path).read_bytes()
    info = _scan_vmd_sections(data)
    count = info["camera_count"]
    off = info["camera_off"]
    end_limit = len(data)
    by_frame: dict[int, VmdCameraFrame] = {}
    for _ in range(count):
        if off + 61 > end_limit:
            break
        f_idx, dist, px, py, pz, rx, ry, rz = struct.unpack_from("<I7f", data, off)
        interp24 = data[off + 32 : off + 56]
        fov, persp = struct.unpack_from("<IB", data, off + 56)
        fov_i = int(fov) if (1 <= int(fov) <= 150) else 32
        by_frame[int(f_idx)] = VmdCameraFrame(
            frame=int(f_idx),
            dist=float(dist),
            pos=(float(px), float(py), float(pz)),
            rot=(float(rx), float(ry), float(rz)),
            fov=fov_i,
            perspective=int(persp) & 0xFF,
            interp24=interp24 if len(interp24) == 24 else CAM_INTERP_LINEAR,
        )
        off += 61
    return [by_frame[k] for k in sorted(by_frame.keys())]


def verify_vmd_6section_eof_bytes(payload: bytes) -> tuple[bool, dict[str, int]]:
    """校验 VMD 字节流严格符合 6 段结构且尾部 0 字节残留。"""
    n = len(payload)
    if n < 54 or not payload[:30].startswith(b"Vocaloid Motion Data"):
        return False, {"bytes": n}
    off = 50
    try:
        b_cnt = struct.unpack_from("<I", payload, off)[0]
        off += 4 + b_cnt * 111
        m_cnt = struct.unpack_from("<I", payload, off)[0]
        off += 4 + m_cnt * 23
        c_cnt = struct.unpack_from("<I", payload, off)[0]
        off += 4 + c_cnt * 61
        l_cnt = struct.unpack_from("<I", payload, off)[0]
        off += 4 + l_cnt * 28
        s_cnt = struct.unpack_from("<I", payload, off)[0]
        off += 4 + s_cnt * 9
        ik_cnt = struct.unpack_from("<I", payload, off)[0]
        off += 4
        for _ in range(ik_cnt):
            off += 5
            k_n = struct.unpack_from("<I", payload, off)[0]
            off += 4 + k_n * 21
    except struct.error:
        return False, {"bytes": n, "parsed_off": off}
    return off == n, {
        "bones": int(b_cnt),
        "morphs": int(m_cnt),
        "cameras": int(c_cnt),
        "lights": int(l_cnt),
        "shadows": int(s_cnt),
        "show_ik": int(ik_cnt),
        "bytes": n,
    }


def is_camera_vmd_rig_baked(source: Path | str | bytes) -> bool:
    """判定相机 VMD 20B model_name Header 是否携带 `@PMX` 自描述身高烘焙签名。"""
    if isinstance(source, (bytes, bytearray, memoryview)):
        head = bytes(source[:50])
    else:
        with Path(source).open("rb") as fh:
            head = fh.read(50)
    if len(head) < 50 or not head[:30].startswith(b"Vocaloid Motion Data"):
        return False
    return "@PMX" in _decode_sjis(head[30:50])


def write_camera_vmd(
    cameras: Sequence[VmdCameraFrame],
    out_path: Path | str,
    *,
    rig_baked: bool = False,
) -> dict[str, Any]:
    """按帧号升序写出标准 6 段 VMD 0002 相机文件并强制执行 EOF 守恒核验。"""
    by_frame: dict[int, VmdCameraFrame] = {}
    for kf in cameras:
        by_frame[max(0, int(kf.frame))] = kf
    ordered = [by_frame[k] for k in sorted(by_frame.keys())]

    model_name = VMD_CAM_MODEL_NAME_PMX_BAKED if rig_baked else VMD_CAM_MODEL_NAME
    chunks = [VMD_HEADER_0002, model_name, struct.pack("<III", 0, 0, len(ordered))]
    for kf in ordered:
        interp = kf.interp24 if len(kf.interp24) == 24 else CAM_INTERP_LINEAR
        fov_i = max(8, min(120, int(round(kf.fov))))
        chunks.append(
            struct.pack(
                "<I7f",
                max(0, int(kf.frame)),
                float(kf.dist),
                float(kf.pos[0]),
                float(kf.pos[1]),
                float(kf.pos[2]),
                float(kf.rot[0]),
                float(kf.rot[1]),
                float(kf.rot[2]),
            )
            + interp
            + struct.pack("<IB", fov_i, int(kf.perspective) & 0xFF)
        )
    chunks.append(struct.pack("<III", 0, 0, 0))
    payload = b"".join(chunks)

    eof_ok, stats = verify_vmd_6section_eof_bytes(payload)
    if not eof_ok:
        raise ValueError(f"相机 VMD 6 段 EOF 守恒校验失败: {stats}")

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(payload)
    return {"path": str(dst.resolve()), "eof_ok": True, "rig_baked": bool(rig_baked), **stats}


def evaluate_vmd_bezier(x1_b: int, x2_b: int, y1_b: int, y2_b: int, t: float) -> float:
    """精确求值 MMD 相机三次 Bezier 插值曲线（P0=(0,0), P1=(x1,y1), P2=(x2,y2), P3=(1,1)）。"""
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    if x1_b == y1_b and x2_b == y2_b:
        return t
    x1, x2 = x1_b / 127.0, x2_b / 127.0
    y1, y2 = y1_b / 127.0, y2_b / 127.0

    # 二分 + 牛顿迭代求解 B_x(u) = t
    lo, hi = 0.0, 1.0
    u = t
    for _ in range(12):
        inv = 1.0 - u
        bx = 3.0 * inv * inv * u * x1 + 3.0 * inv * u * u * x2 + u * u * u
        err = bx - t
        if abs(err) < 1e-6:
            break
        if err < 0.0:
            lo = u
        else:
            hi = u
        dbx = 3.0 * inv * inv * x1 + 6.0 * inv * u * (x2 - x1) + 3.0 * u * u * (1.0 - x2)
        if dbx > 1e-5:
            cand = u - err / dbx
            u = cand if (lo < cand < hi) else 0.5 * (lo + hi)
        else:
            u = 0.5 * (lo + hi)
    inv = 1.0 - u
    return float(3.0 * inv * inv * u * y1 + 3.0 * inv * u * u * y2 + u * u * u)


def sample_camera_30fps(
    cameras: Sequence[VmdCameraFrame],
    start_frame: int,
    end_frame: int,
) -> tuple[np.ndarray, list[int]]:
    """将 VMD 相机关键帧精确采样至闭区间 [start_frame, end_frame]（返回 Nx8 与硬切相对索引）。

    列顺序：[dist, px, py, pz, rx, ry, rz, fov]
    严格保留 Δf <= 1 的硬切边界（不插值过渡）。
    """
    n = max(1, int(end_frame) - int(start_frame) + 1)
    out = np.zeros((n, 8), dtype=np.float64)
    out[:, 0] = -45.0
    out[:, 2] = 11.0
    out[:, 7] = 32.0
    if not cameras:
        return out, []

    kfs = sorted(cameras, key=lambda c: c.frame)
    kf_frames = np.array([c.frame for c in kfs], dtype=np.int64)
    hard_cut_indices: list[int] = []

    for i in range(1, len(kfs)):
        if kfs[i].frame - kfs[i - 1].frame <= 1:
            rel = int(kfs[i].frame) - int(start_frame)
            if 0 < rel < n:
                hard_cut_indices.append(rel)

    for idx in range(n):
        f = int(start_frame) + idx
        pos_i = int(np.searchsorted(kf_frames, f, side="right")) - 1
        if pos_i < 0:
            c0 = kfs[0]
            out[idx] = [c0.dist, *c0.pos, *c0.rot, float(c0.fov)]
            continue
        if pos_i >= len(kfs) - 1:
            c1 = kfs[-1]
            out[idx] = [c1.dist, *c1.pos, *c1.rot, float(c1.fov)]
            continue

        ca, cb = kfs[pos_i], kfs[pos_i + 1]
        span = cb.frame - ca.frame
        if span <= 1 or f <= ca.frame:
            out[idx] = [ca.dist, *ca.pos, *ca.rot, float(ca.fov)]
            continue

        t = (f - ca.frame) / float(span)
        ip = cb.interp24
        # 相机 24 字节插值顺序：6 组 (X, Y, Z, Rot, Dist, FOV)，每组 [x1, x2, y1, y2]
        wx = evaluate_vmd_bezier(ip[0], ip[1], ip[2], ip[3], t)
        wy = evaluate_vmd_bezier(ip[4], ip[5], ip[6], ip[7], t)
        wz = evaluate_vmd_bezier(ip[8], ip[9], ip[10], ip[11], t)
        wr = evaluate_vmd_bezier(ip[12], ip[13], ip[14], ip[15], t)
        wd = evaluate_vmd_bezier(ip[16], ip[17], ip[18], ip[19], t)
        wf = evaluate_vmd_bezier(ip[20], ip[21], ip[22], ip[23], t)

        out[idx, 0] = ca.dist + (cb.dist - ca.dist) * wd
        out[idx, 1] = ca.pos[0] + (cb.pos[0] - ca.pos[0]) * wx
        out[idx, 2] = ca.pos[1] + (cb.pos[1] - ca.pos[1]) * wy
        out[idx, 3] = ca.pos[2] + (cb.pos[2] - ca.pos[2]) * wz
        out[idx, 4] = ca.rot[0] + (cb.rot[0] - ca.rot[0]) * wr
        out[idx, 5] = ca.rot[1] + (cb.rot[1] - ca.rot[1]) * wr
        out[idx, 6] = ca.rot[2] + (cb.rot[2] - ca.rot[2]) * wr
        out[idx, 7] = float(ca.fov) + (float(cb.fov) - float(ca.fov)) * wf

    return out, sorted(set(hard_cut_indices))
