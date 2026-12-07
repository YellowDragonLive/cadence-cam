"""cadence-cam: 跨平台 Agent-Native 3D 舞蹈虚拟摄影指导引擎。"""
from __future__ import annotations

from cadence_cam.bricks import BRICK_CATALOG, resolve_brick_id
from cadence_cam.composer_and_argue import compose_camera, diagnose_camera, retarget_camera
from cadence_cam.motion_graph_bank import learn_human_camera_corpus
from cadence_cam.pmx_rig import RigMetrics, read_pmx_rig_metrics
from cadence_cam.retarget_and_diagnose import batch_retarget_corpus
from cadence_cam.strategies import (
    CAMERA_STRATEGY_PROFILES,
    compose_strategy_pack,
    recommend_strategy_for_genre,
    resolve_strategy_id,
)
from cadence_cam.viewfinder_sheet import render_viewfinder_sheet

__version__ = "0.3.0"
__all__ = [
    "BRICK_CATALOG",
    "CAMERA_STRATEGY_PROFILES",
    "RigMetrics",
    "__version__",
    "batch_retarget_corpus",
    "compose_camera",
    "compose_strategy_pack",
    "diagnose_camera",
    "learn_human_camera_corpus",
    "read_pmx_rig_metrics",
    "recommend_strategy_for_genre",
    "render_viewfinder_sheet",
    "retarget_camera",
    "resolve_brick_id",
    "resolve_strategy_id",
]
