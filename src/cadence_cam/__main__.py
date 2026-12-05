"""`python -m cadence_cam` 跨平台模块入口。"""
from __future__ import annotations

import sys

from cadence_cam.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
