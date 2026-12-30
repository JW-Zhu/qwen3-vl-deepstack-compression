#!/usr/bin/env python3
"""Path configuration for the public research snapshot.

All paths can be overridden with environment variables.  The defaults assume
the layout documented in the repository README.
"""
from __future__ import annotations

import os
from pathlib import Path


ROOT = Path(os.environ.get("VLM_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve()
MODEL_DIR = Path(
    os.environ.get("VLM_MODEL_DIR", ROOT / "artifacts" / "Qwen3-VL-2B-Instruct")
).expanduser()
DATA_DIR = Path(
    os.environ.get("VLM_DATA_DIR", ROOT / "data" / "train_v3")
).expanduser()
EXTERNAL_TEST_DIR = Path(
    os.environ.get("VLM_EXTERNAL_TEST_DIR", ROOT / "data" / "external_test")
).expanduser()
LMMS_EVAL_ROOT = Path(
    os.environ.get("LMMS_EVAL_ROOT", ROOT / "vendor" / "lmms-eval-main")
).expanduser()
