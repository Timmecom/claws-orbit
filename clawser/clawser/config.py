from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
TOOL_ROOT = PACKAGE_ROOT.parent
REPO_ROOT = TOOL_ROOT.parent
WEB_ROOT = PACKAGE_ROOT / "web"
DATA_ROOT = TOOL_ROOT / "data"
DERIVED_CONFIG_PATH = TOOL_ROOT / "derived_config.json"
SUMMARY_EXPORT_ROOT = TOOL_ROOT / "exports"
DEFAULT_HOST = os.getenv("CLAWSER_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.getenv("CLAWSER_PORT", "8765"))
DEFAULT_REPLAY_ROOTS = [
    REPO_ROOT / "replay_tool_archive",
    REPO_ROOT / "replay_tool_archive" / "submission_data" / "replays",
]
CHECKPOINT_ROOTS = [
    REPO_ROOT / "rl" / "checkpoints",
    REPO_ROOT / "checkpoints_for_training",
]

def ensure_dirs() -> None:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    SUMMARY_EXPORT_ROOT.mkdir(parents=True, exist_ok=True)

