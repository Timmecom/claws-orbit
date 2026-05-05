from __future__ import annotations

import re
from pathlib import Path

from .builder import build_summary
from clawser.clawser.config import SUMMARY_EXPORT_ROOT, ensure_dirs


def export_summary(replay, sections: list[str] | None = None, fmt: str = "md", checkpoint: str | None = None, player: int = 0, step: int | None = None) -> Path:
    ensure_dirs()
    text = build_summary(replay, sections, checkpoint, player, step)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", replay.id).strip("-")
    ext = "txt" if fmt == "txt" else "md"
    path = SUMMARY_EXPORT_ROOT / f"{safe}-summary.{ext}"
    path.write_text(text, encoding="utf-8")
    return path

