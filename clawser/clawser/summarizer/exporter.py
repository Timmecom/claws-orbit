from __future__ import annotations

import json
import re
from pathlib import Path

from .builder import build_summary, build_summary_payload
from clawser.clawser.config import SUMMARY_EXPORT_ROOT, ensure_dirs


def export_summary(replay, sections: list[str] | None = None, fmt: str = "md", checkpoint: str | None = None, player: int = 0, step: int | None = None) -> Path:
    ensure_dirs()
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", replay.id).strip("-")
    if fmt == "json":
        payload = build_summary_payload(replay, sections, checkpoint, player, step)
        path = SUMMARY_EXPORT_ROOT / f"{safe}-summary.json"
        path.write_text(json.dumps(payload["json_sidecar"], default=str, indent=2), encoding="utf-8")
        return path
    text = build_summary(replay, sections, checkpoint, player, step)
    ext = "txt" if fmt == "txt" else "md"
    path = SUMMARY_EXPORT_ROOT / f"{safe}-summary.{ext}"
    path.write_text(text, encoding="utf-8")
    return path
