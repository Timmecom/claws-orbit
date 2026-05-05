from __future__ import annotations

import json
from pathlib import Path

from .parser import parse_replay
from .schema import Replay


def load_replay_file(path: Path | str) -> Replay:
    p = Path(path)
    with p.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return parse_replay(payload, p)


def load_path(path: Path | str) -> list[Replay]:
    p = Path(path)
    if p.is_file():
        return [load_replay_file(p)]
    if not p.exists():
        raise FileNotFoundError(p)
    files = sorted(p.rglob("episode-*.json"))
    if not files:
        files = sorted(p.rglob("*.json"))
    return [load_replay_file(f) for f in files]

