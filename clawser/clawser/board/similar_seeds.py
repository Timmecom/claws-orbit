from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .fingerprint import cosine, fingerprint
from clawser.clawser.config import DATA_ROOT, DEFAULT_REPLAY_ROOTS, ensure_dirs
from clawser.clawser.replay.loader import load_path
from clawser.clawser.replay.schema import Replay

INDEX_PATH = DATA_ROOT / "board_index.sqlite"


def _connect(path: Path = INDEX_PATH) -> sqlite3.Connection:
    ensure_dirs()
    con = sqlite3.connect(path)
    con.execute(
        "create table if not exists boards (replay_id text primary key, episode_id text, seed integer, path text, vector text)"
    )
    return con


def index_replays(paths: list[Path] | None = None, db_path: Path = INDEX_PATH) -> int:
    roots = paths or [p for p in DEFAULT_REPLAY_ROOTS if p.exists()]
    con = _connect(db_path)
    count = 0
    for root in roots:
        for replay in load_path(root):
            vec = fingerprint(replay)
            con.execute(
                "insert or replace into boards values (?, ?, ?, ?, ?)",
                (replay.id, replay.episode_id, replay.seed, replay.source_path, json.dumps(vec)),
            )
            count += 1
    con.commit()
    con.close()
    return count


def search_similar(replay: Replay, top_k: int = 5, db_path: Path = INDEX_PATH) -> list[dict]:
    if not db_path.exists():
        return []
    query = fingerprint(replay)
    con = _connect(db_path)
    rows = con.execute("select replay_id, episode_id, seed, path, vector from boards").fetchall()
    con.close()
    scored = []
    for rid, episode_id, seed, path, vector_json in rows:
        if rid == replay.id:
            continue
        score = cosine(query, json.loads(vector_json))
        scored.append({"replay_id": rid, "episode_id": episode_id, "seed": seed, "path": path, "score": score})
    return sorted(scored, key=lambda item: item["score"], reverse=True)[:top_k]

