from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from .fingerprint import cosine, fingerprint
from clawser.clawser.config import DATA_ROOT, DEFAULT_REPLAY_ROOTS, ensure_dirs
from clawser.clawser.replay.loader import load_path
from clawser.clawser.replay.schema import Replay

INDEX_PATH = DATA_ROOT / "board_index.sqlite"
FINGERPRINT_LABELS = [
    "planet count",
    "rotating planets",
    "static planets",
    "total production",
    "rotating production share",
    "Q1 production share",
    "Q2 production share",
    "Q3 production share",
    "Q4 production share",
    "Q1 starting presence",
    "Q2 starting presence",
    "Q3 starting presence",
    "Q4 starting presence",
    "angular velocity",
    "comet count",
]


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


def index_status(db_path: Path = INDEX_PATH) -> dict:
    if not db_path.exists():
        return {"indexed": 0, "paths": [str(p) for p in DEFAULT_REPLAY_ROOTS]}
    con = _connect(db_path)
    rows = con.execute("select count(*), path from boards").fetchall()
    indexed = int(rows[0][0]) if rows else 0
    paths = [row[0] for row in con.execute("select distinct path from boards order by path limit 12").fetchall()]
    con.close()
    return {"indexed": indexed, "paths": paths}


def build_index_with_timing(paths: list[Path] | None = None, db_path: Path = INDEX_PATH) -> dict:
    started = time.perf_counter()
    indexed = index_replays(paths, db_path)
    return {"indexed": indexed, "took_ms": round((time.perf_counter() - started) * 1000, 1)}


def _reason_strings(query: list[float], candidate: list[float]) -> list[str]:
    deltas = [(idx, candidate[idx] - query[idx]) for idx in range(min(len(query), len(candidate)))]
    ranked = sorted(deltas, key=lambda item: abs(item[1]), reverse=True)[:3]
    reasons = []
    for idx, delta in ranked:
        if abs(delta) < 0.005:
            continue
        sign = "+" if delta >= 0 else ""
        reasons.append(f"{sign}{delta:.2f} {FINGERPRINT_LABELS[idx]}")
    return reasons or ["very close global fingerprint"]


def thumbnail_for(replay_path: str | Path) -> dict:
    try:
        replay = next(iter(load_path(Path(replay_path))))
        step0 = replay.step_at(0)
        planets = step0.initial_planets or step0.planets
        return {
            "planets": [
                {"x": p.x, "y": p.y, "r": p.radius, "owner": p.owner, "is_comet": p.is_comet}
                for p in planets
            ],
            "comets": step0.comet_planet_ids,
        }
    except Exception:
        return {"planets": [], "comets": []}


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
        vector = json.loads(vector_json)
        score = cosine(query, vector)
        scored.append({
            "replay_id": rid,
            "episode_id": episode_id,
            "seed": seed,
            "path": path,
            "score": score,
            "delta": [c - q for q, c in zip(query, vector)],
            "reasons": _reason_strings(query, vector),
            "thumbnail": thumbnail_for(path),
        })
    return sorted(scored, key=lambda item: item["score"], reverse=True)[:top_k]
