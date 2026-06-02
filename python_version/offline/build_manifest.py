"""Stage 1: index a replay corpus into a flat manifest.

Walks a directory of Kaggle ``orbit_wars`` replay JSONs and emits one JSONL row
per (episode, seat) with the metadata needed to filter/sample/curate before
extraction. Cheap and streaming -- scales to a large corpus.

Usage
-----
    python -m offline.build_manifest \
        --replay-dir ../archive/isaiah_subset_10/replays \
        --out ../archive/offline/manifest.jsonl

A row::

    {"file": "...", "episode_id": 76944000, "num_agents": 2, "n_steps": 218,
     "seat": 1, "team": "Isaiah @ Tufa Labs", "reward": 1, "won": true}
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Iterator

from orbit_contract import infer_num_agents_from_initial_planets


def _iter_replay_files(replay_dir: str) -> Iterator[str]:
    for pat in ("*.json",):
        for path in sorted(glob.glob(os.path.join(replay_dir, pat))):
            yield path


def _episode_rows(path: str) -> list[dict]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"  [skip] {os.path.basename(path)}: {exc}")
        return []

    steps = d.get("steps")
    if not steps:
        return []

    info = d.get("info", {}) or {}
    episode_id = info.get("EpisodeId")
    team_names = info.get("TeamNames") or info.get("Agents") or []
    rewards = d.get("rewards") or []
    n_seats = len(steps[0]) if steps else 0

    # num_agents: the seat count is authoritative. At step 0 the home planets
    # are still neutral (owner -1), so owner-based inference can't tell 2p from
    # 4p; only fall back to it if the seat count is unexpected.
    if n_seats in (2, 4):
        num_agents = n_seats
    else:
        obs0 = steps[0][0].get("observation", {}) if steps else {}
        init_planets = obs0.get("initial_planets") or obs0.get("planets") or []
        try:
            num_agents = infer_num_agents_from_initial_planets(init_planets)
        except Exception:
            num_agents = n_seats

    rows = []
    for seat in range(n_seats):
        reward = rewards[seat] if seat < len(rewards) else None
        team = None
        if seat < len(team_names):
            tn = team_names[seat]
            team = tn.get("Name") if isinstance(tn, dict) else tn
        rows.append(
            {
                "file": os.path.abspath(path),
                "episode_id": episode_id,
                "num_agents": int(num_agents),
                "n_steps": len(steps),
                "n_seats": n_seats,
                "seat": seat,
                "team": team,
                "reward": reward,
                "won": (reward is not None and reward > 0),
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Index replays into a JSONL manifest.")
    ap.add_argument("--replay-dir", required=True, help="Directory of replay JSONs.")
    ap.add_argument("--out", required=True, help="Output manifest .jsonl path.")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    n_files = 0
    n_rows = 0
    counts = {2: 0, 4: 0}
    with open(args.out, "w", encoding="utf-8") as out:
        for path in _iter_replay_files(args.replay_dir):
            rows = _episode_rows(path)
            if rows:
                n_files += 1
                counts[rows[0]["num_agents"]] = counts.get(rows[0]["num_agents"], 0) + 1
            for row in rows:
                out.write(json.dumps(row) + "\n")
                n_rows += 1

    print(f"Indexed {n_files} episodes -> {n_rows} (episode,seat) rows")
    print(f"  episodes by num_agents: {counts}")
    print(f"  manifest: {args.out}")


if __name__ == "__main__":
    main()
