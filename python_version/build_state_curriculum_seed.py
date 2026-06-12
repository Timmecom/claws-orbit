from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) in sys.path:
    sys.path.remove(str(THIS_DIR))
sys.path.insert(0, str(THIS_DIR))

import orbit_wars_rs
from offline.replay_codec import ReplayDecoder, decode_state_from_obs
from state_set_curriculum import StateSetBuffer, StateStartRecord


def _global_obs(step_cells: list[dict[str, Any]]) -> dict[str, Any]:
    for cell in step_cells:
        obs = cell.get("observation")
        if obs and obs.get("planets"):
            return obs
    return {}


def _episode_files(patterns: list[str]) -> list[Path]:
    out: list[Path] = []
    for pattern in patterns:
        out.extend(Path().glob(pattern))
    return sorted({p.resolve() for p in out if p.is_file()})


def _tags_for_step(step_idx: int, n_steps: int, seat_reward: float, obs: dict[str, Any]) -> tuple[str, ...]:
    tags = ["offline"]
    if step_idx < 150:
        tags.append("frontier")
    elif step_idx < 350:
        tags.append("midgame")
    else:
        tags.append("endgame")
    if n_steps - step_idx <= 80:
        tags.append("terminal_near")
    if seat_reward < 0:
        tags.extend(("failure_state", "loss"))
    elif seat_reward > 0:
        tags.append("win")
    if obs.get("comet_planet_ids"):
        tags.append("comet")
    if obs.get("fleets"):
        tags.append("fleet_pressure")
    return tuple(dict.fromkeys(tags))


def build_buffer(args: argparse.Namespace) -> tuple[StateSetBuffer, dict[str, Any]]:
    buffer = StateSetBuffer(
        args.capacity,
        alpha=args.priority_alpha,
        min_step=args.min_step,
        max_step=args.max_step,
        seed=args.seed,
    )
    rng = np.random.default_rng(args.seed)
    files = _episode_files(args.replay_glob)
    records: list[StateStartRecord] = []
    stats: dict[str, Any] = {
        "files": [str(p) for p in files],
        "episodes": 0,
        "candidate_records": 0,
        "validated_records": 0,
        "skipped": {},
    }
    decoders: dict[int, ReplayDecoder] = {}

    for path in files:
        try:
            replay = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            stats["skipped"][str(path)] = f"json:{exc}"
            continue
        if not isinstance(replay, dict):
            stats["skipped"][str(path)] = "not_replay_object"
            continue
        steps = replay.get("steps") or []
        if len(steps) < 3:
            stats["skipped"][str(path)] = "too_short"
            continue
        num_agents = len(steps[0])
        if num_agents not in (2, 4):
            stats["skipped"][str(path)] = f"num_agents:{num_agents}"
            continue
        rewards = replay.get("rewards") or [0.0] * num_agents
        decoder = decoders.setdefault(num_agents, ReplayDecoder(num_agents, seed=args.seed + num_agents))
        stats["episodes"] += 1

        n_steps = len(steps)
        picked = {
            max(1, min(n_steps - 2, int(n_steps * 0.20))),
            max(1, min(n_steps - 2, int(n_steps * 0.50))),
            max(1, min(n_steps - 2, int(n_steps * 0.80))),
            max(1, n_steps - 80),
        }
        if args.extra_random_steps > 0:
            candidates = np.arange(1, max(2, n_steps - 1))
            if candidates.size:
                extra = rng.choice(candidates, size=min(args.extra_random_steps, candidates.size), replace=False)
                picked.update(int(x) for x in np.atleast_1d(extra))

        for step_idx in sorted(picked):
            obs = _global_obs(steps[step_idx])
            if not obs or not obs.get("planets"):
                continue
            try:
                state = decode_state_from_obs(obs, prior_num_agents=num_agents)
                state.num_agents = num_agents
                decoder.load_state(state)
                snapshot = decoder.env.snapshot_states([0])[0]
            except Exception as exc:
                stats["skipped"][f"{path}:{step_idx}"] = f"snapshot:{exc}"
                continue
            for seat in range(num_agents):
                seat_reward = float(rewards[seat]) if seat < len(rewards) else 0.0
                snap = dict(snapshot)
                snap["learner_seat"] = seat
                tags = _tags_for_step(step_idx, n_steps, seat_reward, obs)
                priority = 2.0 if "failure_state" in tags or "endgame" in tags else 1.0
                records.append(
                    StateStartRecord(
                        snapshot=snap,
                        priority=priority,
                        source_step=step_idx,
                        source_generation=0,
                        num_players=num_agents,
                        learner_seat=seat,
                        step_count=int(snap.get("step_count", step_idx)),
                        tags=tags,
                        stats={"episode_reward": seat_reward},
                    )
                )
    stats["candidate_records"] = len(records)
    inserted = buffer.insert(records)
    stats["inserted_records"] = inserted

    for players in (2, 4):
        env = orbit_wars_rs.VectorizedOrbitWarsV3(1, players, args.seed + 10 + players, False)
        matching = [record for record in buffer.records if record.num_players == players]
        validated = 0
        for record in matching:
            result = env.load_states([0], [record.snapshot], np.asarray([record.learner_seat], dtype=np.int64), False, True)
            if len(result["loaded_indices"]) == 1:
                validated += 1
        stats[f"validated_{players}p"] = validated
        stats["validated_records"] += validated
    return buffer, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a replay-derived state-set curriculum seed buffer.")
    parser.add_argument("--replay-glob", action="append", default=["archive/*.json"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--capacity", type=int, default=50_000)
    parser.add_argument("--priority-alpha", type=float, default=0.60)
    parser.add_argument("--min-step", type=int, default=1)
    parser.add_argument("--max-step", type=int, default=None)
    parser.add_argument("--extra-random-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260605)
    args = parser.parse_args()

    os.chdir(Path(__file__).resolve().parents[1])
    buffer, stats = build_buffer(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    buffer.save(args.out)
    stats["buffer_diagnostics"] = buffer.diagnostics()
    report_path = args.report or args.out.with_suffix(".report.json")
    report_path.write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    print(json.dumps({
        "out": str(args.out),
        "report": str(report_path),
        "inserted_records": stats["inserted_records"],
        "validated_records": stats["validated_records"],
        "diagnostics": buffer.diagnostics(),
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
