"""Stage 2: decode replays into sharded V3.1 BC transitions.

Reads a manifest (Stage 1), loads each replay once, sets the Rust engine to
every step's pre-action state, reads the seat observation, and inverts the
recorded move into V3.1 ``(launch, target_index)`` per-slot labels
(``offline.replay_codec``). The target is taken from ground-truth fleet
trajectory (the planet the launched fleet actually reaches), never from angle
matching -- firing angle is degenerate (collinear planets share a bearing) and
mislabels ~17% of targets even on exact matches.

Two masks:
    slot_mask   -- supervise the launch (fire/hold) decision
    target_mask -- supervise the target index (only where the fleet was traced)
A full-send launch whose fleet couldn't be traced (still in flight at episode
end) supervises the launch but not the target.

Run on the subset first and inspect ``stats.json`` BEFORE scaling::

    python -m offline.extract_transitions \
        --manifest ../archive/offline/manifest.jsonl \
        --out-dir  ../archive/offline/shards \
        --shard-size 50000 --round-trip-check

Each shard arrays (N = transitions in shard):
    obs          (N, OBS_DIM) float16
    launch_label (N, MAX_PLANETS) int8
    target_label (N, MAX_PLANETS) int16
    slot_mask    (N, MAX_PLANETS) int8   1 == supervise launch
    target_mask  (N, MAX_PLANETS) int8   1 == supervise target
    reward       (N,) float32     terminal seat outcome (+1/-1), the BC return
    done         (N,) bool
    episode_id   (N,) int64
    seat         (N,) int16
    step         (N,) int32
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from typing import Optional

import numpy as np

from offline.replay_codec import (
    MAX_PLANETS,
    OBS_DIM,
    FleetIndex,
    ReplayDecoder,
    decode_state_from_obs,
    obs_validity,
    RustFleetIndex,
    trace_launched_fleet,
)


class _ShardWriter:
    def __init__(self, out_dir: str, shard_size: int, name_prefix: str = "shard"):
        self.name_prefix = name_prefix
        self.out_dir = out_dir
        self.shard_size = int(shard_size)
        os.makedirs(out_dir, exist_ok=True)
        self._reset()
        self.shard_idx = 0
        self.total = 0

    def _reset(self) -> None:
        self.obs: list[np.ndarray] = []
        self.launch: list[np.ndarray] = []
        self.target: list[np.ndarray] = []
        self.mask: list[np.ndarray] = []
        self.tmask: list[np.ndarray] = []
        self.reward: list[float] = []
        self.done: list[bool] = []
        self.episode_id: list[int] = []
        self.seat: list[int] = []
        self.step: list[int] = []

    def add(self, obs, launch, target, mask, tmask, reward, done, episode_id, seat, step):
        self.obs.append(obs.astype(np.float16))
        self.launch.append(launch)
        self.target.append(target)
        self.mask.append(mask)
        self.tmask.append(tmask)
        self.reward.append(float(reward))
        self.done.append(bool(done))
        self.episode_id.append(int(episode_id) if episode_id is not None else -1)
        self.seat.append(int(seat))
        self.step.append(int(step))
        self.total += 1
        if len(self.obs) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.obs:
            return
        path = os.path.join(self.out_dir, f"{self.name_prefix}_{self.shard_idx:05d}.npz")
        np.savez_compressed(
            path,
            obs=np.stack(self.obs),
            launch_label=np.stack(self.launch),
            target_label=np.stack(self.target),
            slot_mask=np.stack(self.mask),
            target_mask=np.stack(self.tmask),
            reward=np.asarray(self.reward, dtype=np.float32),
            done=np.asarray(self.done, dtype=np.bool_),
            episode_id=np.asarray(self.episode_id, dtype=np.int64),
            seat=np.asarray(self.seat, dtype=np.int16),
            step=np.asarray(self.step, dtype=np.int32),
        )
        print(f"  wrote {path}  ({len(self.obs)} transitions)")
        self.shard_idx += 1
        self._reset()


def _load_manifest(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _process_files(files, by_file, args, name_prefix):
    """Worker: extract transitions for ``files`` into shards named with
    ``name_prefix``; return a plain dict of summed counters. Self-contained so
    it can run in a separate process (each builds its own Rust env decoders)."""
    team_filter = None
    if args.teams:
        team_filter = [t.strip().lower() for t in args.teams.split(",") if t.strip()]

    decoders: dict[int, ReplayDecoder] = {}

    def get_decoder(num_agents: int) -> ReplayDecoder:
        dec = decoders.get(num_agents)
        if dec is None:
            dec = ReplayDecoder(
                num_agents,
                angle_tol=args.angle_tol,
                ambiguity_margin=args.ambiguity_margin,
                ship_rel_tol=args.ship_rel_tol,
            )
            decoders[num_agents] = dec
        return dec

    writer = _ShardWriter(args.out_dir, args.shard_size, name_prefix=name_prefix)
    stats_int = defaultdict(int)
    rt_mismatch = 0
    rt_checked = 0
    n_episodes = 0

    for fpath in files:
        file_rows = by_file[fpath]
        # which seats to keep for this episode
        seat_keep: dict[int, dict] = {}
        for r in file_rows:
            if args.winners_only and not r.get("won"):
                continue
            if team_filter is not None:
                team = (r.get("team") or "").lower()
                if not any(t in team for t in team_filter):
                    continue
            seat_keep[int(r["seat"])] = r
        if not seat_keep:
            continue

        try:
            with open(fpath, "r", encoding="utf-8") as fh:
                replay = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"  [skip] {os.path.basename(fpath)}: {exc}")
            continue

        steps = replay.get("steps") or []
        if not steps:
            continue
        episode_num_agents = int(file_rows[0]["num_agents"])
        episode_id = file_rows[0].get("episode_id")
        n_steps = len(steps)
        decoder = get_decoder(episode_num_agents)
        n_episodes += 1
        # one forward pass -> O(1)-ish fleet trajectory lookups for the whole episode
        fidx = None
        if not args.no_trajectory:
            if args.trace == "rust":
                fidx_cls = RustFleetIndex or FleetIndex
                fidx = fidx_cls(steps)
            elif args.trace == "index":
                fidx = FleetIndex(steps)

        # IMPORTANT temporal alignment: in these replays the observation
        # stored at row i is the POST-action state (it already contains the
        # fleet launched by action[i] and the depleted source planet).
        # Verified empirically: at a launch step, the source planet's full
        # ship count lives in obs[i-1] and is gone in obs[i]. So the
        # pre-action state the agent actually decided on is row i-1, and the
        # correct training pair is (obs[i-1], action[i]).
        for i in range(1, n_steps):
            prev_cells = steps[i - 1]
            cur_cells = steps[i]
            global_pre = prev_cells[0].get("observation")
            if not global_pre or not global_pre.get("planets"):
                continue
            state = decode_state_from_obs(global_pre, prior_num_agents=episode_num_agents)
            state.num_agents = episode_num_agents  # episode-consistent ordering
            try:
                decoder.load_state(state)
            except Exception as exc:  # malformed step; skip but keep going
                print(f"  [warn] set_state failed ep={episode_id} step={i - 1}: {exc}")
                continue

            done = i == n_steps - 1
            # all seats' obs in ONE cache computation (vs one per seat)
            all_obs = decoder.observations_all() if args.batch_obs else None
            for seat, row in seat_keep.items():
                if seat >= len(cur_cells):
                    continue
                # status of the seat at the PRE-action row it decided on
                prev_cell = prev_cells[seat] if seat < len(prev_cells) else {}
                if prev_cell.get("status") not in (None, "ACTIVE", "DONE"):
                    continue
                # action taken in response to the pre-action observation
                moves = cur_cells[seat].get("action") or []
                # ground-truth target ids by tracing each launched fleet to the
                # planet it actually reaches (None -> angle-match fallback)
                target_overrides: dict[int, int] = {}
                if not args.no_trajectory:
                    trace_candidates = decoder.traceable_full_send_sources(state, seat, moves)
                    for mv in moves:
                        if not mv or len(mv) < 3:
                            continue
                        from_id = int(mv[0])
                        if from_id not in trace_candidates:
                            continue
                        if fidx is not None:
                            dest = fidx.dest(i, from_id, float(mv[1]), float(mv[2]))
                        else:
                            dest = trace_launched_fleet(
                                steps, i, from_id, float(mv[1]), float(mv[2])
                            )
                        if dest is not None:
                            target_overrides[from_id] = dest
                try:
                    obs = all_obs[seat] if all_obs is not None else decoder.observation(seat)
                    # validity straight from the obs (no engine compiles) unless
                    # explicitly using the slower compile path for verification
                    validity = obs_validity(obs) if args.validity == "obs" else None
                    labels = decoder.invert_seat_action(
                        state, seat, moves,
                        target_overrides=target_overrides, validity=validity,
                    )
                except Exception as exc:
                    print(f"  [warn] invert failed ep={episode_id} step={i - 1} seat={seat}: {exc}")
                    continue

                if int(labels.slot_mask.sum()) == 0:
                    # nothing supervisable here (e.g. no owned launchable planet)
                    stats_int["steps_no_active_slot"] += 1
                    continue

                if args.round_trip_check and labels.n_clean > 0:
                    rt_checked += 1
                    rt = decoder.round_trip_moves(seat, labels)
                    rec = {int(m[0]) for m in moves if m and len(m) >= 3}
                    # exclude comet-evacuation moves the engine auto-appends
                    # (4p games) -- they are not part of the cloned labels
                    got = {
                        int(m[0]) for m in rt
                        if int(m[0]) not in state.comet_ids
                    }
                    # every recompiled launch source must be one the demonstrator
                    # actually launched from (clean labels never invent moves)
                    if not got.issubset(rec):
                        rt_mismatch += 1

                writer.add(
                    obs,
                    labels.launch_label,
                    labels.target_label,
                    labels.slot_mask,
                    labels.target_mask,
                    row.get("reward") if row.get("reward") is not None else 0.0,
                    done,
                    episode_id,
                    seat,
                    i - 1,  # pre-action step index (state row)
                )
                stats_int["transitions"] += 1
                stats_int["recorded_moves"] += labels.n_recorded_moves
                stats_int["clean"] += labels.n_clean
                stats_int["launch_only"] += labels.n_launch_only
                stats_int["masked_partial"] += labels.n_masked_partial
                stats_int["masked_insufficient"] += labels.n_masked_insufficient
                stats_int["masked_unrepresentable"] += labels.n_masked_unrepresentable
                stats_int["masked_duplicate"] += labels.n_masked_duplicate
                stats_int["launch_supervised_slots"] += int(labels.slot_mask.sum())
                stats_int["target_supervised_slots"] += int(labels.target_mask.sum())
                stats_int["positive_launch_slots"] += int(
                    (labels.launch_label * labels.slot_mask).sum()
                )

    writer.flush()

    result = dict(stats_int)
    result["_n_episodes"] = n_episodes
    result["_rt_checked"] = rt_checked
    result["_rt_mismatch"] = rt_mismatch
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract V3.1 BC transitions from replays.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shard-size", type=int, default=50000)
    ap.add_argument("--winners-only", action="store_true",
                    help="Keep only seats that won (reward > 0).")
    ap.add_argument("--teams", default=None,
                    help="Comma-separated team allowlist (substring match).")
    ap.add_argument("--max-episodes", type=int, default=0,
                    help="Cap episodes processed (0 = all). Debug aid.")
    ap.add_argument("--angle-tol", type=float, default=0.20)
    ap.add_argument("--ambiguity-margin", type=float, default=0.08)
    ap.add_argument("--ship-rel-tol", type=float, default=0.10)
    ap.add_argument("--round-trip-check", action="store_true",
                    help="Recompile labels and assert they reproduce recorded moves.")
    ap.add_argument("--no-trajectory", action="store_true",
                    help="Disable ground-truth fleet-trajectory target id (angle-only).")
    ap.add_argument("--trace", choices=["rust", "index", "scan"], default="rust",
                    help="Fleet-trajectory method: 'rust' (compiled one-pass "
                         "index, default; falls back to Python index until the "
                         "extension is rebuilt), 'index' (Python one-pass index), "
                         "or 'scan' (legacy per-move re-scan; for verification).")
    ap.add_argument("--batch-obs", action=argparse.BooleanOptionalAction, default=True,
                    help="Compute all seats' obs in one cache pass per step "
                         "(default). --no-batch-obs uses per-seat calls (verify).")
    ap.add_argument("--validity", choices=["obs", "compile"], default="obs",
                    help="Source of (source,target) validity: 'obs' reads the "
                         "observation mask (fast, default); 'compile' uses 88 "
                         "engine compiles per step (slow, for verification).")
    ap.add_argument("--workers", type=int, default=1,
                    help="Parallel worker processes over episodes (each gets its "
                         "own Rust env). Shards are named shard_w<i>_*.npz.")
    args = ap.parse_args()

    rows = _load_manifest(args.manifest)
    by_file: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_file[r["file"]].append(r)

    files = sorted(by_file.keys())
    if args.max_episodes:
        files = files[: args.max_episodes]

    workers = max(1, int(args.workers))
    if workers == 1:
        results = [_process_files(files, dict(by_file), args, "shard")]
    else:
        # round-robin file assignment for load balance; each worker gets only
        # the manifest rows it needs.
        chunks = [files[w::workers] for w in range(workers)]
        tasks = [
            (chunk, {f: by_file[f] for f in chunk}, args, f"shard_w{w}")
            for w, chunk in enumerate(chunks) if chunk
        ]
        import multiprocessing as mp
        with mp.Pool(len(tasks)) as pool:
            results = pool.starmap(_process_files, tasks)

    # merge worker counters
    merged: dict[str, int] = defaultdict(int)
    for res in results:
        for k, v in res.items():
            merged[k] += v
    n_episodes = merged.pop("_n_episodes", 0)
    rt_checked = merged.pop("_rt_checked", 0)
    rt_mismatch = merged.pop("_rt_mismatch", 0)
    stats_int = merged

    moves = max(stats_int["recorded_moves"], 1)
    masked_total = (
        stats_int["masked_partial"]
        + stats_int["masked_insufficient"]
        + stats_int["masked_unrepresentable"]
        + stats_int["masked_duplicate"]
    )
    summary = {
        "episodes": n_episodes,
        "workers": workers,
        "validity_source": args.validity,
        "transitions": stats_int["transitions"],
        "recorded_moves": stats_int["recorded_moves"],
        # full-send launches with a ground-truth target (launch + target supervised)
        "clean_labels": stats_int["clean"],
        "clean_frac": stats_int["clean"] / moves,
        # full-send launches whose fleet we couldn't trace (launch supervised only)
        "launch_only": stats_int["launch_only"],
        "masked_total": masked_total,
        "masked_frac": masked_total / moves,
        "masked_breakdown": {
            "partial": stats_int["masked_partial"],
            "insufficient": stats_int["masked_insufficient"],
            "unrepresentable": stats_int["masked_unrepresentable"],
            "duplicate": stats_int["masked_duplicate"],
        },
        "launch_supervised_slots": stats_int["launch_supervised_slots"],
        "target_supervised_slots": stats_int["target_supervised_slots"],
        "positive_launch_slots": stats_int["positive_launch_slots"],
        "steps_no_active_slot": stats_int["steps_no_active_slot"],
        "round_trip_checked": rt_checked,
        "round_trip_mismatch": rt_mismatch,
    }

    stats_path = os.path.join(args.out_dir, "stats.json")
    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== extraction summary ===")
    print(json.dumps(summary, indent=2))
    print(f"\nshards + stats in {args.out_dir}")


if __name__ == "__main__":
    main()
