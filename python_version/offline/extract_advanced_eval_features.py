"""Extract advanced heuristic-eval feature shards from replay manifests.

This is the staging step for replay-calibrating ``src/eval.rs`` weights. It
loads each replay pre/post state through the existing replay decoder, calls the
optimized Rust ``debug_advanced_eval_all`` path once per sampled step, and
writes one row per kept seat.

No tuning happens here; the output is a fixed feature table:

    x              (N, T) float32  raw term values, not weighted contributions
    y              (N,)   float32  strict win target: 1 iff manifest ``won``
    raw_score      (N,)   float32  current untuned Rust score
    untuned_value  (N,)   float32  current untuned Rust value in [0, 1]
    confidence     (N,)   float32
    reward         (N,)   float32
    episode_id     (N,)   int64
    seat           (N,)   int16
    step           (N,)   int32
    term_names     (T,)   unicode

Typical setup for the fresh archive:

    python -m offline.extract_advanced_eval_features ^
        --manifest ../archive/bowwow_fresh/manifest.jsonl ^
        --out-dir ../archive/bowwow_fresh/advanced_eval_features ^
        --step-stride 2 --shard-size 200000
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import os
import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from offline.replay_codec import ReplayDecoder, decode_state_from_obs, _global_obs


@dataclass
class FeatureShardWriter:
    out_dir: str
    shard_size: int
    compress: bool = False
    prefix: str = "advanced_eval"
    names: Optional[list[str]] = None
    x: list[np.ndarray] = field(default_factory=list)
    y: list[float] = field(default_factory=list)
    raw_score: list[float] = field(default_factory=list)
    untuned_value: list[float] = field(default_factory=list)
    confidence: list[float] = field(default_factory=list)
    reward: list[float] = field(default_factory=list)
    episode_id: list[int] = field(default_factory=list)
    seat: list[int] = field(default_factory=list)
    step: list[int] = field(default_factory=list)
    shard_idx: int = 0
    total: int = 0

    def __post_init__(self) -> None:
        os.makedirs(self.out_dir, exist_ok=True)
        self.shard_size = int(self.shard_size)

    def add(
        self,
        *,
        terms: dict[str, float],
        y: float,
        raw_score: float,
        untuned_value: float,
        confidence: float,
        reward: float,
        episode_id: int,
        seat: int,
        step: int,
    ) -> None:
        if self.names is None:
            self.names = list(terms)
        extra = [n for n in terms if n not in self.names]
        if extra:
            self.names.extend(extra)
            if self.x:
                pad = np.zeros(len(extra), dtype=np.float32)
                self.x = [np.concatenate([row, pad]) for row in self.x]

        self.x.append(np.asarray([terms.get(n, 0.0) for n in self.names], dtype=np.float32))
        self.y.append(float(y))
        self.raw_score.append(float(raw_score))
        self.untuned_value.append(float(untuned_value))
        self.confidence.append(float(confidence))
        self.reward.append(float(reward))
        self.episode_id.append(int(episode_id))
        self.seat.append(int(seat))
        self.step.append(int(step))
        self.total += 1
        if len(self.x) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.x:
            return
        assert self.names is not None
        payload = dict(
            x=np.stack(self.x).astype(np.float32, copy=False),
            y=np.asarray(self.y, dtype=np.float32),
            raw_score=np.asarray(self.raw_score, dtype=np.float32),
            untuned_value=np.asarray(self.untuned_value, dtype=np.float32),
            confidence=np.asarray(self.confidence, dtype=np.float32),
            reward=np.asarray(self.reward, dtype=np.float32),
            episode_id=np.asarray(self.episode_id, dtype=np.int64),
            seat=np.asarray(self.seat, dtype=np.int16),
            step=np.asarray(self.step, dtype=np.int32),
            term_names=np.asarray(self.names, dtype=str),
        )
        path = os.path.join(self.out_dir, f"{self.prefix}_{self.shard_idx:05d}.npz")
        if self.compress:
            np.savez_compressed(path, **payload)
        else:
            np.savez(path, **payload)
        print(f"  wrote {path} ({len(self.x)} rows, {len(self.names)} terms)")
        self.shard_idx += 1
        self.x.clear()
        self.y.clear()
        self.raw_score.clear()
        self.untuned_value.clear()
        self.confidence.clear()
        self.reward.clear()
        self.episode_id.clear()
        self.seat.clear()
        self.step.clear()


def _load_manifest(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _cache_path(cache_dir: str, replay_path: str) -> str:
    import hashlib

    key = hashlib.sha1(os.path.abspath(replay_path).encode("utf-8")).hexdigest()
    return os.path.join(cache_dir, f"{key}.pkl")


def _load_replay(path: str, cache_dir: Optional[str] = None) -> dict:
    if not cache_dir:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    os.makedirs(cache_dir, exist_ok=True)
    stat = os.stat(path)
    cpath = _cache_path(cache_dir, path)
    try:
        with open(cpath, "rb") as fh:
            payload = pickle.load(fh)
        meta = payload.get("meta", {})
        if meta.get("mtime_ns") == stat.st_mtime_ns and meta.get("size") == stat.st_size:
            return payload["replay"]
    except (OSError, pickle.PickleError, EOFError, KeyError, TypeError):
        pass

    with open(path, "r", encoding="utf-8") as fh:
        replay = json.load(fh)
    tmp = cpath + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(
            {"meta": {"mtime_ns": stat.st_mtime_ns, "size": stat.st_size}, "replay": replay},
            fh,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    os.replace(tmp, cpath)
    return replay


def _term_values(row: dict[str, Any]) -> dict[str, float]:
    return {str(t["name"]): float(t["value"]) for t in row["terms"]}


def _discover_terms(by_file: dict[str, list[dict[str, Any]]], cache_dir: Optional[str]) -> list[str]:
    """Build one stable schema before workers start writing shards."""
    names: list[str] = []
    seen_agents: set[int] = set()
    for fpath, file_rows in by_file.items():
        num_agents = int(file_rows[0]["num_agents"])
        if num_agents in seen_agents:
            continue
        replay = _load_replay(fpath, cache_dir)
        steps = replay.get("steps") or []
        if not steps:
            continue
        obs = _global_obs(steps[0])
        if not obs or not obs.get("planets"):
            continue
        decoder = ReplayDecoder(num_agents)
        state = decode_state_from_obs(obs, prior_num_agents=num_agents)
        state.num_agents = num_agents
        decoder.load_state(state)
        for eval_row in decoder.env.debug_advanced_eval_all(0):
            for name in _term_values(eval_row):
                if name not in names:
                    names.append(name)
        seen_agents.add(num_agents)
        if len(seen_agents) >= 2:
            break
    if not names:
        raise RuntimeError("failed to discover advanced eval terms")
    return names


def _process_files(
    files: list[str],
    by_file: dict[str, list[dict[str, Any]]],
    args_dict: dict[str, Any],
    name_prefix: str,
    term_names: list[str],
) -> dict[str, Any]:
    decoders: dict[int, ReplayDecoder] = {}
    writer = FeatureShardWriter(
        args_dict["out_dir"],
        int(args_dict["shard_size"]),
        compress=bool(args_dict["compress"]),
        prefix=name_prefix,
        names=list(term_names),
    )
    n_files = 0
    n_states = 0
    skipped = 0
    stride = max(1, int(args_dict["step_stride"]))

    for fpath in files:
        if args_dict["max_episodes"] and n_files >= int(args_dict["max_episodes"]):
            break
        file_rows = by_file[fpath]
        try:
            replay = _load_replay(fpath, args_dict["cache_dir"])
        except (json.JSONDecodeError, OSError) as exc:
            print(f"  [skip] {os.path.basename(fpath)}: {exc}")
            skipped += 1
            continue

        steps = replay.get("steps") or []
        if not steps:
            skipped += 1
            continue
        num_agents = int(file_rows[0]["num_agents"])
        decoder = decoders.get(num_agents)
        if decoder is None:
            decoder = ReplayDecoder(num_agents)
            decoders[num_agents] = decoder

        seat_rows = {int(r["seat"]): r for r in file_rows}
        sampled = 0
        for step_idx in range(0, len(steps), stride):
            if args_dict["max_steps_per_episode"] and sampled >= int(args_dict["max_steps_per_episode"]):
                break
            obs = _global_obs(steps[step_idx])
            if not obs or not obs.get("planets"):
                continue
            state = decode_state_from_obs(obs, prior_num_agents=num_agents)
            state.num_agents = num_agents
            try:
                decoder.load_state(state)
                eval_rows = decoder.env.debug_advanced_eval_all(0)
            except Exception as exc:
                print(f"  [warn] eval failed ep={file_rows[0].get('episode_id')} step={step_idx}: {exc}")
                skipped += 1
                continue

            for eval_row in eval_rows:
                seat = int(eval_row["player"])
                mrow = seat_rows.get(seat)
                if mrow is None:
                    continue
                writer.add(
                    terms=_term_values(eval_row),
                    y=1.0 if bool(mrow.get("won")) else 0.0,
                    raw_score=float(eval_row["raw_score"]),
                    untuned_value=float(eval_row["value_01"]),
                    confidence=float(eval_row.get("confidence", 0.0)),
                    reward=float(mrow.get("reward") if mrow.get("reward") is not None else 0.0),
                    episode_id=int(mrow.get("episode_id") if mrow.get("episode_id") is not None else -1),
                    seat=seat,
                    step=step_idx,
                )
            sampled += 1
            n_states += 1
        n_files += 1
        if n_files % 25 == 0:
            print(f"{name_prefix}: processed {n_files} files, {n_states} sampled states, {writer.total} rows")

    writer.flush()
    return {
        "files": n_files,
        "sampled_states": n_states,
        "rows": writer.total,
        "skipped": skipped,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract advanced eval feature shards from replay JSON.")
    ap.add_argument("--manifest", default="../archive/bowwow_fresh/manifest.jsonl")
    ap.add_argument("--out-dir", default="../archive/bowwow_fresh/advanced_eval_features")
    ap.add_argument("--cache-dir", default="../archive/bowwow_fresh/replay_cache")
    ap.add_argument("--shard-size", type=int, default=200_000)
    ap.add_argument("--step-stride", type=int, default=2,
                    help="Sample every N replay states. Use 1 for full-density extraction.")
    ap.add_argument("--max-episodes", type=int, default=0,
                    help="Stop after this many replay files; 0 means all.")
    ap.add_argument("--max-steps-per-episode", type=int, default=0,
                    help="Cap sampled states per replay for smoke runs; 0 means all.")
    ap.add_argument("--workers", type=int, default=1,
                    help="Number of replay workers. Each worker writes its own shard prefix.")
    ap.add_argument("--teams", default="",
                    help="Optional comma-separated substring filter over manifest team names.")
    ap.add_argument("--winners-only", action="store_true",
                    help="Keep only winning seats. Usually leave off for value tuning.")
    ap.add_argument("--compress", action="store_true")
    args = ap.parse_args()

    rows = _load_manifest(args.manifest)
    if not rows:
        raise SystemExit(f"No manifest rows found: {args.manifest}")

    team_filter = [t.strip().lower() for t in args.teams.split(",") if t.strip()]
    by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if args.winners_only and not row.get("won"):
            continue
        if team_filter:
            team = (row.get("team") or "").lower()
            if not any(t in team for t in team_filter):
                continue
        by_file[str(row["file"])].append(row)

    if not by_file:
        raise SystemExit("No manifest rows survived filtering.")

    term_names = _discover_terms(by_file, args.cache_dir)
    files = list(by_file)
    if args.max_episodes:
        files = files[: int(args.max_episodes)]
    workers = max(1, int(args.workers))
    args_dict = vars(args).copy()
    if workers <= 1 or len(files) <= 1:
        results = [_process_files(files, by_file, args_dict, "advanced_eval", term_names)]
    else:
        chunks = [files[i::workers] for i in range(workers)]
        chunks = [c for c in chunks if c]
        results = []
        with futures.ProcessPoolExecutor(max_workers=len(chunks)) as pool:
            futs = [
                pool.submit(_process_files, chunk, by_file, args_dict, f"advanced_eval_w{i}", term_names)
                for i, chunk in enumerate(chunks)
            ]
            for fut in futures.as_completed(futs):
                results.append(fut.result())

    n_files = sum(int(r["files"]) for r in results)
    n_states = sum(int(r["sampled_states"]) for r in results)
    skipped = sum(int(r["skipped"]) for r in results)
    rows_total = sum(int(r["rows"]) for r in results)
    stats = {
        "manifest": os.path.abspath(args.manifest),
        "out_dir": os.path.abspath(args.out_dir),
        "files": n_files,
        "sampled_states": n_states,
        "rows": rows_total,
        "terms": term_names,
        "step_stride": int(args.step_stride),
        "effective_step_stride": max(1, int(args.step_stride)),
        "workers": workers,
        "skipped": skipped,
    }
    with open(os.path.join(args.out_dir, "advanced_eval_feature_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
