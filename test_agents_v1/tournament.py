"""
Round-robin tournament runner with pairwise matrix and Elo-style ratings.
"""
from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, time, timedelta
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
from typing import Any

try:
    from arena_core import (
        POLICY_MODE_CHOICES,
        fit_regularized_elo_ratings,
        label_for_spec,
        policy_mode_to_deterministic,
        resolve_fill,
        resolve_policy_mode,
        resolve_players,
        run_series,
        summarize_pairing_stats,
    )
except ModuleNotFoundError:
    from test_agents_v1.arena_core import (
        POLICY_MODE_CHOICES,
        fit_regularized_elo_ratings,
        label_for_spec,
        policy_mode_to_deterministic,
        resolve_fill,
        resolve_policy_mode,
        resolve_players,
        run_series,
        summarize_pairing_stats,
    )


_PLAYERS_CHOICES = ["auto", "2", "4"]
_FILL_CHOICES = ["random", "self"]
_CACHE_SCHEMA_VERSION = 2
_DEFAULT_CACHE_PATH = Path(__file__).resolve().parent / "tournament_cache.json"
_FINGERPRINT_SUFFIXES = {".zip", ".pt", ".onnx", ".py"}
_DEFAULTS = {
    "n": 10,
    "players": "auto",
    "fill": None,
    "seed": 0,
    "device": "cpu",
    "parallel_envs": 64,
    "policy_mode": None,
    "stale_time": None,
}
_CONFIG_KEYS = {"agents", *_DEFAULTS.keys()}
_STALE_TIME_RE = re.compile(r"^\s*(\d+)([smhd]?)\s*$", re.IGNORECASE)
_CLOCK_TIME_RE = re.compile(r"^\s*(\d{1,2})(?::(\d{2}))?\s*([ap]m)?\s*$", re.IGNORECASE)
_DATED_TIME_RE = re.compile(r"^\s*(\d{4}-\d{2}-\d{2})\s+(.+?)\s*$", re.IGNORECASE)
_DAY_PREFIX_RE = re.compile(r"^\s*(today|yesterday)\s+(.+?)\s*$", re.IGNORECASE)


def _resolve_config_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_file():
        return p
    sibling = Path(__file__).resolve().parent / raw
    if sibling.is_file():
        return sibling
    raise FileNotFoundError(f"Config file not found: {raw}")


def _load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} must be a JSON object.")
    unknown = set(data.keys()) - _CONFIG_KEYS
    if unknown:
        raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
    if "agents" in data and not (isinstance(data["agents"], list) and all(isinstance(a, str) for a in data["agents"])):
        raise ValueError(f"Config {path}: 'agents' must be a list of strings.")
    return data


def _stable_json_dumps(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def parse_stale_time(raw: str) -> timedelta:
    match = _STALE_TIME_RE.match(raw)
    if match is None:
        raise ValueError("stale time must be an integer with optional unit s, m, h, or d")
    amount = int(match.group(1))
    unit = match.group(2).lower() or "s"
    if unit == "s":
        return timedelta(seconds=amount)
    if unit == "m":
        return timedelta(minutes=amount)
    if unit == "h":
        return timedelta(hours=amount)
    if unit == "d":
        return timedelta(days=amount)
    raise ValueError("unsupported stale time unit")


def parse_wall_clock_time(raw: str) -> time:
    match = _CLOCK_TIME_RE.match(raw)
    if match is None:
        raise ValueError("wall-clock time must look like 7pm, 7:00pm, or 19:00")

    hour = int(match.group(1))
    minute = int(match.group(2) or "0")
    meridiem = (match.group(3) or "").lower()

    if minute < 0 or minute > 59:
        raise ValueError("minutes must be between 00 and 59")

    if meridiem:
        if hour < 1 or hour > 12:
            raise ValueError("12-hour clock hours must be between 1 and 12")
        if hour == 12:
            hour = 0
        if meridiem == "pm":
            hour += 12
    elif hour > 23:
        raise ValueError("24-hour clock hours must be between 0 and 23")

    return time(hour=hour, minute=minute)


def parse_calendar_date(raw: str) -> date:
    try:
        return date.fromisoformat(raw.strip())
    except ValueError as exc:
        raise ValueError("date must look like YYYY-MM-DD") from exc


def resolve_stale_cutoff(raw: str, *, now: datetime) -> tuple[datetime, str]:
    try:
        duration = parse_stale_time(raw)
    except ValueError:
        local_now = now.astimezone()
        dated_match = _DATED_TIME_RE.match(raw)
        if dated_match is not None:
            target_date = parse_calendar_date(dated_match.group(1))
            wall_clock = parse_wall_clock_time(dated_match.group(2))
            cutoff = datetime.combine(target_date, wall_clock, tzinfo=local_now.tzinfo)
            return cutoff.astimezone(UTC), f"{dated_match.group(1)} {dated_match.group(2)} ({local_now.tzname() or 'local'})"

        day_match = _DAY_PREFIX_RE.match(raw)
        if day_match is not None:
            prefix = day_match.group(1).lower()
            wall_clock = parse_wall_clock_time(day_match.group(2))
            target_date = local_now.date() if prefix == "today" else local_now.date() - timedelta(days=1)
            cutoff = datetime.combine(target_date, wall_clock, tzinfo=local_now.tzinfo)
            return cutoff.astimezone(UTC), f"{prefix} {day_match.group(2)} ({local_now.tzname() or 'local'})"

        wall_clock = parse_wall_clock_time(raw)
        cutoff = datetime.combine(local_now.date(), wall_clock, tzinfo=local_now.tzinfo)
        return cutoff.astimezone(UTC), f"today {raw} ({local_now.tzname() or 'local'})"
    return now - duration, raw


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_agent(spec: str) -> dict[str, str]:
    path = Path(spec)
    if path.suffix.lower() in _FINGERPRINT_SUFFIXES:
        resolved = path if path.is_file() else (Path.cwd() / path)
        resolved = resolved.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Agent file not found for tournament fingerprinting: {spec!r}")
        return {
            "kind": "file",
            "spec": spec,
            "path": str(resolved),
            "sha256": _file_sha256(resolved),
        }
    return {
        "kind": "builtin",
        "spec": spec,
    }


def _make_cache_key(
    left_fp: dict[str, str],
    right_fp: dict[str, str],
    *,
    n: int,
    players: int,
    fill: str | None,
    policy_mode: str,
    seed: int,
) -> str:
    left_blob = _stable_json_dumps(left_fp)
    right_blob = _stable_json_dumps(right_fp)
    ordered_left, ordered_right = (left_fp, right_fp) if left_blob <= right_blob else (right_fp, left_fp)
    return _stable_json_dumps(
        {
            "schema_version": _CACHE_SCHEMA_VERSION,
            "left": ordered_left,
            "right": ordered_right,
            "settings": {
                "n": int(n),
                "players": int(players),
                "fill": fill,
                "policy_mode": policy_mode,
                "seed": int(seed),
            },
        }
    )


def _normalize_entry_for_v2(entry: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(entry)
    settings = dict(normalized.get("settings", {}))
    settings.pop("device", None)
    normalized["settings"] = settings
    return normalized


def _migrate_cache_data(data: dict[str, Any]) -> dict[str, Any]:
    entries = data.get("entries", {})
    if not isinstance(entries, dict):
        raise ValueError("Invalid tournament cache entries during migration")

    migrated_entries: dict[str, Any] = {}
    for raw_entry in entries.values():
        if not isinstance(raw_entry, dict):
            continue
        entry = _normalize_entry_for_v2(raw_entry)
        left_fp = entry.get("left_fingerprint")
        right_fp = entry.get("right_fingerprint")
        settings = entry.get("settings", {})
        if not isinstance(left_fp, dict) or not isinstance(right_fp, dict) or not isinstance(settings, dict):
            continue

        try:
            cache_key = _make_cache_key(
                left_fp,
                right_fp,
                n=int(settings["n"]),
                players=int(settings["players"]),
                fill=settings.get("fill"),
                policy_mode=str(settings["policy_mode"]),
                seed=int(settings["seed"]),
            )
        except (KeyError, TypeError, ValueError):
            continue

        existing = migrated_entries.get(cache_key)
        if existing is None:
            migrated_entries[cache_key] = entry
            continue

        existing_updated = str(existing.get("updated_at", ""))
        current_updated = str(entry.get("updated_at", ""))
        if current_updated >= existing_updated:
            migrated_entries[cache_key] = entry

    return {"schema_version": _CACHE_SCHEMA_VERSION, "entries": migrated_entries}


def load_tournament_cache(cache_path: Path) -> dict[str, Any]:
    if not cache_path.exists():
        return {"schema_version": _CACHE_SCHEMA_VERSION, "entries": {}}
    with cache_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid tournament cache format in {cache_path}")
    if data.get("schema_version") != _CACHE_SCHEMA_VERSION:
        migrated = _migrate_cache_data(data)
        save_tournament_cache(cache_path, migrated)
        return migrated
    entries = data.get("entries", {})
    if not isinstance(entries, dict):
        raise ValueError(f"Invalid tournament cache entries in {cache_path}")
    return {"schema_version": _CACHE_SCHEMA_VERSION, "entries": entries}


def save_tournament_cache(cache_path: Path, cache_data: dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = cache_path.with_suffix(cache_path.suffix + f".{os.getpid()}.tmp")
    temp_path.write_text(json.dumps(cache_data, indent=2, sort_keys=True), encoding="utf-8")
    temp_path.replace(cache_path)


def compute_tournament_ratings(labels: list[str], pairings: list[dict[str, Any]]) -> dict[str, float]:
    return fit_regularized_elo_ratings(labels, pairings)


def _is_canonical_pair(left_fp: dict[str, str], right_fp: dict[str, str]) -> bool:
    return _stable_json_dumps(left_fp) <= _stable_json_dumps(right_fp)


def _swap_pairing_stats(stats: dict[str, Any]) -> dict[str, Any]:
    return {
        "games": stats["games"],
        "wins_a": stats["wins_b"],
        "wins_b": stats["wins_a"],
        "ties": stats["ties"],
        "avg_steps": stats["avg_steps"],
        "avg_ships_a": stats["avg_ships_b"],
        "avg_ships_b": stats["avg_ships_a"],
        "avg_planets_a": stats["avg_planets_b"],
        "avg_planets_b": stats["avg_planets_a"],
        "survival_a": stats["survival_b"],
        "survival_b": stats["survival_a"],
    }


def _entry_timestamp(entry: dict[str, Any]) -> datetime | None:
    raw = entry.get("updated_at") or entry.get("created_at")
    if not isinstance(raw, str) or not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed


def is_cache_entry_stale(entry: dict[str, Any], stale_after: timedelta | None, *, now: datetime) -> bool:
    if stale_after is None:
        return False
    timestamp = _entry_timestamp(entry)
    if timestamp is None:
        return True
    return now - timestamp > stale_after


def is_cache_entry_stale_before(entry: dict[str, Any], cutoff: datetime | None) -> bool:
    if cutoff is None:
        return False
    timestamp = _entry_timestamp(entry)
    if timestamp is None:
        return True
    return timestamp < cutoff


def _merge_pairing_stats(
    *,
    left_label: str,
    right_label: str,
    stats: dict[str, float],
    wins_total: dict[str, int],
    ties_total: dict[str, int],
    games_total: dict[str, int],
    steps_sum: dict[str, float],
    ships_sum: dict[str, float],
    planets_sum: dict[str, float],
    alive_sum: dict[str, float],
) -> None:
    wins_left = int(stats["wins_a"])
    wins_right = int(stats["wins_b"])
    ties = int(stats["ties"])
    counted = int(stats["games"])

    wins_total[left_label] += wins_left
    wins_total[right_label] += wins_right
    ties_total[left_label] += ties
    ties_total[right_label] += ties
    games_total[left_label] += counted
    games_total[right_label] += counted
    steps_sum[left_label] += float(stats["avg_steps"]) * counted
    steps_sum[right_label] += float(stats["avg_steps"]) * counted
    ships_sum[left_label] += float(stats["avg_ships_a"]) * counted
    ships_sum[right_label] += float(stats["avg_ships_b"]) * counted
    planets_sum[left_label] += float(stats["avg_planets_a"]) * counted
    planets_sum[right_label] += float(stats["avg_planets_b"]) * counted
    alive_sum[left_label] += float(stats["survival_a"]) * counted
    alive_sum[right_label] += float(stats["survival_b"]) * counted


def main() -> None:
    parser = argparse.ArgumentParser(description="Round-robin Orbit Wars tournament")
    parser.add_argument("agents", nargs="*", help="Competitor specs: rule-based key, .zip/.pt, or .onnx")
    parser.add_argument("--config", type=str, default=None, help="Path to a JSON config (resolved against cwd, then test_agents_v1/)")
    parser.add_argument("--n", type=int, default=None, help="Games per pairing")
    parser.add_argument("--players", default=None, choices=_PLAYERS_CHOICES)
    parser.add_argument("--fill", choices=_FILL_CHOICES, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--parallel-envs", type=int, default=None, help="Number of Rust envs to batch in parallel per pairing")
    parser.add_argument("--policy-mode", choices=POLICY_MODE_CHOICES, default=None)
    parser.add_argument("--refresh-all", action="store_true", help="Recompute every pairing for this run and overwrite saved results")
    parser.add_argument("--stale-time", type=str, default=None, help="Recompute a cached pairing when it is older than this duration or before a local wall-clock cutoff (for example 3600, 30m, 12h, 7d, 7:00pm, yesterday 7:00pm, 2026-04-29 19:00)")
    args = parser.parse_args()

    config: dict = {}
    if args.config is not None:
        config = _load_config(_resolve_config_path(args.config))

    agents: list[str] = list(args.agents) if args.agents else list(config.get("agents", []))
    if len(agents) < 2:
        parser.error("Need at least two competitors (provide on CLI or via --config).")

    def pick(name: str):
        cli_val = getattr(args, name)
        if cli_val is not None:
            return cli_val
        if name in config:
            return config[name]
        return _DEFAULTS[name]

    n = pick("n")
    players_arg = pick("players")
    if players_arg not in _PLAYERS_CHOICES:
        parser.error(f"Invalid players value: {players_arg!r} (choose from {_PLAYERS_CHOICES})")
    fill_arg = pick("fill")
    if fill_arg is not None and fill_arg not in _FILL_CHOICES:
        parser.error(f"Invalid fill value: {fill_arg!r} (choose from {_FILL_CHOICES})")
    seed = pick("seed")
    device = pick("device")
    parallel_envs = pick("parallel_envs")
    policy_mode = pick("policy_mode")
    stale_time = pick("stale_time")
    if policy_mode is not None and policy_mode not in POLICY_MODE_CHOICES:
        parser.error(f"Invalid policy_mode: {policy_mode!r} (choose from {list(POLICY_MODE_CHOICES)})")
    requested_players = players_arg if players_arg == "auto" else int(players_arg)
    players = resolve_players(agents, requested_players)
    fill = resolve_fill(players, fill_arg, agents, auto_from_players=players_arg == "auto")
    policy_mode = resolve_policy_mode(agents, policy_mode)
    deterministic = policy_mode_to_deterministic(policy_mode)

    if players == 4 and fill is None:
        parser.error("Tournament mode uses pairwise comparisons, so 4-player tournaments require --fill random or --fill self.")

    now_dt = datetime.now(UTC)
    try:
        stale_cutoff, stale_label = (None, "off") if stale_time is None else resolve_stale_cutoff(stale_time, now=now_dt)
    except ValueError as exc:
        parser.error(f"Invalid stale time {stale_time!r}: {exc}")
    print(
        f"Resolved evaluation config: players={players} fill={fill or 'none'} "
        f"policy_mode={policy_mode} device={device} parallel_envs={parallel_envs} "
        f"cache_scope=shared_across_devices stale_time={stale_label}"
    )

    cache_path = _DEFAULT_CACHE_PATH
    cache_data = load_tournament_cache(cache_path)
    cache_entries: dict[str, Any] = cache_data["entries"]
    now = now_dt.isoformat()

    labels = [label_for_spec(agent) for agent in agents]
    fingerprints = [fingerprint_agent(agent) for agent in agents]
    wins_total = {label: 0 for label in labels}
    ties_total = {label: 0 for label in labels}
    games_total = {label: 0 for label in labels}
    steps_sum = {label: 0.0 for label in labels}
    ships_sum = {label: 0.0 for label in labels}
    planets_sum = {label: 0.0 for label in labels}
    alive_sum = {label: 0.0 for label in labels}
    matrix: dict[tuple[int, int], tuple[int, int, int]] = {}
    rating_pairings: list[dict[str, Any]] = []

    for i, j in itertools.combinations(range(len(agents)), 2):
        is_canonical = _is_canonical_pair(fingerprints[i], fingerprints[j])
        cache_key = _make_cache_key(
            fingerprints[i],
            fingerprints[j],
            n=n,
            players=players,
            fill=fill,
            policy_mode=policy_mode,
            seed=seed,
        )
        entry = None if args.refresh_all else cache_entries.get(cache_key)
        stale = False if entry is None else is_cache_entry_stale_before(entry, stale_cutoff)
        if entry is None or stale:
            results = run_series(
                agent_specs=[agents[i], agents[j]],
                games=n,
                players=players,
                fill=fill,
                deterministic=deterministic,
                device=device,
                seed_base=seed,
                parallel_envs=parallel_envs,
            )
            current_stats = summarize_pairing_stats(results)
            stored_stats = current_stats if is_canonical else _swap_pairing_stats(current_stats)
            entry = {
                "left_label": labels[i] if is_canonical else labels[j],
                "right_label": labels[j] if is_canonical else labels[i],
                "left_spec": agents[i] if is_canonical else agents[j],
                "right_spec": agents[j] if is_canonical else agents[i],
                "left_fingerprint": fingerprints[i] if is_canonical else fingerprints[j],
                "right_fingerprint": fingerprints[j] if is_canonical else fingerprints[i],
                "settings": {
                    "n": n,
                    "players": players,
                    "fill": fill,
                    "policy_mode": policy_mode,
                    "seed": seed,
                },
                "stats": stored_stats,
                "created_at": cache_entries.get(cache_key, {}).get("created_at", now),
                "updated_at": now,
            }
            cache_entries[cache_key] = entry
            save_tournament_cache(cache_path, cache_data)
            source = "stale_refresh" if stale else "computed"
        else:
            stored_stats = entry["stats"]
            current_stats = stored_stats if is_canonical else _swap_pairing_stats(stored_stats)
            source = "cached"

        stats = current_stats

        wins_a = int(stats["wins_a"])
        wins_b = int(stats["wins_b"])
        ties = int(stats["ties"])
        counted = int(stats["games"])
        matrix[(i, j)] = (wins_a, wins_b, ties)
        matrix[(j, i)] = (wins_b, wins_a, ties)

        _merge_pairing_stats(
            left_label=labels[i],
            right_label=labels[j],
            stats=stats,
            wins_total=wins_total,
            ties_total=ties_total,
            games_total=games_total,
            steps_sum=steps_sum,
            ships_sum=ships_sum,
            planets_sum=planets_sum,
            alive_sum=alive_sum,
        )
        rating_pairings.append(
            {
                "left_label": labels[i],
                "right_label": labels[j],
                "wins_left": wins_a,
                "wins_right": wins_b,
                "ties": ties,
                "games": counted,
            }
        )

        print(
            f"{labels[i]:<14} vs {labels[j]:<14} "
            f"[{source}] "
            f"-> {wins_a}-{wins_b} (ties {ties})  "
            f"avg_steps={stats['avg_steps']:5.1f}  "
            f"ships {stats['avg_ships_a']:5.1f}/{stats['avg_ships_b']:5.1f}  "
            f"planets {stats['avg_planets_a']:4.1f}/{stats['avg_planets_b']:4.1f}  "
            f"surv {stats['survival_a']*100:4.0f}%/{stats['survival_b']*100:4.0f}%"
        )

    ratings = compute_tournament_ratings(labels, rating_pairings)

    print("\n" + "=" * 110)
    print("TOURNAMENT STANDINGS")
    print("=" * 110)
    print(
        f"{'#':>2}  {'agent':<20}  {'W-T-L':>9}  {'win%':>5}  {'elo':>7}  "
        f"{'avg_steps':>9}  {'avg_ships':>9}  {'avg_planets':>11}  {'surv%':>5}"
    )
    ranked = sorted(labels, key=lambda label: (-ratings[label], -wins_total[label], label))
    for place, label in enumerate(ranked, start=1):
        games = games_total[label]
        win_rate = wins_total[label] / games * 100.0 if games else 0.0
        losses = games - wins_total[label] - ties_total[label]
        avg_steps = steps_sum[label] / games if games else 0.0
        avg_ships = ships_sum[label] / games if games else 0.0
        avg_planets = planets_sum[label] / games if games else 0.0
        surv = alive_sum[label] / games * 100.0 if games else 0.0
        wtl = f"{wins_total[label]}-{ties_total[label]}-{losses}"
        print(
            f"{place:>2}  {label:<20}  {wtl:>9}  {win_rate:5.1f}  {ratings[label]:7.1f}  "
            f"{avg_steps:9.1f}  {avg_ships:9.1f}  {avg_planets:11.2f}  {surv:5.1f}"
        )

    print("\nPairwise matrix (row wins vs column):")
    header = " " * 14 + "".join(f"{label[:10]:>12}" for label in labels)
    print(header)
    for i, label in enumerate(labels):
        row = f"{label[:12]:<12}  "
        for j in range(len(labels)):
            if i == j:
                row += f"{'--':>12}"
            else:
                wins_a, wins_b, _ = matrix[(i, j)]
                row += f"{wins_a}-{wins_b:<8}".rjust(12)
        print(row)


if __name__ == "__main__":
    main()
