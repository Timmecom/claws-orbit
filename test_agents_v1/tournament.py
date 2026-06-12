"""
Tournament runner with round-robin, adaptive random, and ranked-round modes.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import concurrent.futures
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time as time_module
from typing import Any

try:
    from arena_core import (
        POLICY_MODE_CHOICES,
        fit_regularized_elo_ratings,
        get_competitor,
        label_for_spec,
        parse_v32_search_spec,
        policy_mode_to_deterministic,
        resolve_device,
        resolve_fill,
        resolve_policy_mode,
        resolve_players,
        run_matchup_schedule,
        run_series,
        summarize_pairing_stats,
        is_v32_search_spec,
    )
except ModuleNotFoundError:
    from test_agents_v1.arena_core import (
        POLICY_MODE_CHOICES,
        fit_regularized_elo_ratings,
        get_competitor,
        label_for_spec,
        parse_v32_search_spec,
        policy_mode_to_deterministic,
        resolve_device,
        resolve_fill,
        resolve_policy_mode,
        resolve_players,
        run_matchup_schedule,
        run_series,
        summarize_pairing_stats,
        is_v32_search_spec,
    )


_PLAYERS_CHOICES = ["auto", "2", "4"]
_FILL_CHOICES = ["random", "self"]
_MODE_CHOICES = ["round_robin", "adaptive_random", "ranked_rounds"]
_MATCHUP_EXECUTION_CHOICES = ["threaded", "fused", "fused-active"]
_CACHE_SCHEMA_VERSION = 2
_TOURNAMENT_SCHEMA_VERSION = 2
_DEFAULT_CACHE_PATH = Path(__file__).resolve().parent / "tournament_cache.json"
_DEFAULT_TOURNAMENT_CACHE_PATH = Path(__file__).resolve().parent / "adaptive_tournament_cache.json"
_DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "tournament_results"
_FINGERPRINT_SUFFIXES = {".zip", ".pt", ".onnx", ".py"}
_DEFAULTS = {
    "mode": "round_robin",
    "n": 10,
    "players": "auto",
    "fill": None,
    "seed": 0,
    "env_seed": 0,
    "device": "cpu",
    "parallel_envs": 64,
    "policy_mode": None,
    "stale_time": None,
    "rounds": 10,
    "pairing_threshold": 32,
    "games_per_matchup": 64,
    "duel_draw_margin": 6,
    "batch_matchups": 8,
    "matchup_execution": "threaded",
    "convergence_min_matchups": 2,
    "convergence_rd_threshold": 55.0,
    "convergence_rating_delta": 4.0,
    "convergence_wilson_width": 0.35,
    "tournament_cache_path": None,
    "results_dir": None,
}
_CONFIG_KEYS = {"agents", *_DEFAULTS.keys(), "draw_margin"}  # draw_margin is a deprecated alias.
_STALE_TIME_RE = re.compile(r"^\s*(\d+)([smhd]?)\s*$", re.IGNORECASE)
_CLOCK_TIME_RE = re.compile(r"^\s*(\d{1,2})(?::(\d{2}))?\s*([ap]m)?\s*$", re.IGNORECASE)
_DATED_TIME_RE = re.compile(r"^\s*(\d{4}-\d{2}-\d{2})\s+(.+?)\s*$", re.IGNORECASE)
_DAY_PREFIX_RE = re.compile(r"^\s*(today|yesterday)\s+(.+?)\s*$", re.IGNORECASE)
_GLICKO_SCALE = 173.7178
_GLICKO_BASE_RATING = 1500.0
_GLICKO_MIN_RD = 30.0
_GLICKO_MAX_RD = 350.0
_GLICKO_MIN_SIGMA = 1e-4
_GLICKO_MAX_SIGMA = 1.0


@dataclass
class MatchupPlan:
    matchup_id: str
    agents: list[str]
    labels: list[str]
    round_index: int
    game_seed_start: int
    kind: str

    def to_payload(self) -> dict[str, Any]:
        return {
            "matchup_id": self.matchup_id,
            "agents": list(self.agents),
            "labels": list(self.labels),
            "round_index": int(self.round_index),
            "game_seed_start": int(self.game_seed_start),
            "kind": self.kind,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "MatchupPlan":
        return cls(
            matchup_id=str(payload["matchup_id"]),
            agents=list(payload["agents"]),
            labels=list(payload["labels"]),
            round_index=int(payload["round_index"]),
            game_seed_start=int(payload["game_seed_start"]),
            kind=str(payload["kind"]),
        )


class _TeeWriter:
    def __init__(self, *streams: Any) -> None:
        self._streams = streams

    def write(self, data: str) -> int:
        for stream in self._streams:
            stream.write(data)
            if hasattr(stream, "flush"):
                stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self._streams:
            stream.flush()


def _write_json_atomic(path: Path, payload: dict[str, Any], *, pretty: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    if pretty:
        serialized = json.dumps(payload, indent=2, sort_keys=True)
    else:
        serialized = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    temp_path.write_text(serialized, encoding="utf-8")
    last_error: PermissionError | None = None
    for attempt in range(8):
        try:
            temp_path.replace(path)
            return
        except PermissionError as exc:
            last_error = exc
            # Windows can transiently lock files during indexing/AV scans.
            time_module.sleep(0.05 * (attempt + 1))
    if temp_path.exists():
        try:
            temp_path.unlink()
        except OSError:
            pass
    if last_error is not None:
        raise last_error


def _resolve_config_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_file():
        return p
    sibling = Path(__file__).resolve().parent / raw
    if sibling.is_file():
        return sibling
    raise FileNotFoundError(f"Config file not found: {raw}")


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} must be a JSON object.")
    unknown = set(data.keys()) - _CONFIG_KEYS
    if unknown:
        raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
    if "agents" in data and not (isinstance(data["agents"], list) and all(isinstance(a, str) for a in data["agents"])):
        raise ValueError(f"Config {path}: 'agents' must be a list of strings.")
    if "draw_margin" in data:
        if "duel_draw_margin" in data and data["duel_draw_margin"] != data["draw_margin"]:
            raise ValueError("Config cannot set both 'draw_margin' and 'duel_draw_margin' to different values.")
        data = dict(data)
        data["duel_draw_margin"] = data.pop("draw_margin")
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
    if is_v32_search_spec(spec):
        model_path, params = parse_v32_search_spec(spec)
        path = Path(model_path)
        resolved = path if path.is_file() else (Path.cwd() / path)
        resolved = resolved.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Agent file not found for tournament fingerprinting: {model_path!r}")
        return {
            "kind": "v32search",
            "spec": spec,
            "path": str(resolved),
            "sha256": _file_sha256(resolved),
            "params": json.dumps(params, sort_keys=True, separators=(",", ":")),
        }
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
    return {"kind": "builtin", "spec": spec}


def _normalize_agent_identity(spec: str) -> dict[str, str]:
    """Return a stable tournament identity for a competitor spec.

    Stateful tournament resume should not depend on whether the user passed
    `rule-agents\\lb-001.py`, `./rule-agents/lb-001.py`, or an absolute path.
    For file-backed specs we normalize to the resolved absolute path and content
    fingerprint. Builtins keep their symbolic name.
    """
    fingerprint = fingerprint_agent(spec)
    if fingerprint["kind"] == "file":
        return {
            "kind": "file",
            "path": fingerprint["path"],
            "sha256": fingerprint["sha256"],
        }
    return {
        "kind": fingerprint["kind"],
        "spec": fingerprint["spec"],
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
        if existing is None or str(entry.get("updated_at", "")) >= str(existing.get("updated_at", "")):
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
    _write_json_atomic(cache_path, cache_data)


def load_mode_state(cache_path: Path) -> dict[str, Any]:
    if not cache_path.exists():
        return {"schema_version": _TOURNAMENT_SCHEMA_VERSION, "tournaments": {}}
    with cache_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid adaptive tournament cache format in {cache_path}")
    tournaments = data.get("tournaments", {})
    if not isinstance(tournaments, dict):
        raise ValueError(f"Invalid adaptive tournament cache entries in {cache_path}")
    return {"schema_version": _TOURNAMENT_SCHEMA_VERSION, "tournaments": tournaments}


def save_mode_state(cache_path: Path, cache_data: dict[str, Any]) -> None:
    _write_json_atomic(cache_path, cache_data, pretty=False)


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


def _hash_seed(*parts: Any) -> int:
    digest = hashlib.sha256("|".join(str(part) for part in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _make_tournament_key(
    *,
    mode: str,
    agents: list[dict[str, str]],
    players: int,
    fill: str | None,
    policy_mode: str,
    env_seed: int,
    games_per_matchup: int,
    duel_draw_margin: int,
    rounds: int,
    pairing_threshold: int,
) -> str:
    return _stable_json_dumps(
        {
            "schema_version": _TOURNAMENT_SCHEMA_VERSION,
            "mode": mode,
            "agents": agents,
            "players": players,
            "fill": fill,
            "policy_mode": policy_mode,
            "env_seed": int(env_seed),
            "games_per_matchup": int(games_per_matchup),
            "duel_draw_margin": int(duel_draw_margin),
            "rounds": int(rounds),
            "pairing_threshold": int(pairing_threshold),
        }
    )


def _compute_tournament_id(
    *,
    mode: str,
    agents: list[str],
    players: int,
    fill: str | None,
    deterministic: bool,
    env_seed: int,
    games_per_matchup: int,
    duel_draw_margin: int,
    rounds: int,
    pairing_threshold: int,
) -> str:
    return hashlib.sha256(
        _make_tournament_key(
            mode=mode,
            agents=[_normalize_agent_identity(agent) for agent in agents],
            players=players,
            fill=fill,
            policy_mode="deterministic" if deterministic else "stochastic",
            env_seed=env_seed,
            games_per_matchup=games_per_matchup,
            duel_draw_margin=duel_draw_margin,
            rounds=rounds,
            pairing_threshold=pairing_threshold,
        ).encode("utf-8")
    ).hexdigest()[:16]


def _state_matches_request(
    state: dict[str, Any],
    *,
    mode: str,
    agents: list[str],
    players: int,
    fill: str | None,
    policy_mode: str,
    env_seed: int,
    games_per_matchup: int,
    duel_draw_margin: int,
    rounds: int,
    pairing_threshold: int,
) -> bool:
    if state.get("mode") != mode:
        return False

    stored_agents = state.get("agents")
    if not isinstance(stored_agents, list) or len(stored_agents) != len(agents):
        return False

    stored_norm = [_normalize_agent_identity(agent) for agent in stored_agents]
    requested_norm = [_normalize_agent_identity(agent) for agent in agents]
    if stored_norm != requested_norm:
        return False

    # Newer saved states include full request metadata. Older ones may not.
    comparisons = {
        "players": players,
        "fill": fill,
        "policy_mode": policy_mode,
        "env_seed": int(env_seed),
        "games_per_matchup": int(games_per_matchup),
    }
    for key, expected in comparisons.items():
        if key in state and state.get(key) != expected:
            return False
    expected_duel_draw_margin = int(duel_draw_margin)
    if "duel_draw_margin" in state and int(state["duel_draw_margin"]) != expected_duel_draw_margin:
        return False
    if "duel_draw_margin" not in state and "draw_margin" in state and int(state["draw_margin"]) != expected_duel_draw_margin:
        return False

    stored_rounds = state.get("rounds")
    if stored_rounds is not None:
        stored_rounds = int(stored_rounds)
        if mode == "ranked_rounds":
            if stored_rounds > int(rounds):
                return False
        elif stored_rounds != int(rounds):
            return False

    stored_threshold = state.get("pairing_threshold")
    if stored_threshold is not None:
        stored_threshold = int(stored_threshold)
        if mode == "adaptive_random":
            if stored_threshold > int(pairing_threshold):
                return False
        elif stored_threshold != int(pairing_threshold):
            return False
    return True


def _find_existing_tournament_state(
    tournaments: dict[str, Any],
    *,
    tournament_id: str,
    mode: str,
    agents: list[str],
    players: int,
    fill: str | None,
    policy_mode: str,
    env_seed: int,
    games_per_matchup: int,
    duel_draw_margin: int,
    rounds: int,
    pairing_threshold: int,
) -> tuple[str | None, dict[str, Any] | None]:
    direct = tournaments.get(tournament_id)
    if direct is not None:
        return tournament_id, direct

    for existing_id, state in tournaments.items():
        if not isinstance(state, dict):
            continue
        if _state_matches_request(
            state,
            mode=mode,
            agents=agents,
            players=players,
            fill=fill,
            policy_mode=policy_mode,
            env_seed=env_seed,
            games_per_matchup=games_per_matchup,
            duel_draw_margin=duel_draw_margin,
            rounds=rounds,
            pairing_threshold=pairing_threshold,
        ):
            return existing_id, state
    return None, None


def _create_initial_glicko_state(labels: list[str]) -> dict[str, dict[str, float]]:
    return {
        label: {
            "rating": 1500.0,
            "rd": 350.0,
            "sigma": 0.06,
            "matches": 0.0,
            "score": 0.0,
        }
        for label in labels
    }


def _sanitize_glicko_entry(entry: dict[str, Any], *, fallback_rating: float = _GLICKO_BASE_RATING) -> dict[str, float]:
    rating = float(entry.get("rating", fallback_rating))
    rd = float(entry.get("rd", _GLICKO_MAX_RD))
    sigma = float(entry.get("sigma", 0.06))
    matches = float(entry.get("matches", 0.0))
    score = float(entry.get("score", 0.0))

    if not math.isfinite(rating) or abs(rating) > 10000.0:
        rating = float(fallback_rating)
    if not math.isfinite(rd):
        rd = _GLICKO_MAX_RD
    rd = min(max(rd, _GLICKO_MIN_RD), _GLICKO_MAX_RD)
    if not math.isfinite(sigma):
        sigma = 0.06
    sigma = min(max(sigma, _GLICKO_MIN_SIGMA), _GLICKO_MAX_SIGMA)
    if not math.isfinite(matches) or matches < 0.0:
        matches = 0.0
    if not math.isfinite(score) or score < 0.0:
        score = 0.0

    return {
        "rating": rating,
        "rd": rd,
        "sigma": sigma,
        "matches": matches,
        "score": score,
    }


def _sanitize_glicko_state(
    glicko: dict[str, dict[str, Any]],
    ratings: dict[str, float],
) -> dict[str, dict[str, float]]:
    return {
        label: _sanitize_glicko_entry(entry, fallback_rating=float(ratings.get(label, _GLICKO_BASE_RATING)))
        for label, entry in glicko.items()
    }


def _g(phi: float) -> float:
    return 1.0 / math.sqrt(1.0 + 3.0 * phi * phi / (math.pi * math.pi))


def _e(mu: float, mu_j: float, phi_j: float) -> float:
    scaled = _g(phi_j) * (mu - mu_j)
    if scaled >= 0.0:
        exp_neg = math.exp(-scaled)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(scaled)
    return exp_pos / (1.0 + exp_pos)


def _update_glicko_player(
    rating: float,
    rd: float,
    sigma: float,
    results: list[tuple[float, float, float]],
    tau: float = 0.5,
) -> tuple[float, float, float]:
    if not results:
        phi_star = math.sqrt((rd / _GLICKO_SCALE) ** 2 + sigma * sigma)
        return rating, min(_GLICKO_MAX_RD, phi_star * _GLICKO_SCALE), sigma
    mu = (rating - _GLICKO_BASE_RATING) / _GLICKO_SCALE
    phi = rd / _GLICKO_SCALE
    v_inv = 0.0
    delta_sum = 0.0
    for opp_rating, opp_rd, score in results:
        mu_j = (opp_rating - _GLICKO_BASE_RATING) / _GLICKO_SCALE
        phi_j = opp_rd / _GLICKO_SCALE
        g_val = _g(phi_j)
        e_val = _e(mu, mu_j, phi_j)
        v_inv += g_val * g_val * e_val * (1.0 - e_val)
        delta_sum += g_val * (score - e_val)
    v = 1.0 / max(v_inv, 1e-12)
    delta = v * delta_sum
    a = math.log(sigma * sigma)

    def f(x: float) -> float:
        exp_x = math.exp(x)
        num = exp_x * (delta * delta - phi * phi - v - exp_x)
        den = 2.0 * (phi * phi + v + exp_x) ** 2
        return (num / den) - ((x - a) / (tau * tau))

    if delta * delta > phi * phi + v:
        b = math.log(delta * delta - phi * phi - v)
    else:
        k = 1
        while f(a - k * tau) < 0.0:
            k += 1
        b = a - k * tau
    A = a
    B = b
    fA = f(A)
    fB = f(B)
    for _ in range(60):
        denom = fB - fA
        if abs(denom) < 1e-12:
            break
        c = A + (A - B) * fA / denom
        fc = f(c)
        if fc * fB <= 0.0:
            A = B
            fA = fB
        else:
            fA /= 2.0
        B = c
        fB = fc
        if abs(B - A) <= 1e-6:
            break
    sigma_prime = min(max(math.exp(A / 2.0), _GLICKO_MIN_SIGMA), _GLICKO_MAX_SIGMA)
    phi_star = math.sqrt(phi * phi + sigma_prime * sigma_prime)
    phi_prime = 1.0 / math.sqrt((1.0 / (phi_star * phi_star)) + (1.0 / v))
    mu_prime = mu + phi_prime * phi_prime * delta_sum
    rating_prime = _GLICKO_BASE_RATING + _GLICKO_SCALE * mu_prime
    rd_prime = min(max(_GLICKO_SCALE * phi_prime, _GLICKO_MIN_RD), _GLICKO_MAX_RD)
    if not math.isfinite(rating_prime) or abs(rating_prime) > 10000.0:
        rating_prime = rating
    return rating_prime, rd_prime, sigma_prime


def _update_glicko_batch(
    glicko: dict[str, dict[str, float]],
    matchup_labels: list[str],
    scores: dict[str, float],
) -> None:
    snapshot = {label: dict(state) for label, state in glicko.items()}
    for label in matchup_labels:
        results: list[tuple[float, float, float]] = []
        for opponent in matchup_labels:
            if opponent == label:
                continue
            results.append((snapshot[opponent]["rating"], snapshot[opponent]["rd"], scores[label]))
        rating, rd, sigma = _update_glicko_player(
            snapshot[label]["rating"],
            snapshot[label]["rd"],
            snapshot[label]["sigma"],
            results,
        )
        glicko[label]["rating"] = rating
        glicko[label]["rd"] = rd
        glicko[label]["sigma"] = sigma
        glicko[label]["matches"] += 1.0
        glicko[label]["score"] += scores[label]


def _wilson_half_width(wins: float, total: int, z: float = 1.96) -> float:
    if total <= 0:
        return 1.0
    p = wins / total
    denom = 1.0 + z * z / total
    center = p + z * z / (2.0 * total)
    spread = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)
    low = max(0.0, (center - spread) / denom)
    high = min(1.0, (center + spread) / denom)
    return (high - low) / 2.0


def _make_decisive_result(stats: dict[str, Any], *, duel_draw_margin: int, players: int, labels: list[str]) -> dict[str, Any]:
    if players == 2:
        wins_left = int(stats["wins_a"])
        wins_right = int(stats["wins_b"])
        ties = int(stats["ties"])
        margin = abs(wins_left - wins_right)
        if margin <= duel_draw_margin:
            outcome = "draw"
            rating_scores = {labels[0]: 0.5, labels[1]: 0.5}
            points = {labels[0]: 0.5, labels[1]: 0.5}
        elif wins_left > wins_right:
            outcome = "left_win"
            rating_scores = {labels[0]: 1.0, labels[1]: 0.0}
            points = {labels[0]: 1.0, labels[1]: 0.0}
        else:
            outcome = "right_win"
            rating_scores = {labels[0]: 0.0, labels[1]: 1.0}
            points = {labels[0]: 0.0, labels[1]: 1.0}
        left_score = rating_scores[labels[0]]
        return {
            "wins_left": wins_left,
            "wins_right": wins_right,
            "ties": ties,
            "margin": margin,
            "outcome": outcome,
            "scores": rating_scores,
            "rating_scores": rating_scores,
            "points": points,
            "pairwise_scores": [
                {
                    "left_label": labels[0],
                    "right_label": labels[1],
                    "left_score": left_score,
                    "right_score": 1.0 - left_score,
                }
            ],
        }

    winner_counts = {label: int(stats.get("winner_counts", {}).get(label, 0)) for label in labels}
    top_wins = max(winner_counts.values(), default=0)
    top_labels = sorted(label for label in labels if winner_counts[label] == top_wins)
    winner_label = top_labels[0] if top_labels else labels[0]
    if len(top_labels) == 1:
        points = {label: (4.0 if label == winner_label else 0.0) for label in labels}
        outcome = "winner_take_all"
    else:
        points = {label: (1.0 if label in top_labels else 0.0) for label in labels}
        outcome = f"shared_top_{len(top_labels)}"

    # `scores` is the display/top-result score used by the live table.
    # `rating_scores` is the average pairwise placement result used by Glicko.
    # `pairwise_scores` is the full set of head-to-head placement results used by Elo.
    display_scores = {label: (1.0 if label in top_labels else 0.0) for label in labels}
    pairwise_scores: list[dict[str, Any]] = []
    rating_totals = {label: 0.0 for label in labels}
    rating_counts = {label: 0 for label in labels}
    for left, right in itertools.combinations(labels, 2):
        if winner_counts[left] > winner_counts[right]:
            left_score = 1.0
        elif winner_counts[left] < winner_counts[right]:
            left_score = 0.0
        else:
            left_score = 0.5
        right_score = 1.0 - left_score
        pairwise_scores.append(
            {
                "left_label": left,
                "right_label": right,
                "left_score": left_score,
                "right_score": right_score,
            }
        )
        rating_totals[left] += left_score
        rating_totals[right] += right_score
        rating_counts[left] += 1
        rating_counts[right] += 1
    rating_scores = {
        label: rating_totals[label] / rating_counts[label] if rating_counts[label] else 0.0
        for label in labels
    }
    return {
        "winner_counts": winner_counts,
        "winner_label": winner_label,
        "winner_labels": top_labels,
        "outcome": outcome,
        "scores": display_scores,
        "rating_scores": rating_scores,
        "pairwise_scores": pairwise_scores,
        "points": points,
    }

def _run_matchups(
    plans: list[MatchupPlan],
    *,
    games_per_matchup: int,
    players: int,
    fill: str | None,
    deterministic: bool,
    device: str,
    batch_matchups: int,
    matchup_execution: str,
    competitor_cache: dict[tuple[str, bool, str], Any] | None = None,
) -> list[dict[str, Any]]:
    if not plans:
        return []
    if competitor_cache is None:
        competitor_cache = {}

    all_specs = {spec for plan in plans for spec in plan.agents}
    for spec in all_specs:
        get_competitor(spec, competitor_cache, deterministic=deterministic, device=device)

    def _decorate_result(plan: MatchupPlan, result: dict[str, Any]) -> dict[str, Any]:
        entry = dict(result)
        entry["round_index"] = plan.round_index
        entry["labels"] = plan.labels
        entry["kind"] = plan.kind
        return entry

    def _run_single_matchup(plan: MatchupPlan) -> dict[str, Any]:
        grouped = run_matchup_schedule(
            matchups=[
                {
                    "matchup_id": plan.matchup_id,
                    "agent_specs": plan.agents,
                    "seed_base": plan.game_seed_start,
                }
            ],
            games_per_matchup=games_per_matchup,
            players=players,
            fill=fill,
            deterministic=deterministic,
            device=device,
            parallel_envs=games_per_matchup,
            seed_base=plan.game_seed_start,
            competitor_cache=competitor_cache,
        )
        return _decorate_result(plan, grouped[0])

    def _run_fused_chunk(chunk: list[MatchupPlan]) -> list[dict[str, Any]]:
        chunk_seed_base = min(plan.game_seed_start for plan in chunk)
        grouped = run_matchup_schedule(
            matchups=[
                {
                    "matchup_id": plan.matchup_id,
                    "agent_specs": plan.agents,
                    "seed_base": plan.game_seed_start,
                }
                for plan in chunk
            ],
            games_per_matchup=games_per_matchup,
            players=players,
            fill=fill,
            deterministic=deterministic,
            device=device,
            parallel_envs=games_per_matchup * max(1, len(chunk)),
            seed_base=chunk_seed_base,
            competitor_cache=competitor_cache,
            active_only_actions=matchup_execution == "fused-active",
        )
        return [_decorate_result(plan, result) for plan, result in zip(chunk, grouped, strict=False)]

    if batch_matchups <= 1 or len(plans) <= 1:
        return [_run_single_matchup(plan) for plan in plans]

    executed: list[dict[str, Any]] = []
    for start in range(0, len(plans), batch_matchups):
        chunk = plans[start : start + batch_matchups]
        if matchup_execution in {"fused", "fused-active"}:
            executed.extend(_run_fused_chunk(chunk))
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunk)) as pool:
                futures = [pool.submit(_run_single_matchup, plan) for plan in chunk]
                for future in futures:
                    executed.append(future.result())
    return executed


def _collect_matchup_stats(matchup_result: dict[str, Any], *, players: int) -> dict[str, Any]:
    results = matchup_result["results"]
    if players == 2:
        stats = summarize_pairing_stats(results)
        stats.pop("results", None)
        return stats
    winner_counts = {label: 0 for label in matchup_result["labels"]}
    winner_label_to_count_key = dict.fromkeys(winner_counts, None)
    for label in winner_counts:
        winner_label_to_count_key[label] = label
        normalized = label_for_spec(label)
        winner_label_to_count_key.setdefault(normalized, label)
    for game in results:
        winner_labels = list(dict.fromkeys(game["winner_labels"]))
        if len(winner_labels) == 1:
            count_key = winner_label_to_count_key.get(winner_labels[0])
            if count_key in winner_counts:
                winner_counts[count_key] += 1
    return {"games": len(results), "winner_counts": winner_counts}


def _strip_raw_game_payload(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_raw_game_payload(item)
            for key, item in value.items()
            if key not in {"results", "final_frame", "frames"}
        }
    if isinstance(value, list):
        return [_strip_raw_game_payload(item) for item in value]
    return value


def _pair_key(labels: list[str]) -> str:
    return "|".join(sorted(labels))


def _board_key(labels: list[str]) -> str:
    return "|".join(sorted(labels))


def _label_pairs(labels: list[str]) -> list[tuple[str, str]]:
    return [tuple(pair) for pair in itertools.combinations(sorted(labels), 2)]


def _pair_matchup_count(state: dict[str, Any], left: str, right: str) -> int:
    value = dict(state.get("pair_stats", {})).get(_pair_key([left, right]), {})
    return int(value.get("matchups", 0)) if isinstance(value, dict) else 0


def _board_matchup_count(state: dict[str, Any], labels: list[str]) -> int:
    value = dict(state.get("board_stats", {})).get(_board_key(labels), {})
    return int(value.get("matchups", 0)) if isinstance(value, dict) else 0


def _ensure_pair_state(state: dict[str, Any], left: str, right: str) -> dict[str, Any]:
    pair_stats = state.setdefault("pair_stats", defaultdict(lambda: {"matchups": 0, "wins": 0.0, "draws": 0.0}))
    key = _pair_key([left, right])
    pair_state = pair_stats[key]
    pair_state.setdefault("matchups", 0)
    pair_state.setdefault("wins", 0.0)
    pair_state.setdefault("draws", 0.0)
    return pair_state


def _ensure_board_state(state: dict[str, Any], labels: list[str]) -> dict[str, Any]:
    board_stats = state.setdefault("board_stats", defaultdict(lambda: {"matchups": 0}))
    key = _board_key(labels)
    board_state = board_stats[key]
    board_state.setdefault("matchups", 0)
    return board_state


def _record_four_player_board(state: dict[str, Any], labels: list[str]) -> None:
    if len(set(labels)) != 4:
        return
    board_state = _ensure_board_state(state, labels)
    board_state["matchups"] = int(board_state.get("matchups", 0)) + 1
    rematches = state.setdefault("rematch_pairs", set())
    for left, right in _label_pairs(labels):
        rematches.add((left, right))


def _rebuild_four_player_repeat_stats_from_history(state: dict[str, Any]) -> None:
    if int(state.get("players", 0)) != 4:
        return
    existing_board_stats = state.get("board_stats", {})
    if isinstance(existing_board_stats, dict) and existing_board_stats:
        return
    pair_stats = defaultdict(lambda: {"matchups": 0, "wins": 0.0, "draws": 0.0})
    board_stats = defaultdict(lambda: {"matchups": 0})
    rematches: set[tuple[str, str]] = set()
    rebuilt_elo_pairings: list[dict[str, Any]] = []
    state["pair_stats"] = pair_stats
    state["board_stats"] = board_stats
    state["rematch_pairs"] = rematches
    for pairing in state.get("matchup_history", []):
        labels = list(pairing.get("labels", []))
        if len(set(labels)) != 4:
            continue
        board_stats[_board_key(labels)]["matchups"] += 1
        decisive = dict(pairing.get("decisive", {}))
        pairwise_rows = decisive.get("pairwise_scores")
        if not isinstance(pairwise_rows, list):
            winner_counts = decisive.get("winner_counts")
            if isinstance(winner_counts, dict):
                pairwise_rows = _make_decisive_result(
                    {"winner_counts": winner_counts},
                    duel_draw_margin=0,
                    players=4,
                    labels=labels,
                )["pairwise_scores"]
            else:
                pairwise_rows = [
                    {"left_label": left, "right_label": right, "left_score": 0.5, "right_score": 0.5}
                    for left, right in _label_pairs(labels)
                ]
        for row in pairwise_rows:
            left = str(row.get("left_label", ""))
            right = str(row.get("right_label", ""))
            if not left or not right or left == right:
                continue
            left_score = float(row.get("left_score", 0.5))
            pair_state = pair_stats[_pair_key([left, right])]
            pair_state["matchups"] += 1
            if left_score == 1.0:
                pair_state["wins"] += 1.0
            elif left_score == 0.5:
                pair_state["draws"] += 1.0
            rematches.add(tuple(sorted((left, right))))
            rebuilt_elo_pairings.append(
                {
                    "left_label": left,
                    "right_label": right,
                    "wins_left": 1 if left_score == 1.0 else 0,
                    "wins_right": 1 if left_score == 0.0 else 0,
                    "ties": 1 if left_score == 0.5 else 0,
                    "games": 1,
                }
            )
    if rebuilt_elo_pairings:
        state["elo_pairings"] = rebuilt_elo_pairings
        state["ratings"].update(compute_tournament_ratings(list(state["ratings"].keys()), rebuilt_elo_pairings))


def _legal_four_player_boards(agent_specs: list[str]) -> list[list[str]]:
    if len(agent_specs) < 4:
        raise ValueError("4-player tournament modes require at least four distinct agents.")
    boards: list[list[str]] = []
    for combo in itertools.combinations(agent_specs, 4):
        if len(set(combo)) == 4:
            boards.append(list(combo))
    return boards


def _serialize_glicko(glicko: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    return {
        label: {
            key: float(value)
            for key, value in state.items()
        }
        for label, state in glicko.items()
    }


def _append_round_file(results_dir: Path, tournament_id: str, round_summary: dict[str, Any]) -> None:
    tournament_dir = results_dir / tournament_id
    tournament_dir.mkdir(parents=True, exist_ok=True)
    round_path = tournament_dir / f"round_{int(round_summary['round_index']) + 1:03d}.json"
    round_path.write_text(json.dumps(round_summary, indent=2, sort_keys=True), encoding="utf-8")


def _persist_state_snapshot(
    *,
    tournaments: dict[str, Any],
    cache_data: dict[str, Any],
    cache_path: Path,
    tournament_id: str,
    state: dict[str, Any],
) -> None:
    persistable = _compact_tournament_state(state)
    persistable["tournament_id"] = tournament_id
    persistable["pair_stats"] = dict(state["pair_stats"])
    persistable["board_stats"] = dict(state.get("board_stats", {}))
    persistable["rematch_pairs"] = [list(pair) for pair in sorted(state["rematch_pairs"])]
    persistable["glicko"] = _serialize_glicko(state["glicko"])
    tournaments[tournament_id] = persistable
    save_mode_state(cache_path, cache_data)


def _cleanup_orphaned_temp_files(cache_path: Path) -> None:
    temp_glob = f"{cache_path.name}.*.tmp"
    for temp_path in cache_path.parent.glob(temp_glob):
        try:
            temp_path.unlink()
        except OSError as exc:
            print(f"Warning: could not delete orphaned tournament temp file {temp_path}: {exc}")


def _compact_pairing_record(pairing: dict[str, Any]) -> dict[str, Any]:
    stats = dict(_strip_raw_game_payload(pairing.get("stats", {})))
    # Drop any legacy raw per-game payloads or nested frames from cache records.
    stats.pop("results", None)
    compact = {
        "labels": list(pairing.get("labels", [])),
        "stats": stats,
        "decisive": dict(pairing.get("decisive", {})),
        "ratings_before": dict(pairing.get("ratings_before", {})),
        "ratings_after": dict(pairing.get("ratings_after", {})),
        "glicko_after": {
            label: dict(values)
            for label, values in dict(pairing.get("glicko_after", {})).items()
        },
        "game_seeds": list(pairing.get("game_seeds", [])),
        "round_index": int(pairing.get("round_index", 0)),
        "matchup_id": str(pairing.get("matchup_id", "")),
        "kind": str(pairing.get("kind", "")),
    }
    return compact


def _compact_round_summary(round_summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "round_index": int(round_summary.get("round_index", 0)),
        "bye": round_summary.get("bye"),
        "pairings": [_compact_pairing_record(pairing) for pairing in round_summary.get("pairings", [])],
        "started_at": round_summary.get("started_at"),
        "finished_at": round_summary.get("finished_at"),
        "convergence": dict(round_summary.get("convergence", {})),
        "standings": list(round_summary.get("standings", [])),
    }


def _compact_active_round(active_round: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(active_round, dict):
        return None
    return {
        "round_index": int(active_round.get("round_index", 0)),
        "bye": active_round.get("bye"),
        "plans": [dict(plan) for plan in active_round.get("plans", [])],
        "next_plan_index": int(active_round.get("next_plan_index", 0)),
        "pairings": [_compact_pairing_record(pairing) for pairing in active_round.get("pairings", [])],
        "started_at": active_round.get("started_at"),
    }


def _compact_tournament_state(state: dict[str, Any]) -> dict[str, Any]:
    compact = dict(state)
    compact["matchup_history"] = [_compact_pairing_record(pairing) for pairing in state.get("matchup_history", [])]
    compact["round_summaries"] = [_compact_round_summary(round_summary) for round_summary in state.get("round_summaries", [])]
    compact["pair_stats"] = dict(state.get("pair_stats", {}))
    compact["board_stats"] = dict(state.get("board_stats", {}))
    compact["active_round"] = _compact_active_round(state.get("active_round"))
    compact["seed_ledger"] = [
        {
            "matchup_id": str(item.get("matchup_id", "")),
            "round_index": int(item.get("round_index", 0)),
            "labels": list(item.get("labels", [])),
            "game_seeds": list(item.get("game_seeds", [])),
        }
        for item in state.get("seed_ledger", [])
    ]
    return compact


def _rank_labels(labels: list[str], state: dict[str, Any], *, mode: str) -> list[str]:
    ratings = state["ratings"]
    glicko = state["glicko"]
    scorecard = state["scorecard"]
    if mode == "ranked_rounds":
        return sorted(
            labels,
            key=lambda label: (
                -scorecard[label]["score"],
                -ratings[label],
                glicko[label]["rd"],
                label,
            ),
        )
    return sorted(labels, key=lambda label: (-ratings[label], glicko[label]["rd"], label))


def _summarize_state(labels: list[str], state: dict[str, Any], *, mode: str) -> list[str]:
    ratings = state["ratings"]
    glicko = state["glicko"]
    scorecard = state["scorecard"]
    ranked = _rank_labels(labels, state, mode=mode)
    lines = []
    for place, label in enumerate(ranked, start=1):
        bucket = scorecard[label]
        lines.append(
            f"{place:>2}  {label:<20}  score={bucket['score']:5.1f}  elo={ratings[label]:7.1f}  "
            f"glicko={glicko[label]['rating']:7.1f}  rd={glicko[label]['rd']:6.1f}"
        )
    return lines


def _pairing_cell_for_label(pairing: dict[str, Any], label: str) -> str:
    labels = list(pairing["labels"])
    decisive = pairing["decisive"]
    if label not in labels:
        return ""

    if len(labels) == 2:
        opponent = labels[1] if labels[0] == label else labels[0]
        score = float(decisive["scores"][label])
        if score > 0.5:
            result = "W"
        elif score < 0.5:
            result = "L"
        else:
            result = "D"
        return f"{result} {opponent}"

    opponents = [other for other in labels if other != label]
    winner_labels = decisive.get("winner_labels", [decisive.get("winner_label")])
    result = "W" if label in winner_labels else "L"
    return f"{result} {','.join(opponents)}"


def _last_status_for_label(pairing: dict[str, Any], label: str) -> str:
    labels = list(pairing["labels"])
    if label not in labels:
        return ""
    decisive = pairing["decisive"]
    if len(labels) == 2:
        opponent = labels[1] if labels[0] == label else labels[0]
        score = float(decisive["scores"][label])
        if score > 0.5:
            result = "W"
        elif score < 0.5:
            result = "L"
        else:
            result = "D"
        return f"{result} {opponent}"

    opponents = [other for other in labels if other != label]
    winner_labels = decisive.get("winner_labels", [decisive.get("winner_label")])
    result = "W" if label in winner_labels else "L"
    return f"{result} {','.join(opponents)}"


def _build_round_pairing_table(labels: list[str], state: dict[str, Any], *, mode: str) -> list[str]:
    ranked = _rank_labels(labels, state, mode=mode)
    rounds = list(state.get("round_summaries", []))
    per_round: dict[int, dict[str, str]] = {}
    for round_summary in rounds:
        round_index = int(round_summary["round_index"])
        round_cells = {label: "" for label in labels}
        bye = round_summary.get("bye")
        if isinstance(bye, str) and bye in round_cells:
            round_cells[bye] = "BYE"
        for pairing in round_summary.get("pairings", []):
            for label in pairing["labels"]:
                round_cells[label] = _pairing_cell_for_label(pairing, label)
        per_round[round_index] = round_cells

        headers = ["rk", "agent", *[f"r{index + 1:02d}" for index in range(len(rounds))]]
    rows: list[list[str]] = []
    for place, label in enumerate(ranked, start=1):
        rows.append(
            [
                str(place),
                label,
                *[per_round.get(round_index, {}).get(label, "") for round_index in range(len(rounds))],
            ]
        )

    widths = [len(header) for header in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def fmt_row(row: list[str]) -> str:
        return "  ".join(cell.ljust(widths[idx]) for idx, cell in enumerate(row))

    lines = [fmt_row(headers), fmt_row(["-" * width for width in widths])]
    lines.extend(fmt_row(row) for row in rows)
    return lines


def _build_live_round_table(
    labels: list[str],
    state: dict[str, Any],
    round_summary: dict[str, Any],
    *,
    mode: str,
) -> list[str]:
    ranked = _rank_labels(labels, state, mode=mode)
    last_by_label = {label: "" for label in labels}
    bye = round_summary.get("bye")
    if isinstance(bye, str) and bye in last_by_label:
        last_by_label[bye] = "BYE"
    for pairing in round_summary.get("pairings", []):
        for label in pairing["labels"]:
            last_by_label[label] = _last_status_for_label(pairing, label)

    headers = ["rk", "agent", "pts", "last"]
    rows = [
        [
            str(place),
            label,
            f"{state['scorecard'][label]['score']:.1f}",
            last_by_label.get(label, ""),
        ]
        for place, label in enumerate(ranked, start=1)
    ]

    widths = [len(header) for header in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def fmt_row(row: list[str]) -> str:
        return "  ".join(cell.ljust(widths[idx]) for idx, cell in enumerate(row))

    lines = [fmt_row(headers), fmt_row(["-" * width for width in widths])]
    lines.extend(fmt_row(row) for row in rows)
    return lines


def _format_pairing_preview(specs: list[str]) -> str:
    return " vs ".join(label_for_spec(spec) for spec in specs)


def _print_round_preview(round_number: int, pairing_specs: list[list[str]], bye: str | None) -> None:
    if not pairing_specs and bye is None:
        return
    print("\n" + "=" * 96)
    print(f"ROUND {round_number} PREVIEW")
    print("=" * 96)
    if bye is not None:
        print(f"bye: {bye}")
    for specs in pairing_specs:
        print(_format_pairing_preview(specs))


def _write_round_pairing_table(results_dir: Path, tournament_id: str, table_lines: list[str]) -> Path:
    tournament_dir = results_dir / tournament_id
    tournament_dir.mkdir(parents=True, exist_ok=True)
    table_path = tournament_dir / "pairwise_results_by_round.txt"
    table_path.write_text("\n".join(table_lines) + "\n", encoding="utf-8")
    return table_path


def _pairing_weights_from_uncertainty(labels: list[str], glicko: dict[str, dict[str, float]]) -> list[str]:
    return sorted(labels, key=lambda label: (-glicko[label]["rd"], label))


def _make_ranked_duels(
    ordered_labels: list[str],
    label_to_spec: dict[str, str],
    rematches: set[tuple[str, str]],
) -> tuple[list[list[str]], str | None]:
    used: set[str] = set()
    pairings: list[list[str]] = []
    bye: str | None = None
    for label in ordered_labels:
        if label in used:
            continue
        partner_index = None
        for idx in range(len(ordered_labels)):
            candidate = ordered_labels[idx]
            if candidate == label or candidate in used:
                continue
            key = tuple(sorted((label, candidate)))
            if key not in rematches:
                partner_index = idx
                break
        if partner_index is None:
            for idx in range(len(ordered_labels)):
                candidate = ordered_labels[idx]
                if candidate != label and candidate not in used:
                    partner_index = idx
                    break
        if partner_index is None:
            bye = label
            used.add(label)
            continue
        partner = ordered_labels[partner_index]
        used.add(label)
        used.add(partner)
        pairings.append([label_to_spec[label], label_to_spec[partner]])
    return pairings, bye


def _ranked_board_cost(
    board: list[str],
    *,
    state: dict[str, Any],
    rank_index: dict[str, int],
    anchor: str,
    rnd: random.Random,
) -> tuple[int, int, float, float, int, float]:
    pair_repeat_sum = sum(_pair_matchup_count(state, left, right) for left, right in _label_pairs(board))
    scores = [float(state["scorecard"][label]["score"]) for label in board]
    ratings = [float(state["ratings"][label]) for label in board]
    rank_distance = sum(abs(rank_index[label] - rank_index[anchor]) for label in board if label != anchor)
    return (
        _board_matchup_count(state, board),
        pair_repeat_sum,
        max(scores) - min(scores),
        max(ratings) - min(ratings),
        rank_distance,
        rnd.random(),
    )


def _choose_ranked_round_bye(ordered_labels: list[str], state: dict[str, Any], rnd: random.Random) -> tuple[str | None, list[str]]:
    if len(ordered_labels) % 4 == 0:
        return None, list(ordered_labels)
    rank_index = {label: idx for idx, label in enumerate(ordered_labels)}
    min_matchups = min(int(state["scorecard"][label]["matchups"]) for label in ordered_labels)
    candidates = [label for label in ordered_labels if int(state["scorecard"][label]["matchups"]) == min_matchups]
    # Give byes to agents with the fewest played matchups; within that, prefer the lowest leaderboard rank.
    bye = max(candidates, key=lambda label: (rank_index[label], rnd.random()))
    return bye, [label for label in ordered_labels if label != bye]


def _build_ranked_four_player_boards(
    *,
    ordered_labels: list[str],
    label_to_spec: dict[str, str],
    state: dict[str, Any],
    rnd: random.Random,
) -> tuple[list[list[str]], str | None]:
    bye, remaining = _choose_ranked_round_bye(ordered_labels, state, rnd)
    rank_index = {label: idx for idx, label in enumerate(ordered_labels)}
    boards: list[list[str]] = []
    while len(remaining) >= 4:
        anchor = remaining[0]
        candidates = remaining[1:]
        if len(candidates) == 3:
            block = [anchor, *candidates]
        else:
            best_partners = min(
                itertools.combinations(candidates, 3),
                key=lambda combo: _ranked_board_cost(
                    [anchor, *combo],
                    state=state,
                    rank_index=rank_index,
                    anchor=anchor,
                    rnd=rnd,
                ),
            )
            block = [anchor, *best_partners]
        block_set = set(block)
        boards.append([label_to_spec[label] for label in block])
        remaining = [label for label in remaining if label not in block_set]
    return boards, bye


def _build_ranked_round_pairings(
    *,
    round_index: int,
    labels: list[str],
    label_to_spec: dict[str, str],
    state: dict[str, Any],
    players: int,
    rnd: random.Random,
) -> tuple[list[list[str]], str | None]:
    if players == 2:
        rematches = {tuple(pair) for pair in state["rematch_pairs"]}
        if round_index == 0:
            shuffled = list(labels)
            rnd.shuffle(shuffled)
        else:
            shuffled = _rank_labels(labels, state, mode="ranked_rounds")
        return _make_ranked_duels(shuffled, label_to_spec, rematches)

    ordered = _rank_labels(labels, state, mode="ranked_rounds")
    if round_index == 0 and all(
        float(state["scorecard"][label]["score"]) == 0.0 and int(state["scorecard"][label]["matchups"]) == 0
        for label in labels
    ):
        ordered = list(labels)
        rnd.shuffle(ordered)
    return _build_ranked_four_player_boards(
        ordered_labels=ordered,
        label_to_spec=label_to_spec,
        state=state,
        rnd=rnd,
    )

def _build_adaptive_pairings(
    *,
    labels: list[str],
    label_to_spec: dict[str, str],
    state: dict[str, Any],
    players: int,
    threshold_remaining: int,
    rnd: random.Random,
) -> list[list[str]]:
    if players == 2:
        ordered = _pairing_weights_from_uncertainty(labels, state["glicko"])
        pairings: list[list[str]] = []
        used: set[str] = set()
        for anchor in ordered:
            if anchor in used or len(pairings) >= threshold_remaining:
                continue
            candidates = [label for label in ordered if label != anchor and label not in used]
            if not candidates:
                continue
            candidates.sort(
                key=lambda label: (
                    state["pair_stats"][_pair_key([anchor, label])]["matchups"],
                    -state["glicko"][label]["rd"],
                    rnd.random(),
                )
            )
            opponent = candidates[0]
            used.add(anchor)
            used.add(opponent)
            pairings.append([label_to_spec[anchor], label_to_spec[opponent]])
        return pairings[:threshold_remaining]

    boards = _legal_four_player_boards([label_to_spec[label] for label in labels])
    boards.sort(key=lambda specs: (-sum(state["glicko"][label_for_spec(spec)]["rd"] for spec in specs), specs))
    return boards[:threshold_remaining]


def _compute_convergence(state: dict[str, Any], *, rd_threshold: float, rating_delta_threshold: float, wilson_width_threshold: float, min_matchups: int) -> dict[str, Any]:
    max_rd = max((bucket["rd"] for bucket in state["glicko"].values()), default=0.0)
    recent_rating_delta = max(state.get("recent_rating_deltas", [999.0])[-3:], default=999.0)
    pair_widths = []
    insufficient = 0
    for pair_state in state["pair_stats"].values():
        matchups = int(pair_state["matchups"])
        if matchups < min_matchups:
            insufficient += 1
            continue
        wins = float(pair_state["wins"]) + 0.5 * float(pair_state["draws"])
        pair_widths.append(_wilson_half_width(wins, matchups))
    max_pair_width = max(pair_widths, default=1.0 if insufficient else 0.0)
    converged = insufficient == 0 and max_rd <= rd_threshold and recent_rating_delta <= rating_delta_threshold and max_pair_width <= wilson_width_threshold
    return {
        "converged": converged,
        "max_rd": max_rd,
        "recent_rating_delta": recent_rating_delta,
        "max_pair_width": max_pair_width,
        "insufficient_pairs": insufficient,
    }


def _apply_matchup_result(
    *,
    state: dict[str, Any],
    matchup_result: dict[str, Any],
    duel_draw_margin: int,
    players: int,
) -> dict[str, Any]:
    labels = list(matchup_result["labels"])
    stats = _strip_raw_game_payload(_collect_matchup_stats(matchup_result, players=players))
    decisive = _make_decisive_result(stats, duel_draw_margin=duel_draw_margin, players=players, labels=labels)
    pairings_for_elo: list[dict[str, Any]] = []
    ratings_before = dict(state["ratings"])
    if players == 2:
        left, right = labels
        left_score = decisive["scores"][left]
        pairings_for_elo.append(
            {
                "left_label": left,
                "right_label": right,
                "wins_left": 1 if left_score == 1.0 else 0,
                "wins_right": 1 if left_score == 0.0 else 0,
                "ties": 1 if left_score == 0.5 else 0,
                "games": 1,
            }
        )
        pair_state = _ensure_pair_state(state, left, right)
        pair_state["matchups"] += 1
        if left_score == 1.0:
            pair_state["wins"] += 1.0
        elif left_score == 0.5:
            pair_state["draws"] += 1.0
        state["rematch_pairs"].add(tuple(sorted(labels)))
    else:
        _record_four_player_board(state, labels)
        for row in decisive.get("pairwise_scores", []):
            left = str(row["left_label"])
            right = str(row["right_label"])
            left_score = float(row["left_score"])
            pairings_for_elo.append(
                {
                    "left_label": left,
                    "right_label": right,
                    "wins_left": 1 if left_score == 1.0 else 0,
                    "wins_right": 1 if left_score == 0.0 else 0,
                    "ties": 1 if left_score == 0.5 else 0,
                    "games": 1,
                }
            )
            pair_state = _ensure_pair_state(state, left, right)
            pair_state["matchups"] += 1
            if left_score == 1.0:
                pair_state["wins"] += 1.0
            elif left_score == 0.5:
                pair_state["draws"] += 1.0
    _update_glicko_batch(state["glicko"], labels, decisive.get("rating_scores", decisive["scores"]))
    state["elo_pairings"].extend(pairings_for_elo)
    for label in labels:
        state["scorecard"][label]["score"] += decisive.get("points", decisive["scores"])[label]
        state["scorecard"][label]["matchups"] += 1
    return {
        "labels": labels,
        "stats": stats,
        "decisive": decisive,
        "ratings_before": ratings_before,
        "ratings_after": {label: state["ratings"][label] for label in labels},
        "glicko_after": {label: dict(state["glicko"][label]) for label in labels},
        "game_seeds": matchup_result["game_seeds"],
        "round_index": matchup_result["round_index"],
        "matchup_id": matchup_result["matchup_id"],
        "kind": matchup_result["kind"],
        "pending_elo_pairings": pairings_for_elo,
    }

def _refresh_state_ratings(state: dict[str, Any]) -> None:
    ratings_before = dict(state["ratings"])
    state["ratings"].update(compute_tournament_ratings(list(state["ratings"].keys()), state["elo_pairings"]))
    labels = list(state["ratings"].keys())
    delta = max((abs(state["ratings"][label] - ratings_before.get(label, state["ratings"][label])) for label in labels), default=0.0)
    state["recent_rating_deltas"].append(delta)


def _finalize_pairing_ratings(pairing: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    compact = dict(pairing)
    compact.pop("pending_elo_pairings", None)
    affected = list(compact.get("labels", []))
    compact["ratings_after"] = {label: state["ratings"][label] for label in affected}
    return compact


def _run_stateful_tournament(
    *,
    mode: str,
    agents: list[str],
    labels: list[str],
    players: int,
    fill: str | None,
    deterministic: bool,
    device: str,
    env_seed: int,
    rounds: int,
    pairing_threshold: int,
    games_per_matchup: int,
    duel_draw_margin: int,
    batch_matchups: int,
    matchup_execution: str,
    convergence_min_matchups: int,
    convergence_rd_threshold: float,
    convergence_rating_delta: float,
    convergence_wilson_width: float,
    cache_path: Path,
    results_dir: Path,
    quiet: bool = False,
    time_only: bool = False,
) -> None:
    tournament_id = _compute_tournament_id(
        mode=mode,
        agents=agents,
        players=players,
        fill=fill,
        deterministic=deterministic,
        env_seed=env_seed,
        games_per_matchup=games_per_matchup,
        duel_draw_margin=duel_draw_margin,
        rounds=rounds,
        pairing_threshold=pairing_threshold,
    )
    _cleanup_orphaned_temp_files(cache_path)
    cache_data = load_mode_state(cache_path)
    tournaments = cache_data["tournaments"]
    matched_id, state = _find_existing_tournament_state(
        tournaments,
        tournament_id=tournament_id,
        mode=mode,
        agents=agents,
        players=players,
        fill=fill,
        policy_mode="deterministic" if deterministic else "stochastic",
        env_seed=env_seed,
        games_per_matchup=games_per_matchup,
        duel_draw_margin=duel_draw_margin,
        rounds=rounds,
        pairing_threshold=pairing_threshold,
    )
    resumed_existing = state is not None
    loaded_needs_compaction = False
    if state is None:
        state = {
            "mode": mode,
            "tournament_id": tournament_id,
            "agents": agents,
            "players": players,
            "fill": fill,
            "policy_mode": "deterministic" if deterministic else "stochastic",
            "env_seed": int(env_seed),
            "games_per_matchup": int(games_per_matchup),
            "duel_draw_margin": int(duel_draw_margin),
            "rounds": int(rounds),
            "pairing_threshold": int(pairing_threshold),
            "labels": labels,
            "ratings": {label: 1500.0 for label in labels},
            "glicko": _create_initial_glicko_state(labels),
            "elo_pairings": [],
            "matchup_history": [],
            "round_summaries": [],
            "seed_ledger": [],
            "pair_stats": defaultdict(lambda: {"matchups": 0, "wins": 0.0, "draws": 0.0}),
            "board_stats": defaultdict(lambda: {"matchups": 0}),
            "rematch_pairs": set(),
            "scorecard": {label: {"score": 0.0, "matchups": 0} for label in labels},
            "recent_rating_deltas": [],
            "completed_rounds": 0,
            "completed_matchups": 0,
            "active_round": None,
        }
    else:
        compact_loaded_state = _compact_tournament_state(state)
        loaded_needs_compaction = _stable_json_dumps(state) != _stable_json_dumps(compact_loaded_state)
        state = compact_loaded_state
        restored_pair_stats = defaultdict(lambda: {"matchups": 0, "wins": 0.0, "draws": 0.0})
        for key, value in state.get("pair_stats", {}).items():
            restored_pair_stats[key] = value
        state["pair_stats"] = restored_pair_stats
        restored_board_stats = defaultdict(lambda: {"matchups": 0})
        for key, value in state.get("board_stats", {}).items():
            restored_board_stats[key] = value
        state["board_stats"] = restored_board_stats
        state["rematch_pairs"] = {tuple(item) for item in state.get("rematch_pairs", [])}
        state["active_round"] = state.get("active_round")
        state["tournament_id"] = tournament_id
        state["players"] = players
        state["fill"] = fill
        state["policy_mode"] = "deterministic" if deterministic else "stochastic"
        state["env_seed"] = int(env_seed)
        state["games_per_matchup"] = int(games_per_matchup)
        state.pop("draw_margin", None)
        state["duel_draw_margin"] = int(duel_draw_margin)
        state["rounds"] = int(rounds)
        state["pairing_threshold"] = int(pairing_threshold)
        state["glicko"] = _sanitize_glicko_state(state.get("glicko", {}), state.get("ratings", {}))
        _rebuild_four_player_repeat_stats_from_history(state)
    if resumed_existing:
        if not time_only:
            print(
                f"Loaded existing tournament state: completed_rounds={state['completed_rounds']} "
                f"completed_matchups={state['completed_matchups']}"
            )
        if matched_id is not None and matched_id != tournament_id:
            print(f"Migrating legacy tournament state id {matched_id} -> {tournament_id}")
            tournaments.pop(matched_id, None)
        if loaded_needs_compaction:
            print("Compacting loaded tournament cache state.")
            _persist_state_snapshot(
                tournaments=tournaments,
                cache_data=cache_data,
                cache_path=cache_path,
                tournament_id=tournament_id,
                state=state,
            )
    else:
        if not time_only:
            print("Starting new tournament state.")
    label_to_spec = {label: spec for label, spec in zip(labels, agents, strict=False)}
    base_rng = random.Random(_hash_seed("schedule", env_seed, tournament_id))
    competitor_cache: dict[tuple[str, bool, str], Any] = {}

    while True:
        round_index = int(state["completed_rounds"])
        if mode == "ranked_rounds" and round_index >= rounds:
            break
        if mode == "adaptive_random" and int(state["completed_matchups"]) >= pairing_threshold:
            break
        if mode == "adaptive_random":
            metrics = _compute_convergence(
                state,
                rd_threshold=convergence_rd_threshold,
                rating_delta_threshold=convergence_rating_delta,
                wilson_width_threshold=convergence_wilson_width,
                min_matchups=convergence_min_matchups,
            )
            if metrics["converged"]:
                break
        active_round = state.get("active_round")
        if isinstance(active_round, dict) and int(active_round.get("round_index", -1)) == round_index:
            if not time_only:
                print(
                    f"Resuming in-progress round {round_index + 1}: "
                    f"{active_round.get('next_plan_index', 0)}/{len(active_round.get('plans', []))} matchups complete"
                )
            bye = active_round.get("bye")
            plans = [MatchupPlan.from_payload(payload) for payload in active_round.get("plans", [])]
            if not quiet and not time_only:
                _print_round_preview(round_index + 1, [list(plan.agents) for plan in plans], bye)
            round_summary = {
                "round_index": round_index,
                "bye": bye,
                "pairings": list(active_round.get("pairings", [])),
                "started_at": active_round.get("started_at", datetime.now(UTC).isoformat()),
            }
            next_plan_index = int(active_round.get("next_plan_index", 0))
        else:
            round_rng = random.Random(_hash_seed("round", env_seed, tournament_id, round_index, base_rng.getrandbits(64)))
            if mode == "ranked_rounds":
                pairing_specs, bye = _build_ranked_round_pairings(
                    round_index=round_index,
                    labels=labels,
                    label_to_spec=label_to_spec,
                    state=state,
                    players=players,
                    rnd=round_rng,
                )
            else:
                remaining = pairing_threshold - int(state["completed_matchups"])
                pairing_specs = _build_adaptive_pairings(
                    labels=labels,
                    label_to_spec=label_to_spec,
                    state=state,
                    players=players,
                    threshold_remaining=min(batch_matchups, remaining),
                    rnd=round_rng,
                )
                bye = None
            if not pairing_specs:
                break
            if not quiet and not time_only:
                _print_round_preview(round_index + 1, pairing_specs, bye)
            round_seed_base = _hash_seed("round-exec", env_seed, tournament_id, round_index) % 1_000_000_000
            plans = []
            for matchup_offset, specs in enumerate(pairing_specs):
                matchup_labels = [label_for_spec(spec) for spec in specs]
                seed_start = round_seed_base + matchup_offset * games_per_matchup
                plans.append(
                    MatchupPlan(
                        matchup_id=f"{tournament_id}-r{round_index:03d}-m{matchup_offset:03d}",
                        agents=specs,
                        labels=matchup_labels,
                        round_index=round_index,
                        game_seed_start=seed_start,
                        kind=mode,
                    )
                )
            round_summary = {
                "round_index": round_index,
                "bye": bye,
                "pairings": [],
                "started_at": datetime.now(UTC).isoformat(),
            }
            next_plan_index = 0
            state["active_round"] = {
                "round_index": round_index,
                "bye": bye,
                "plans": [plan.to_payload() for plan in plans],
                "next_plan_index": 0,
                "pairings": [],
                "started_at": round_summary["started_at"],
            }
            _persist_state_snapshot(
                tournaments=tournaments,
                cache_data=cache_data,
                cache_path=cache_path,
                tournament_id=tournament_id,
                state=state,
            )

        for chunk_start in range(next_plan_index, len(plans), batch_matchups):
            chunk_plans = plans[chunk_start : chunk_start + batch_matchups]
            executed = _run_matchups(
                chunk_plans,
                games_per_matchup=games_per_matchup,
                players=players,
                fill=fill,
                deterministic=deterministic,
                device=device,
                batch_matchups=len(chunk_plans),
                matchup_execution=matchup_execution,
                competitor_cache=competitor_cache,
            )
            pending_applied: list[dict[str, Any]] = []
            for result in executed:
                applied = _apply_matchup_result(
                    state=state,
                    matchup_result=result,
                    duel_draw_margin=duel_draw_margin,
                    players=players,
                )
                pending_applied.append(applied)
                state["completed_matchups"] += 1
            if pending_applied:
                _refresh_state_ratings(state)
            for applied in pending_applied:
                applied = _finalize_pairing_ratings(applied, state)
                round_summary["pairings"].append(applied)
                state["matchup_history"].append(applied)
                state["seed_ledger"].append(
                    {
                        "matchup_id": applied["matchup_id"],
                        "round_index": round_index,
                        "labels": applied["labels"],
                        "game_seeds": applied["game_seeds"],
                    }
                )
            state["active_round"] = {
                "round_index": round_index,
                "bye": bye,
                "plans": [plan.to_payload() for plan in plans],
                "next_plan_index": chunk_start + len(chunk_plans),
                "pairings": list(round_summary["pairings"]),
                "started_at": round_summary["started_at"],
            }
            _persist_state_snapshot(
                tournaments=tournaments,
                cache_data=cache_data,
                cache_path=cache_path,
                tournament_id=tournament_id,
                state=state,
            )
        metrics = _compute_convergence(
            state,
            rd_threshold=convergence_rd_threshold,
            rating_delta_threshold=convergence_rating_delta,
            wilson_width_threshold=convergence_wilson_width,
            min_matchups=convergence_min_matchups,
        )
        round_summary["convergence"] = metrics
        round_summary["standings"] = _summarize_state(labels, state, mode=mode)
        round_summary["finished_at"] = datetime.now(UTC).isoformat()
        started_at_dt = datetime.fromisoformat(round_summary["started_at"])
        finished_at_dt = datetime.fromisoformat(round_summary["finished_at"])
        round_summary["elapsed_seconds"] = max(0.0, (finished_at_dt - started_at_dt).total_seconds())
        state["round_summaries"].append(round_summary)
        state["completed_rounds"] = round_index + 1
        state["active_round"] = None
        _persist_state_snapshot(
            tournaments=tournaments,
            cache_data=cache_data,
            cache_path=cache_path,
            tournament_id=tournament_id,
            state=state,
        )
        _append_round_file(results_dir, tournament_id, round_summary)
        print(f"\nROUND {round_index + 1} [{mode}]")
        if not time_only and bye is not None:
            print(f"bye: {bye}")
        print(f"elapsed_seconds={round_summary['elapsed_seconds']:.2f}")
        if time_only:
            if mode == "adaptive_random" and metrics["converged"]:
                break
            continue
        for pairing in round_summary["pairings"]:
            labels_text = " vs ".join(pairing["labels"])
            if players == 2:
                dec = pairing["decisive"]
                print(f"{labels_text:<40} -> {dec['wins_left']}-{dec['wins_right']} ties={dec['ties']} outcome={dec['outcome']}")
            else:
                dec = pairing["decisive"]
                if len(dec.get("winner_labels", [dec["winner_label"]])) == 1:
                    print(
                        f"{labels_text:<60} -> winner={dec['winner_label']} "
                        f"wins={dec['winner_counts'][dec['winner_label']]} pts=4"
                    )
                else:
                    shared = ",".join(dec["winner_labels"])
                    print(
                        f"{labels_text:<60} -> shared={shared} "
                        f"wins={dec['winner_counts'][dec['winner_labels'][0]]} pts=1 each"
                    )
        if not quiet:
            print("\n" + "=" * 96)
            print(f"LIVE TABLE AFTER ROUND {round_index + 1}")
            print("=" * 96)
            for line in _build_live_round_table(labels, state, round_summary, mode=mode):
                print(line)

            preview_round_index = int(state["completed_rounds"])
            should_preview = True
            if mode == "ranked_rounds" and preview_round_index >= rounds:
                should_preview = False
            if mode == "adaptive_random" and int(state["completed_matchups"]) >= pairing_threshold:
                should_preview = False
            if should_preview:
                preview_rng = random.Random(_hash_seed("round", env_seed, tournament_id, preview_round_index, base_rng.getrandbits(64)))
                if mode == "ranked_rounds":
                    preview_specs, preview_bye = _build_ranked_round_pairings(
                        round_index=preview_round_index,
                        labels=labels,
                        label_to_spec=label_to_spec,
                        state=state,
                        players=players,
                        rnd=preview_rng,
                    )
                else:
                    remaining = pairing_threshold - int(state["completed_matchups"])
                    preview_specs = _build_adaptive_pairings(
                        labels=labels,
                        label_to_spec=label_to_spec,
                        state=state,
                        players=players,
                        threshold_remaining=min(batch_matchups, remaining),
                        rnd=preview_rng,
                    )
                    preview_bye = None
                if preview_specs or preview_bye is not None:
                    print("\n" + "=" * 96)
                    print(f"NEXT ROUND PREVIEW ({preview_round_index + 1})")
                    print("=" * 96)
                    if preview_bye is not None:
                        print(f"bye: {preview_bye}")
                    for specs in preview_specs:
                        print(_format_pairing_preview(specs))
        if mode == "adaptive_random" and metrics["converged"]:
            break

    if not time_only:
        print("\n" + "=" * 96)
        print(f"TOURNAMENT STANDINGS [{mode}]")
        print("=" * 96)
        for line in _summarize_state(labels, state, mode=mode):
            print(line)
    round_table_lines = _build_round_pairing_table(labels, state, mode=mode)
    round_table_path = _write_round_pairing_table(results_dir, tournament_id, round_table_lines)
    if not quiet and not time_only:
        print("\n" + "=" * 96)
        print("PAIRWISE RESULTS BY ROUND")
        print("=" * 96)
        for line in round_table_lines:
            print(line)
    if not time_only:
        print(f"results_dir={results_dir / tournament_id}")
        print(f"round_table={round_table_path}")
        print(f"tournament_cache={cache_path}")


def _run_round_robin(
    *,
    agents: list[str],
    labels: list[str],
    fingerprints: list[dict[str, str]],
    n: int,
    players: int,
    fill: str | None,
    policy_mode: str,
    deterministic: bool,
    seed: int,
    device: str,
    parallel_envs: int,
    stale_cutoff: datetime | None,
    refresh_all: bool,
) -> None:
    cache_path = _DEFAULT_CACHE_PATH
    cache_data = load_tournament_cache(cache_path)
    cache_entries: dict[str, Any] = cache_data["entries"]
    now = datetime.now(UTC).isoformat()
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
        entry = None if refresh_all else cache_entries.get(cache_key)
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
            f"{labels[i]:<14} vs {labels[j]:<14} [{source}] "
            f"-> {wins_a}-{wins_b} (ties {ties})  avg_steps={stats['avg_steps']:5.1f}"
        )
    ratings = compute_tournament_ratings(labels, rating_pairings)
    print("\n" + "=" * 110)
    print("TOURNAMENT STANDINGS")
    print("=" * 110)
    print(f"{'#':>2}  {'agent':<20}  {'W-T-L':>9}  {'win%':>5}  {'elo':>7}")
    ranked = sorted(labels, key=lambda label: (-ratings[label], -wins_total[label], label))
    for place, label in enumerate(ranked, start=1):
        games = games_total[label]
        win_rate = wins_total[label] / games * 100.0 if games else 0.0
        losses = games - wins_total[label] - ties_total[label]
        wtl = f"{wins_total[label]}-{ties_total[label]}-{losses}"
        print(f"{place:>2}  {label:<20}  {wtl:>9}  {win_rate:5.1f}  {ratings[label]:7.1f}")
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


def _pick(config: dict[str, Any], args: argparse.Namespace, name: str) -> Any:
    cli_val = getattr(args, name)
    if cli_val is not None:
        return cli_val
    if name in config:
        return config[name]
    return _DEFAULTS[name]


def main() -> None:
    parser = argparse.ArgumentParser(description="Orbit Wars tournament runner")
    parser.add_argument("agents", nargs="*", help="Competitor specs: rule-based key, .zip/.pt, .onnx, or .py")
    parser.add_argument("--config", type=str, default=None, help="Path to a JSON config (resolved against cwd, then test_agents_v1/)")
    parser.add_argument("--mode", choices=_MODE_CHOICES, default=None)
    parser.add_argument("--n", type=int, default=None, help="Games per pairing for round_robin")
    parser.add_argument("--players", default=None, choices=_PLAYERS_CHOICES)
    parser.add_argument("--fill", choices=_FILL_CHOICES, default=None)
    parser.add_argument("--seed", type=int, default=None, help="Legacy round_robin seed base")
    parser.add_argument("--env-seed", type=int, default=None, help="Deterministic tournament seed for adaptive/random modes")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--parallel-envs", type=int, default=None, help="Number of Rust envs to batch in parallel per pairing")
    parser.add_argument("--policy-mode", choices=POLICY_MODE_CHOICES, default=None)
    parser.add_argument("--refresh-all", action="store_true", help="Recompute all results: round_robin cache or stateful tournament state")
    parser.add_argument("--quiet", "-q", action="store_true", help="Concise output: only timing, outcomes, and final standings")
    parser.add_argument("--time-only", action="store_true", help="Minimal output: only round number and elapsed time")
    parser.add_argument("--stale-time", type=str, default=None, help="Recompute round_robin cache entries older than this duration or before a cutoff")
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--pairing-threshold", type=int, default=None)
    parser.add_argument("--games-per-matchup", type=int, default=None)
    parser.add_argument("--duel-draw-margin", type=int, default=None, help="2-player only: max decisive win-count margin to score as a draw")
    parser.add_argument("--draw-margin", type=int, default=None, dest="legacy_draw_margin", help=argparse.SUPPRESS)
    parser.add_argument("--batch-matchups", type=int, default=None)
    parser.add_argument("--matchup-execution", choices=_MATCHUP_EXECUTION_CHOICES, default=None)
    parser.add_argument("--convergence-min-matchups", type=int, default=None)
    parser.add_argument("--convergence-rd-threshold", type=float, default=None)
    parser.add_argument("--convergence-rating-delta", type=float, default=None)
    parser.add_argument("--convergence-wilson-width", type=float, default=None)
    parser.add_argument("--tournament-cache-path", type=str, default=None)
    parser.add_argument("--results-dir", type=str, default=None)
    args = parser.parse_args()
    if args.legacy_draw_margin is not None:
        if args.duel_draw_margin is not None and args.duel_draw_margin != args.legacy_draw_margin:
            parser.error("Cannot set both --draw-margin and --duel-draw-margin to different values.")
        args.duel_draw_margin = args.legacy_draw_margin

    config: dict[str, Any] = {}
    if args.config is not None:
        config = _load_config(_resolve_config_path(args.config))
    agents: list[str] = list(args.agents) if args.agents else list(config.get("agents", []))
    if len(agents) < 2:
        parser.error("Need at least two competitors (provide on CLI or via --config).")

    mode = _pick(config, args, "mode")
    n = int(_pick(config, args, "n"))
    players_arg = _pick(config, args, "players")
    fill_arg = _pick(config, args, "fill")
    seed = int(_pick(config, args, "seed"))
    env_seed = int(_pick(config, args, "env_seed"))
    device = resolve_device(str(_pick(config, args, "device")))
    parallel_envs = int(_pick(config, args, "parallel_envs"))
    policy_mode = _pick(config, args, "policy_mode")
    stale_time = _pick(config, args, "stale_time")
    rounds = int(_pick(config, args, "rounds"))
    pairing_threshold = int(_pick(config, args, "pairing_threshold"))
    games_per_matchup = int(_pick(config, args, "games_per_matchup"))
    duel_draw_margin = int(_pick(config, args, "duel_draw_margin"))
    batch_matchups = int(_pick(config, args, "batch_matchups"))
    matchup_execution = str(_pick(config, args, "matchup_execution"))
    convergence_min_matchups = int(_pick(config, args, "convergence_min_matchups"))
    convergence_rd_threshold = float(_pick(config, args, "convergence_rd_threshold"))
    convergence_rating_delta = float(_pick(config, args, "convergence_rating_delta"))
    convergence_wilson_width = float(_pick(config, args, "convergence_wilson_width"))
    tournament_cache_raw = _pick(config, args, "tournament_cache_path")
    results_dir_raw = _pick(config, args, "results_dir")

    if players_arg not in _PLAYERS_CHOICES:
        parser.error(f"Invalid players value: {players_arg!r} (choose from {_PLAYERS_CHOICES})")
    if fill_arg is not None and fill_arg not in _FILL_CHOICES:
        parser.error(f"Invalid fill value: {fill_arg!r} (choose from {_FILL_CHOICES})")
    if policy_mode is not None and policy_mode not in POLICY_MODE_CHOICES:
        parser.error(f"Invalid policy_mode: {policy_mode!r} (choose from {list(POLICY_MODE_CHOICES)})")
    if mode not in _MODE_CHOICES:
        parser.error(f"Invalid mode: {mode!r} (choose from {_MODE_CHOICES})")
    if matchup_execution not in _MATCHUP_EXECUTION_CHOICES:
        parser.error(
            f"Invalid matchup_execution: {matchup_execution!r} "
            f"(choose from {_MATCHUP_EXECUTION_CHOICES})"
        )

    requested_players = players_arg if players_arg == "auto" else int(players_arg)
    players = resolve_players(agents, requested_players)
    fill = resolve_fill(players, fill_arg, agents, auto_from_players=players_arg == "auto")
    policy_mode = resolve_policy_mode(agents, policy_mode)
    deterministic = policy_mode_to_deterministic(policy_mode)
    labels = [label_for_spec(agent) for agent in agents]
    fingerprints = [fingerprint_agent(agent) for agent in agents]

    if mode == "round_robin" and players == 4 and fill is None:
        parser.error("Round-robin pairwise 4-player tournaments require --fill random or --fill self.")
    if mode != "round_robin" and players == 4 and len(set(labels)) < 4:
        parser.error("Adaptive/randomized 4-player tournaments require at least four distinct agents.")
    if mode != "round_robin" and fill is not None:
        parser.error("Adaptive tournament modes use distinct competitors per board, so --fill is not supported there.")

    now_dt = datetime.now(UTC)
    try:
        stale_cutoff, stale_label = (None, "off") if stale_time is None else resolve_stale_cutoff(stale_time, now=now_dt)
    except ValueError as exc:
        parser.error(f"Invalid stale time {stale_time!r}: {exc}")

    if not args.time_only:
        print(
            f"Resolved evaluation config: mode={mode} players={players} fill={fill or 'none'} "
            f"policy_mode={policy_mode} device={device} parallel_envs={parallel_envs} "
            f"stale_time={stale_label}"
        )

    if mode == "round_robin":
        _run_round_robin(
            agents=agents,
            labels=labels,
            fingerprints=fingerprints,
            n=n,
            players=players,
            fill=fill,
            policy_mode=policy_mode,
            deterministic=deterministic,
            seed=seed,
            device=device,
            parallel_envs=parallel_envs,
            stale_cutoff=stale_cutoff,
            refresh_all=args.refresh_all,
        )
        return

    tournament_cache_path = Path(tournament_cache_raw) if tournament_cache_raw else _DEFAULT_TOURNAMENT_CACHE_PATH
    results_dir = Path(results_dir_raw) if results_dir_raw else _DEFAULT_RESULTS_DIR
    tournament_id = _compute_tournament_id(
        mode=mode,
        agents=agents,
        players=players,
        fill=None,
        deterministic=deterministic,
        env_seed=env_seed,
        games_per_matchup=games_per_matchup,
        duel_draw_margin=duel_draw_margin,
        rounds=rounds,
        pairing_threshold=pairing_threshold,
    )
    if args.refresh_all and tournament_cache_path.exists():
        cache_data = load_mode_state(tournament_cache_path)
        tournaments = cache_data["tournaments"]
        removed = tournaments.pop(tournament_id, None)
        for tid in list(tournaments):
            state = tournaments[tid]
            if isinstance(state, dict) and _state_matches_request(
                state,
                mode=mode,
                agents=agents,
                players=players,
                fill=None,
                policy_mode=policy_mode,
                env_seed=env_seed,
                games_per_matchup=games_per_matchup,
                duel_draw_margin=duel_draw_margin,
                rounds=rounds,
                pairing_threshold=pairing_threshold,
            ):
                removed = tournaments.pop(tid, None)
        if removed is not None:
            save_mode_state(tournament_cache_path, cache_data)
            if not args.time_only:
                print(f"--refresh-all: cleared cached state for tournament {tournament_id}")
        else:
            if not args.time_only:
                print(f"--refresh-all: no cached state found for tournament {tournament_id}")
    tournament_dir = results_dir / tournament_id
    tournament_dir.mkdir(parents=True, exist_ok=True)
    log_path = tournament_dir / "console.log"
    original_stdout = sys.stdout
    log_handle = log_path.open("a", encoding="utf-8", buffering=1)
    sys.stdout = _TeeWriter(original_stdout, log_handle)
    try:
        if not args.time_only:
            print(
                f"Stateful tournament config: env_seed={env_seed} games_per_matchup={games_per_matchup} "
                f"duel_draw_margin={duel_draw_margin} batch_matchups={batch_matchups} "
                f"matchup_execution={matchup_execution} "
                f"pairing_threshold={pairing_threshold} rounds={rounds}"
            )
            print(f"log_file={log_path}")
        _run_stateful_tournament(
            mode=mode,
            agents=agents,
            labels=labels,
            players=players,
            fill=None,
            deterministic=deterministic,
            device=device,
            env_seed=env_seed,
            rounds=rounds,
            pairing_threshold=pairing_threshold,
            games_per_matchup=games_per_matchup,
            duel_draw_margin=duel_draw_margin,
            batch_matchups=batch_matchups,
            matchup_execution=matchup_execution,
            convergence_min_matchups=convergence_min_matchups,
            convergence_rd_threshold=convergence_rd_threshold,
            convergence_rating_delta=convergence_rating_delta,
            convergence_wilson_width=convergence_wilson_width,
            cache_path=tournament_cache_path,
            results_dir=results_dir,
            quiet=args.quiet,
            time_only=args.time_only,
        )
    finally:
        sys.stdout = original_stdout
        log_handle.close()


if __name__ == "__main__":
    main()
