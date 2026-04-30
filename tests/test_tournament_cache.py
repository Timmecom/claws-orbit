from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from datetime import UTC, datetime, timedelta

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
ARENA_CORE_PATH = REPO_ROOT / "test_agents_v1" / "arena_core.py"
TOURNAMENT_PATH = REPO_ROOT / "test_agents_v1" / "tournament.py"


def _load_arena_core_module() -> ModuleType:
    bootstrap = ModuleType("orbit_wars_rs_bootstrap")
    bootstrap.ensure_orbit_wars_rs = lambda: SimpleNamespace()
    sys.modules["orbit_wars_rs_bootstrap"] = bootstrap

    orbit_env = ModuleType("orbit_env")
    orbit_env.ACTION_CHANNELS = 1
    orbit_env.MAX_PLANETS = 1
    orbit_env.OBS_DIM = 1
    orbit_env.RULE_BASED_OPPONENTS = {"starter": lambda obs: obs, "random": lambda obs: obs}
    orbit_env.ONNXOpponent = lambda spec, deterministic=True: ("onnx", spec, deterministic)
    orbit_env.SB3Opponent = lambda spec, device="cpu", deterministic=True: ("sb3", spec, device, deterministic)
    orbit_env.action_legality_stats = lambda obs, actions: {
        "launch_rate": 0.0,
        "legal_launch_rate": 0.0,
        "self_target_rate": 0.0,
        "invalid_target_rate": 0.0,
        "compiled_launches_per_step": 0.0,
    }
    sys.modules["orbit_env"] = orbit_env

    spec = importlib.util.spec_from_file_location("arena_core_testable", ARENA_CORE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_tournament_module(arena_core_module: ModuleType) -> ModuleType:
    sys.modules["arena_core"] = arena_core_module
    spec = importlib.util.spec_from_file_location("tournament_testable", TOURNAMENT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_stats(left_spec: str, right_spec: str) -> dict[str, float]:
    left = Path(left_spec).stem
    right = Path(right_spec).stem
    wins_a = (len(left) + len(right)) % 5 + 1
    wins_b = (len(left) * len(right)) % 3
    ties = 1
    games = wins_a + wins_b + ties
    return {
        "games": games,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "avg_steps": 10.0 + games,
        "avg_ships_a": 20.0 + wins_a,
        "avg_ships_b": 20.0 + wins_b,
        "avg_planets_a": 3.0 + wins_a,
        "avg_planets_b": 3.0 + wins_b,
        "survival_a": 0.5,
        "survival_b": 0.25,
    }


def test_fingerprint_agent_changes_when_file_contents_change(tmp_path: Path) -> None:
    arena_core = _load_arena_core_module()
    tournament = _load_tournament_module(arena_core)

    agent = tmp_path / "agent.py"
    agent.write_text("print('one')\n", encoding="utf-8")
    before = tournament.fingerprint_agent(str(agent))

    agent.write_text("print('two')\n", encoding="utf-8")
    after = tournament.fingerprint_agent(str(agent))

    assert before["path"] == after["path"]
    assert before["sha256"] != after["sha256"]


def test_parse_stale_time_supports_units() -> None:
    arena_core = _load_arena_core_module()
    tournament = _load_tournament_module(arena_core)

    assert tournament.parse_stale_time("90") == timedelta(seconds=90)
    assert tournament.parse_stale_time("15m") == timedelta(minutes=15)
    assert tournament.parse_stale_time("12h") == timedelta(hours=12)
    assert tournament.parse_stale_time("7d") == timedelta(days=7)


def test_resolve_stale_cutoff_supports_today_wall_clock_time() -> None:
    arena_core = _load_arena_core_module()
    tournament = _load_tournament_module(arena_core)

    now = datetime(2026, 4, 30, 20, 15, tzinfo=UTC)
    cutoff, label = tournament.resolve_stale_cutoff("7:00pm", now=now)

    assert cutoff.tzinfo == UTC
    assert cutoff.date().isoformat() == "2026-04-30"
    assert cutoff.hour == 18
    assert cutoff.minute == 0
    assert "7:00pm" in label


def test_resolve_stale_cutoff_supports_yesterday_wall_clock_time() -> None:
    arena_core = _load_arena_core_module()
    tournament = _load_tournament_module(arena_core)

    now = datetime(2026, 4, 30, 20, 15, tzinfo=UTC)
    cutoff, label = tournament.resolve_stale_cutoff("yesterday 7:00pm", now=now)

    assert cutoff.tzinfo == UTC
    assert cutoff.date().isoformat() == "2026-04-29"
    assert cutoff.hour == 18
    assert cutoff.minute == 0
    assert "yesterday 7:00pm" in label


def test_resolve_stale_cutoff_supports_explicit_date_and_time() -> None:
    arena_core = _load_arena_core_module()
    tournament = _load_tournament_module(arena_core)

    now = datetime(2026, 4, 30, 20, 15, tzinfo=UTC)
    cutoff, label = tournament.resolve_stale_cutoff("2026-04-29 19:00", now=now)

    assert cutoff.tzinfo == UTC
    assert cutoff.date().isoformat() == "2026-04-29"
    assert cutoff.hour == 18
    assert cutoff.minute == 0
    assert "2026-04-29 19:00" in label


def test_tournament_cache_reuses_pairs_and_respects_invalidations(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    arena_core = _load_arena_core_module()
    tournament = _load_tournament_module(arena_core)

    tournament._DEFAULT_CACHE_PATH = tmp_path / "tournament_cache.json"

    calls: list[tuple[str, str]] = []

    def fake_run_series(*, agent_specs, games, players, fill, deterministic, device, seed_base, parallel_envs):
        calls.append((agent_specs[0], agent_specs[1]))
        return [{"pair": tuple(agent_specs)}]

    def fake_summarize_pairing_stats(results):
        left_spec, right_spec = results[0]["pair"]
        return _make_stats(left_spec, right_spec)

    monkeypatch.setattr(tournament, "run_series", fake_run_series)
    monkeypatch.setattr(tournament, "summarize_pairing_stats", fake_summarize_pairing_stats)

    agent_a = tmp_path / "agent_a.py"
    agent_b = tmp_path / "agent_b.py"
    agent_c = tmp_path / "agent_c.py"
    for path, body in (
        (agent_a, "A = 1\n"),
        (agent_b, "B = 1\n"),
        (agent_c, "C = 1\n"),
    ):
        path.write_text(body, encoding="utf-8")

    base_args = [
        "tournament.py",
        str(agent_a),
        str(agent_b),
        str(agent_c),
        "--players",
        "2",
        "--policy-mode",
        "deterministic",
        "--n",
        "5",
    ]

    monkeypatch.setattr(sys, "argv", base_args)
    tournament.main()
    assert len(calls) == 3

    monkeypatch.setattr(sys, "argv", base_args)
    tournament.main()
    assert len(calls) == 3

    agent_c.write_text("C = 2\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", base_args)
    tournament.main()
    assert len(calls) == 5

    monkeypatch.setattr(sys, "argv", [*base_args[:-1], "7"])
    tournament.main()
    assert len(calls) == 8

    monkeypatch.setattr(sys, "argv", [*base_args, "--refresh-all"])
    tournament.main()
    assert len(calls) == 11

    cache_payload = json.loads(tournament._DEFAULT_CACHE_PATH.read_text(encoding="utf-8"))
    assert cache_payload["schema_version"] == 2
    assert len(cache_payload["entries"]) >= 6


def test_stale_time_recomputes_only_expired_pairings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    arena_core = _load_arena_core_module()
    tournament = _load_tournament_module(arena_core)
    tournament._DEFAULT_CACHE_PATH = tmp_path / "tournament_cache.json"

    calls: list[tuple[str, str]] = []

    def fake_run_series(*, agent_specs, games, players, fill, deterministic, device, seed_base, parallel_envs):
        calls.append((Path(agent_specs[0]).stem, Path(agent_specs[1]).stem))
        return [{"pair": tuple(agent_specs)}]

    def fake_summarize_pairing_stats(results):
        left_spec, right_spec = results[0]["pair"]
        return _make_stats(left_spec, right_spec)

    monkeypatch.setattr(tournament, "run_series", fake_run_series)
    monkeypatch.setattr(tournament, "summarize_pairing_stats", fake_summarize_pairing_stats)

    agent_a = tmp_path / "agent_a.py"
    agent_b = tmp_path / "agent_b.py"
    agent_c = tmp_path / "agent_c.py"
    for path, body in (
        (agent_a, "A = 1\n"),
        (agent_b, "B = 1\n"),
        (agent_c, "C = 1\n"),
    ):
        path.write_text(body, encoding="utf-8")

    old_time = (datetime.now(UTC) - timedelta(days=3)).isoformat()
    fresh_time = (datetime.now(UTC) - timedelta(hours=2)).isoformat()

    left_ab = tournament.fingerprint_agent(str(agent_a))
    right_ab = tournament.fingerprint_agent(str(agent_b))
    left_ac = tournament.fingerprint_agent(str(agent_a))
    right_ac = tournament.fingerprint_agent(str(agent_c))
    left_bc = tournament.fingerprint_agent(str(agent_b))
    right_bc = tournament.fingerprint_agent(str(agent_c))

    def make_entry(left_spec: Path, right_spec: Path, left_fp, right_fp, updated_at: str):
        return {
            "left_label": left_spec.stem,
            "right_label": right_spec.stem,
            "left_spec": str(left_spec),
            "right_spec": str(right_spec),
            "left_fingerprint": left_fp,
            "right_fingerprint": right_fp,
            "settings": {
                "n": 5,
                "players": 2,
                "fill": None,
                "policy_mode": "deterministic",
                "seed": 0,
            },
            "stats": _make_stats(str(left_spec), str(right_spec)),
            "created_at": updated_at,
            "updated_at": updated_at,
        }

    entries = {
        tournament._make_cache_key(left_ab, right_ab, n=5, players=2, fill=None, policy_mode="deterministic", seed=0):
            make_entry(agent_a, agent_b, left_ab, right_ab, old_time),
        tournament._make_cache_key(left_ac, right_ac, n=5, players=2, fill=None, policy_mode="deterministic", seed=0):
            make_entry(agent_a, agent_c, left_ac, right_ac, fresh_time),
        tournament._make_cache_key(left_bc, right_bc, n=5, players=2, fill=None, policy_mode="deterministic", seed=0):
            make_entry(agent_b, agent_c, left_bc, right_bc, old_time),
    }
    tournament._DEFAULT_CACHE_PATH.write_text(
        json.dumps({"schema_version": 2, "entries": entries}, indent=2),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tournament.py",
            str(agent_a),
            str(agent_b),
            str(agent_c),
            "--players",
            "2",
            "--policy-mode",
            "deterministic",
            "--n",
            "5",
            "--stale-time",
            "1d",
        ],
    )
    tournament.main()

    assert sorted(calls) == [("agent_a", "agent_b"), ("agent_b", "agent_c")]


def test_wall_clock_stale_time_recomputes_only_entries_before_cutoff(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    arena_core = _load_arena_core_module()
    tournament = _load_tournament_module(arena_core)
    tournament._DEFAULT_CACHE_PATH = tmp_path / "tournament_cache.json"

    calls: list[tuple[str, str]] = []

    def fake_run_series(*, agent_specs, games, players, fill, deterministic, device, seed_base, parallel_envs):
        calls.append((Path(agent_specs[0]).stem, Path(agent_specs[1]).stem))
        return [{"pair": tuple(agent_specs)}]

    def fake_summarize_pairing_stats(results):
        left_spec, right_spec = results[0]["pair"]
        return _make_stats(left_spec, right_spec)

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            base = cls(2026, 4, 30, 20, 15, tzinfo=UTC)
            return base if tz is None else base.astimezone(tz)

    monkeypatch.setattr(tournament, "run_series", fake_run_series)
    monkeypatch.setattr(tournament, "summarize_pairing_stats", fake_summarize_pairing_stats)
    monkeypatch.setattr(tournament, "datetime", FrozenDateTime)

    agent_a = tmp_path / "agent_a.py"
    agent_b = tmp_path / "agent_b.py"
    agent_c = tmp_path / "agent_c.py"
    for path, body in (
        (agent_a, "A = 1\n"),
        (agent_b, "B = 1\n"),
        (agent_c, "C = 1\n"),
    ):
        path.write_text(body, encoding="utf-8")

    before_cutoff = "2026-04-30T17:30:00+00:00"
    after_cutoff = "2026-04-30T18:30:00+00:00"

    left_ab = tournament.fingerprint_agent(str(agent_a))
    right_ab = tournament.fingerprint_agent(str(agent_b))
    left_ac = tournament.fingerprint_agent(str(agent_a))
    right_ac = tournament.fingerprint_agent(str(agent_c))
    left_bc = tournament.fingerprint_agent(str(agent_b))
    right_bc = tournament.fingerprint_agent(str(agent_c))

    def make_entry(left_spec: Path, right_spec: Path, left_fp, right_fp, updated_at: str):
        return {
            "left_label": left_spec.stem,
            "right_label": right_spec.stem,
            "left_spec": str(left_spec),
            "right_spec": str(right_spec),
            "left_fingerprint": left_fp,
            "right_fingerprint": right_fp,
            "settings": {
                "n": 5,
                "players": 2,
                "fill": None,
                "policy_mode": "deterministic",
                "seed": 0,
            },
            "stats": _make_stats(str(left_spec), str(right_spec)),
            "created_at": updated_at,
            "updated_at": updated_at,
        }

    entries = {
        tournament._make_cache_key(left_ab, right_ab, n=5, players=2, fill=None, policy_mode="deterministic", seed=0):
            make_entry(agent_a, agent_b, left_ab, right_ab, before_cutoff),
        tournament._make_cache_key(left_ac, right_ac, n=5, players=2, fill=None, policy_mode="deterministic", seed=0):
            make_entry(agent_a, agent_c, left_ac, right_ac, after_cutoff),
        tournament._make_cache_key(left_bc, right_bc, n=5, players=2, fill=None, policy_mode="deterministic", seed=0):
            make_entry(agent_b, agent_c, left_bc, right_bc, before_cutoff),
    }
    tournament._DEFAULT_CACHE_PATH.write_text(
        json.dumps({"schema_version": 2, "entries": entries}, indent=2),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tournament.py",
            str(agent_a),
            str(agent_b),
            str(agent_c),
            "--players",
            "2",
            "--policy-mode",
            "deterministic",
            "--n",
            "5",
            "--stale-time",
            "7:00pm",
        ],
    )
    tournament.main()

    assert sorted(calls) == [("agent_a", "agent_b"), ("agent_b", "agent_c")]


def test_yesterday_wall_clock_stale_time_recomputes_only_entries_before_cutoff(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    arena_core = _load_arena_core_module()
    tournament = _load_tournament_module(arena_core)
    tournament._DEFAULT_CACHE_PATH = tmp_path / "tournament_cache.json"

    calls: list[tuple[str, str]] = []

    def fake_run_series(*, agent_specs, games, players, fill, deterministic, device, seed_base, parallel_envs):
        calls.append((Path(agent_specs[0]).stem, Path(agent_specs[1]).stem))
        return [{"pair": tuple(agent_specs)}]

    def fake_summarize_pairing_stats(results):
        left_spec, right_spec = results[0]["pair"]
        return _make_stats(left_spec, right_spec)

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            base = cls(2026, 4, 30, 20, 15, tzinfo=UTC)
            return base if tz is None else base.astimezone(tz)

    monkeypatch.setattr(tournament, "run_series", fake_run_series)
    monkeypatch.setattr(tournament, "summarize_pairing_stats", fake_summarize_pairing_stats)
    monkeypatch.setattr(tournament, "datetime", FrozenDateTime)

    agent_a = tmp_path / "agent_a.py"
    agent_b = tmp_path / "agent_b.py"
    agent_c = tmp_path / "agent_c.py"
    for path, body in (
        (agent_a, "A = 1\n"),
        (agent_b, "B = 1\n"),
        (agent_c, "C = 1\n"),
    ):
        path.write_text(body, encoding="utf-8")

    before_cutoff = "2026-04-29T17:30:00+00:00"
    after_cutoff = "2026-04-29T18:30:00+00:00"

    left_ab = tournament.fingerprint_agent(str(agent_a))
    right_ab = tournament.fingerprint_agent(str(agent_b))
    left_ac = tournament.fingerprint_agent(str(agent_a))
    right_ac = tournament.fingerprint_agent(str(agent_c))
    left_bc = tournament.fingerprint_agent(str(agent_b))
    right_bc = tournament.fingerprint_agent(str(agent_c))

    def make_entry(left_spec: Path, right_spec: Path, left_fp, right_fp, updated_at: str):
        return {
            "left_label": left_spec.stem,
            "right_label": right_spec.stem,
            "left_spec": str(left_spec),
            "right_spec": str(right_spec),
            "left_fingerprint": left_fp,
            "right_fingerprint": right_fp,
            "settings": {
                "n": 5,
                "players": 2,
                "fill": None,
                "policy_mode": "deterministic",
                "seed": 0,
            },
            "stats": _make_stats(str(left_spec), str(right_spec)),
            "created_at": updated_at,
            "updated_at": updated_at,
        }

    entries = {
        tournament._make_cache_key(left_ab, right_ab, n=5, players=2, fill=None, policy_mode="deterministic", seed=0):
            make_entry(agent_a, agent_b, left_ab, right_ab, before_cutoff),
        tournament._make_cache_key(left_ac, right_ac, n=5, players=2, fill=None, policy_mode="deterministic", seed=0):
            make_entry(agent_a, agent_c, left_ac, right_ac, after_cutoff),
        tournament._make_cache_key(left_bc, right_bc, n=5, players=2, fill=None, policy_mode="deterministic", seed=0):
            make_entry(agent_b, agent_c, left_bc, right_bc, before_cutoff),
    }
    tournament._DEFAULT_CACHE_PATH.write_text(
        json.dumps({"schema_version": 2, "entries": entries}, indent=2),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tournament.py",
            str(agent_a),
            str(agent_b),
            str(agent_c),
            "--players",
            "2",
            "--policy-mode",
            "deterministic",
            "--n",
            "5",
            "--stale-time",
            "yesterday 7:00pm",
        ],
    )
    tournament.main()

    assert sorted(calls) == [("agent_a", "agent_b"), ("agent_b", "agent_c")]


def test_stale_time_can_be_loaded_from_config_json(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    arena_core = _load_arena_core_module()
    tournament = _load_tournament_module(arena_core)
    tournament._DEFAULT_CACHE_PATH = tmp_path / "tournament_cache.json"

    calls: list[tuple[str, str]] = []

    def fake_run_series(*, agent_specs, games, players, fill, deterministic, device, seed_base, parallel_envs):
        calls.append((Path(agent_specs[0]).stem, Path(agent_specs[1]).stem))
        return [{"pair": tuple(agent_specs)}]

    def fake_summarize_pairing_stats(results):
        left_spec, right_spec = results[0]["pair"]
        return _make_stats(left_spec, right_spec)

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            base = cls(2026, 4, 30, 20, 15, tzinfo=UTC)
            return base if tz is None else base.astimezone(tz)

    monkeypatch.setattr(tournament, "run_series", fake_run_series)
    monkeypatch.setattr(tournament, "summarize_pairing_stats", fake_summarize_pairing_stats)
    monkeypatch.setattr(tournament, "datetime", FrozenDateTime)

    agent_a = tmp_path / "agent_a.py"
    agent_b = tmp_path / "agent_b.py"
    agent_a.write_text("A = 1\n", encoding="utf-8")
    agent_b.write_text("B = 1\n", encoding="utf-8")

    left_fp = tournament.fingerprint_agent(str(agent_a))
    right_fp = tournament.fingerprint_agent(str(agent_b))
    cache_key = tournament._make_cache_key(left_fp, right_fp, n=5, players=2, fill=None, policy_mode="deterministic", seed=0)
    tournament._DEFAULT_CACHE_PATH.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "entries": {
                    cache_key: {
                        "left_label": agent_a.stem,
                        "right_label": agent_b.stem,
                        "left_spec": str(agent_a),
                        "right_spec": str(agent_b),
                        "left_fingerprint": left_fp,
                        "right_fingerprint": right_fp,
                        "settings": {
                            "n": 5,
                            "players": 2,
                            "fill": None,
                            "policy_mode": "deterministic",
                            "seed": 0,
                        },
                        "stats": _make_stats(str(agent_a), str(agent_b)),
                        "created_at": "2026-04-29T17:30:00+00:00",
                        "updated_at": "2026-04-29T17:30:00+00:00",
                    }
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    config_path = tmp_path / "tournament.json"
    config_path.write_text(
        json.dumps(
            {
                "agents": [str(agent_a), str(agent_b)],
                "players": "2",
                "policy_mode": "deterministic",
                "n": 5,
                "stale_time": "yesterday 7:00pm",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(sys, "argv", ["tournament.py", "--config", str(config_path)])
    tournament.main()

    assert calls == [("agent_a", "agent_b")]


def test_tournament_cache_is_shared_between_cpu_and_cuda(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    arena_core = _load_arena_core_module()
    tournament = _load_tournament_module(arena_core)
    tournament._DEFAULT_CACHE_PATH = tmp_path / "tournament_cache.json"

    calls: list[tuple[str, str, str]] = []

    def fake_run_series(*, agent_specs, games, players, fill, deterministic, device, seed_base, parallel_envs):
        calls.append((agent_specs[0], agent_specs[1], device))
        return [{"pair": tuple(agent_specs)}]

    def fake_summarize_pairing_stats(results):
        left_spec, right_spec = results[0]["pair"]
        return _make_stats(left_spec, right_spec)

    monkeypatch.setattr(tournament, "run_series", fake_run_series)
    monkeypatch.setattr(tournament, "summarize_pairing_stats", fake_summarize_pairing_stats)

    agent_a = tmp_path / "agent_a.py"
    agent_b = tmp_path / "agent_b.py"
    agent_a.write_text("A = 1\n", encoding="utf-8")
    agent_b.write_text("B = 1\n", encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        ["tournament.py", str(agent_a), str(agent_b), "--players", "2", "--policy-mode", "deterministic", "--n", "5", "--device", "cpu"],
    )
    tournament.main()
    assert len(calls) == 1


def test_v1_cpu_cache_migrates_and_is_reused_by_cuda(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    arena_core = _load_arena_core_module()
    tournament = _load_tournament_module(arena_core)
    cache_path = tmp_path / "tournament_cache.json"
    tournament._DEFAULT_CACHE_PATH = cache_path

    agent_a = tmp_path / "agent_a.py"
    agent_b = tmp_path / "agent_b.py"
    agent_a.write_text("A = 1\n", encoding="utf-8")
    agent_b.write_text("B = 1\n", encoding="utf-8")

    left_fp = tournament.fingerprint_agent(str(agent_a))
    right_fp = tournament.fingerprint_agent(str(agent_b))
    v1_key = tournament._stable_json_dumps(
        {
            "schema_version": 1,
            "left": left_fp,
            "right": right_fp,
            "settings": {
                "n": 5,
                "players": 2,
                "fill": None,
                "policy_mode": "deterministic",
                "seed": 0,
                "device": "cpu",
            },
        }
    )
    cache_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "entries": {
                    v1_key: {
                        "left_label": agent_a.stem,
                        "right_label": agent_b.stem,
                        "left_spec": str(agent_a),
                        "right_spec": str(agent_b),
                        "left_fingerprint": left_fp,
                        "right_fingerprint": right_fp,
                        "settings": {
                            "n": 5,
                            "players": 2,
                            "fill": None,
                            "policy_mode": "deterministic",
                            "seed": 0,
                            "device": "cpu",
                        },
                        "stats": _make_stats(str(agent_a), str(agent_b)),
                        "created_at": "2026-04-29T00:00:00+00:00",
                        "updated_at": "2026-04-29T00:00:00+00:00",
                    }
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    calls: list[tuple[str, str, str]] = []

    def fake_run_series(*, agent_specs, games, players, fill, deterministic, device, seed_base, parallel_envs):
        calls.append((agent_specs[0], agent_specs[1], device))
        return [{"pair": tuple(agent_specs)}]

    def fake_summarize_pairing_stats(results):
        left_spec, right_spec = results[0]["pair"]
        return _make_stats(left_spec, right_spec)

    monkeypatch.setattr(tournament, "run_series", fake_run_series)
    monkeypatch.setattr(tournament, "summarize_pairing_stats", fake_summarize_pairing_stats)
    monkeypatch.setattr(
        sys,
        "argv",
        ["tournament.py", str(agent_a), str(agent_b), "--players", "2", "--policy-mode", "deterministic", "--n", "5", "--device", "cuda"],
    )
    tournament.main()

    assert calls == []
    migrated = json.loads(cache_path.read_text(encoding="utf-8"))
    assert migrated["schema_version"] == 2
    migrated_entry = next(iter(migrated["entries"].values()))
    assert "device" not in migrated_entry["settings"]

    monkeypatch.setattr(
        sys,
        "argv",
        ["tournament.py", str(agent_a), str(agent_b), "--players", "2", "--policy-mode", "deterministic", "--n", "5", "--device", "cuda"],
    )
    tournament.main()
    assert calls == []


def test_tournament_cache_is_pair_order_independent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    arena_core = _load_arena_core_module()
    tournament = _load_tournament_module(arena_core)
    tournament._DEFAULT_CACHE_PATH = tmp_path / "tournament_cache.json"

    calls: list[tuple[str, str]] = []

    def fake_run_series(*, agent_specs, games, players, fill, deterministic, device, seed_base, parallel_envs):
        calls.append((agent_specs[0], agent_specs[1]))
        return [{"pair": tuple(agent_specs)}]

    def fake_summarize_pairing_stats(results):
        left_spec, right_spec = results[0]["pair"]
        return _make_stats(left_spec, right_spec)

    monkeypatch.setattr(tournament, "run_series", fake_run_series)
    monkeypatch.setattr(tournament, "summarize_pairing_stats", fake_summarize_pairing_stats)

    agent_a = tmp_path / "agent_a.py"
    agent_b = tmp_path / "agent_b.py"
    agent_a.write_text("A = 1\n", encoding="utf-8")
    agent_b.write_text("B = 1\n", encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        ["tournament.py", str(agent_a), str(agent_b), "--players", "2", "--policy-mode", "deterministic", "--n", "5"],
    )
    tournament.main()
    assert len(calls) == 1

    monkeypatch.setattr(
        sys,
        "argv",
        ["tournament.py", str(agent_b), str(agent_a), "--players", "2", "--policy-mode", "deterministic", "--n", "5"],
    )
    tournament.main()
    assert len(calls) == 1


def test_regularized_ratings_are_finite_repeatable_and_order_independent() -> None:
    arena_core = _load_arena_core_module()

    pairings = [
        {"left_label": "A", "right_label": "B", "wins_left": 500, "wins_right": 0, "ties": 0, "games": 500},
        {"left_label": "A", "right_label": "C", "wins_left": 500, "wins_right": 0, "ties": 0, "games": 500},
        {"left_label": "B", "right_label": "C", "wins_left": 500, "wins_right": 0, "ties": 0, "games": 500},
    ]

    first = arena_core.fit_regularized_elo_ratings(["A", "B", "C"], pairings)
    second = arena_core.fit_regularized_elo_ratings(["A", "B", "C"], list(reversed(pairings)))
    third = arena_core.fit_regularized_elo_ratings(["A", "B", "C"], pairings)

    for ratings in (first, second, third):
        assert set(ratings) == {"A", "B", "C"}
        assert all(abs(value) < 1e6 for value in ratings.values())

    assert first["A"] > first["B"] > first["C"]
    assert second == pytest.approx(first)
    assert third == pytest.approx(first)
