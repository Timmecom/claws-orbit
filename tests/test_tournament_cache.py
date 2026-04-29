from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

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
