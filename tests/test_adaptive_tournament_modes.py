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

    spec = importlib.util.spec_from_file_location("arena_core_modes_testable", ARENA_CORE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_tournament_module(arena_core_module: ModuleType) -> ModuleType:
    sys.modules["arena_core"] = arena_core_module
    spec = importlib.util.spec_from_file_location("tournament_modes_testable", TOURNAMENT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_draw_margin_classifies_35_29_as_draw_and_36_28_as_win() -> None:
    tournament = _load_tournament_module(_load_arena_core_module())

    draw_result = tournament._make_decisive_result(
        {"wins_a": 35, "wins_b": 29, "ties": 0},
        duel_draw_margin=6,
        players=2,
        labels=["A", "B"],
    )
    win_result = tournament._make_decisive_result(
        {"wins_a": 36, "wins_b": 28, "ties": 0},
        duel_draw_margin=6,
        players=2,
        labels=["A", "B"],
    )

    assert draw_result["outcome"] == "draw"
    assert draw_result["scores"] == {"A": 0.5, "B": 0.5}
    assert win_result["outcome"] == "left_win"
    assert win_result["scores"] == {"A": 1.0, "B": 0.0}


def test_four_player_sole_winner_gets_four_points() -> None:
    tournament = _load_tournament_module(_load_arena_core_module())

    result = tournament._make_decisive_result(
        {"winner_counts": {"A": 5, "B": 2, "C": 1, "D": 0}},
        duel_draw_margin=6,
        players=4,
        labels=["A", "B", "C", "D"],
    )

    assert result["winner_label"] == "A"
    assert result["winner_labels"] == ["A"]
    assert result["points"] == {"A": 4.0, "B": 0.0, "C": 0.0, "D": 0.0}
    assert result["scores"] == {"A": 1.0, "B": 0.0, "C": 0.0, "D": 0.0}


def test_four_player_shared_top_awards_one_point_each() -> None:
    tournament = _load_tournament_module(_load_arena_core_module())

    result = tournament._make_decisive_result(
        {"winner_counts": {"A": 3, "B": 3, "C": 1, "D": 1}},
        duel_draw_margin=6,
        players=4,
        labels=["A", "B", "C", "D"],
    )

    assert result["winner_labels"] == ["A", "B"]
    assert result["points"] == {"A": 1.0, "B": 1.0, "C": 0.0, "D": 0.0}
    assert result["scores"] == {"A": 1.0, "B": 1.0, "C": 0.0, "D": 0.0}


def test_four_player_rust_rule_labels_are_counted_by_tournament_stats() -> None:
    arena_core = _load_arena_core_module()
    tournament = _load_tournament_module(arena_core)

    labels = [
        arena_core.label_for_spec("smoke10a__23.zip"),
        arena_core.label_for_spec("rust_rule:producer"),
        arena_core.label_for_spec("smoke9__28.zip"),
        arena_core.label_for_spec("starter"),
    ]
    stats = tournament._collect_matchup_stats(
        {
            "labels": labels,
            "results": [
                {"winner_labels": ["producer"]},
                {"winner_labels": ["producer"]},
                {"winner_labels": ["smoke9__28"]},
            ],
        },
        players=4,
    )

    assert labels[1] == "producer"
    assert stats["winner_counts"]["producer"] == 2
    assert stats["winner_counts"]["smoke9__28"] == 1

    resumed_stats = tournament._collect_matchup_stats(
        {
            "labels": ["smoke10a__23", "rust_rule:producer", "smoke9__28", "starter"],
            "results": [{"winner_labels": ["producer"]}],
        },
        players=4,
    )
    assert resumed_stats["winner_counts"]["rust_rule:producer"] == 1


def test_glicko_rd_shrinks_after_stable_results() -> None:
    tournament = _load_tournament_module(_load_arena_core_module())

    glicko = tournament._create_initial_glicko_state(["A", "B"])
    before = glicko["A"]["rd"]
    for _ in range(3):
        tournament._update_glicko_batch(glicko, ["A", "B"], {"A": 1.0, "B": 0.0})

    assert glicko["A"]["rd"] < before
    assert glicko["B"]["rd"] < before


def test_glicko_repeated_updates_stay_finite_and_bounded() -> None:
    tournament = _load_tournament_module(_load_arena_core_module())

    glicko = tournament._create_initial_glicko_state(["A", "B"])
    for _ in range(50):
        tournament._update_glicko_batch(glicko, ["A", "B"], {"A": 1.0, "B": 0.0})

    for label in ("A", "B"):
        assert abs(glicko[label]["rating"]) < 10000.0
        assert 30.0 <= glicko[label]["rd"] <= 350.0
        assert 1e-4 <= glicko[label]["sigma"] <= 1.0


def test_ranked_round_pairings_avoid_rematches_when_possible() -> None:
    tournament = _load_tournament_module(_load_arena_core_module())

    labels = ["A", "B", "C", "D", "E"]
    label_to_spec = {label: f"{label}.py" for label in labels}
    state = {
        "ratings": {"A": 1600.0, "B": 1580.0, "C": 1550.0, "D": 1525.0, "E": 1490.0},
        "scorecard": {label: {"score": 0.0, "matchups": 0} for label in labels},
        "rematch_pairs": {("A", "B"), ("C", "D")},
        "glicko": {label: {"rd": 350.0} for label in labels},
    }

    pairings, bye = tournament._build_ranked_round_pairings(
        round_index=1,
        labels=labels,
        label_to_spec=label_to_spec,
        state=state,
        players=2,
        rnd=tournament.random.Random(0),
    )
    resolved = {tuple(sorted(tournament.label_for_spec(spec) for spec in pairing)) for pairing in pairings}

    assert ("A", "B") not in resolved
    assert ("C", "D") not in resolved
    assert bye in labels


def test_legal_four_player_boards_enforce_distinct_agents() -> None:
    tournament = _load_tournament_module(_load_arena_core_module())

    boards = tournament._legal_four_player_boards(["a.py", "b.py", "c.py", "d.py", "e.py"])

    assert boards
    assert all(len(board) == 4 for board in boards)
    assert all(len(set(board)) == 4 for board in boards)


def test_run_matchup_schedule_reuses_injected_competitor_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    arena_core = _load_arena_core_module()
    cache: dict[tuple[str, bool, str], object] = {}
    seen_cache_ids: list[int] = []

    def fake_run_game_chunk(
        *,
        game_specs,
        role_maps,
        deterministic,
        device,
        seed,
        replay_dir,
        replay_names,
        competitor_cache=None,
    ):
        seen_cache_ids.append(id(competitor_cache))
        assert competitor_cache is cache
        return [
            {
                "seed": seed + index,
                "winner_labels": [specs[0]],
                "winner_roles": ["A"],
                "scores": [],
            }
            for index, specs in enumerate(game_specs)
        ]

    monkeypatch.setattr(arena_core, "_run_game_chunk", fake_run_game_chunk)

    grouped = arena_core.run_matchup_schedule(
        matchups=[
            {"matchup_id": "one", "agent_specs": ["A", "B"]},
            {"matchup_id": "two", "agent_specs": ["A", "C"]},
        ],
        games_per_matchup=2,
        players=2,
        deterministic=True,
        device="cpu",
        parallel_envs=1,
        competitor_cache=cache,
    )

    assert [item["matchup_id"] for item in grouped] == ["one", "two"]
    assert len(seen_cache_ids) == 4
    assert set(seen_cache_ids) == {id(cache)}


def test_tournament_stats_strip_raw_game_payloads(monkeypatch: pytest.MonkeyPatch) -> None:
    tournament = _load_tournament_module(_load_arena_core_module())

    monkeypatch.setattr(
        tournament,
        "summarize_pairing_stats",
        lambda results: {
            "games": 1,
            "wins_a": 1,
            "wins_b": 0,
            "ties": 0,
            "results": [{"final_frame": {"huge": True}, "winner_labels": ["A"]}],
        },
    )

    stats = tournament._collect_matchup_stats({"results": [{"winner_labels": ["A"]}]}, players=2)
    compact = tournament._compact_pairing_record({"labels": ["A", "B"], "stats": stats})

    assert "results" not in stats
    assert "results" not in compact["stats"]
    assert "final_frame" not in str(compact)


def test_orphaned_tournament_temp_cleanup_only_removes_matching_tmp(tmp_path: Path) -> None:
    tournament = _load_tournament_module(_load_arena_core_module())
    cache_path = tmp_path / "adaptive_tournament_cache.json"
    stale_tmp = tmp_path / "adaptive_tournament_cache.json.123.tmp"
    other_tmp = tmp_path / "other_cache.json.123.tmp"
    stale_tmp.write_text("old", encoding="utf-8")
    other_tmp.write_text("keep", encoding="utf-8")

    tournament._cleanup_orphaned_temp_files(cache_path)

    assert not stale_tmp.exists()
    assert other_tmp.exists()


@pytest.mark.skip(reason="stateful tournament scheduler test uses placeholder .py agents")
def test_ranked_rounds_persist_and_resume_without_replaying(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    arena_core = _load_arena_core_module()
    tournament = _load_tournament_module(arena_core)
    cache_path = tmp_path / "adaptive_cache.json"
    results_dir = tmp_path / "results"

    calls: list[list[str]] = []

    def fake_run_matchup_schedule(
        *, matchups, games_per_matchup, players, fill, deterministic, device, parallel_envs, seed_base=0, competitor_cache=None
    ):
        assert games_per_matchup == 64
        grouped = []
        for index, matchup in enumerate(matchups):
            calls.append(list(matchup["agent_specs"]))
            labels = [Path(spec).stem for spec in matchup["agent_specs"]]
            winner = labels[0]
            results = [
                {
                    "winner_labels": [winner],
                    "winner_roles": ["A"],
                    "scores": [],
                }
                for _ in range(games_per_matchup)
            ]
            grouped.append(
                {
                    "matchup_id": matchup["matchup_id"],
                    "matchup_index": index,
                    "agent_specs": list(matchup["agent_specs"]),
                    "seed_base": int(matchup["seed_base"]),
                    "game_seeds": [int(matchup["seed_base"]) + offset for offset in range(games_per_matchup)],
                    "results": results,
                }
            )
        return grouped

    monkeypatch.setattr(tournament, "run_matchup_schedule", fake_run_matchup_schedule)

    for name in ("A", "B", "C", "D", "E"):
        (tmp_path / f"{name}.py").write_text(f"{name} = 1\n", encoding="utf-8")

    argv = [
        "tournament.py",
        str(tmp_path / "A.py"),
        str(tmp_path / "B.py"),
        str(tmp_path / "C.py"),
        str(tmp_path / "D.py"),
        str(tmp_path / "E.py"),
        "--mode",
        "ranked_rounds",
        "--players",
        "2",
        "--policy-mode",
        "deterministic",
        "--rounds",
        "2",
        "--tournament-cache-path",
        str(cache_path),
        "--results-dir",
        str(results_dir),
        "--env-seed",
        "7",
    ]

    monkeypatch.setattr(sys, "argv", argv)
    tournament.main()
    first_call_count = len(calls)
    assert first_call_count > 0

    monkeypatch.setattr(sys, "argv", argv)
    tournament.main()
    assert len(calls) == first_call_count

    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    tournament_entry = next(iter(payload["tournaments"].values()))
    assert tournament_entry["completed_rounds"] == 2
    assert "results" not in tournament_entry["matchup_history"][0]["stats"]
    round_files = sorted(results_dir.glob("*/*.json"))
    assert len(round_files) == 2


@pytest.mark.skip(reason="stateful tournament scheduler test uses placeholder .py agents")
def test_ranked_rounds_can_extend_existing_tournament_when_round_count_increases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    arena_core = _load_arena_core_module()
    tournament = _load_tournament_module(arena_core)
    cache_path = tmp_path / "adaptive_cache.json"
    results_dir = tmp_path / "results"

    calls: list[list[str]] = []

    def fake_run_matchup_schedule(
        *, matchups, games_per_matchup, players, fill, deterministic, device, parallel_envs, seed_base=0, competitor_cache=None
    ):
        grouped = []
        for index, matchup in enumerate(matchups):
            calls.append(list(matchup["agent_specs"]))
            labels = [Path(spec).stem for spec in matchup["agent_specs"]]
            winner = labels[0]
            results = [{"winner_labels": [winner], "winner_roles": ["A"], "scores": []} for _ in range(games_per_matchup)]
            grouped.append(
                {
                    "matchup_id": matchup["matchup_id"],
                    "matchup_index": index,
                    "agent_specs": list(matchup["agent_specs"]),
                    "seed_base": int(matchup["seed_base"]),
                    "game_seeds": [int(matchup["seed_base"]) + offset for offset in range(games_per_matchup)],
                    "results": results,
                }
            )
        return grouped

    monkeypatch.setattr(tournament, "run_matchup_schedule", fake_run_matchup_schedule)

    for name in ("A", "B", "C", "D", "E"):
        (tmp_path / f"{name}.py").write_text(f"{name} = 1\n", encoding="utf-8")

    base_argv = [
        "tournament.py",
        str(tmp_path / "A.py"),
        str(tmp_path / "B.py"),
        str(tmp_path / "C.py"),
        str(tmp_path / "D.py"),
        str(tmp_path / "E.py"),
        "--mode",
        "ranked_rounds",
        "--players",
        "2",
        "--policy-mode",
        "deterministic",
        "--tournament-cache-path",
        str(cache_path),
        "--results-dir",
        str(results_dir),
        "--env-seed",
        "7",
    ]

    monkeypatch.setattr(sys, "argv", [*base_argv, "--rounds", "2"])
    tournament.main()
    first_call_count = len(calls)
    assert first_call_count > 0

    monkeypatch.setattr(sys, "argv", [*base_argv, "--rounds", "4"])
    tournament.main()
    assert len(calls) > first_call_count

    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    tournament_entry = next(iter(payload["tournaments"].values()))
    assert tournament_entry["completed_rounds"] == 4
    assert tournament_entry["rounds"] == 4


@pytest.mark.skip(reason="stateful tournament scheduler test uses placeholder .py agents")
def test_same_env_seed_reproduces_same_round_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    arena_core = _load_arena_core_module()
    tournament = _load_tournament_module(arena_core)

    def fake_run_matchup_schedule(
        *, matchups, games_per_matchup, players, fill, deterministic, device, parallel_envs, seed_base=0, competitor_cache=None
    ):
        grouped = []
        for index, matchup in enumerate(matchups):
            labels = [Path(spec).stem for spec in matchup["agent_specs"]]
            results = [{"winner_labels": [labels[0]], "winner_roles": ["A"], "scores": []} for _ in range(games_per_matchup)]
            grouped.append(
                {
                    "matchup_id": matchup["matchup_id"],
                    "matchup_index": index,
                    "agent_specs": list(matchup["agent_specs"]),
                    "seed_base": int(matchup["seed_base"]),
                    "game_seeds": [int(matchup["seed_base"]) + offset for offset in range(games_per_matchup)],
                    "results": results,
                }
            )
        return grouped

    monkeypatch.setattr(tournament, "run_matchup_schedule", fake_run_matchup_schedule)

    for name in ("A", "B", "C", "D"):
        (tmp_path / f"{name}.py").write_text(f"{name} = 1\n", encoding="utf-8")

    def run_once(cache_name: str, results_name: str) -> list[str]:
        cache_path = tmp_path / cache_name
        results_dir = tmp_path / results_name
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "tournament.py",
                str(tmp_path / "A.py"),
                str(tmp_path / "B.py"),
                str(tmp_path / "C.py"),
                str(tmp_path / "D.py"),
                "--mode",
                "adaptive_random",
                "--players",
                "2",
                "--policy-mode",
                "deterministic",
                "--pairing-threshold",
                "2",
                "--batch-matchups",
                "2",
                "--tournament-cache-path",
                str(cache_path),
                "--results-dir",
                str(results_dir),
                "--env-seed",
                "11",
            ],
        )
        tournament.main()
        normalized: list[str] = []
        for path in sorted(results_dir.glob("*/*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload.pop("started_at", None)
            payload.pop("finished_at", None)
            payload.pop("elapsed_seconds", None)
            normalized.append(json.dumps(payload, sort_keys=True))
        return normalized

    first = run_once("cache_a.json", "results_a")
    second = run_once("cache_b.json", "results_b")
    assert first == second
