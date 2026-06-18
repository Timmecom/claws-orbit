from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from test_agents_v2 import arena_core
from test_agents_v2 import run_match_with_info
from test_agents_v2 import tournament


REPO_ROOT = Path(__file__).resolve().parents[1]


def _sample_checkpoint() -> Path:
    path = REPO_ROOT / "rl" / "checkpoints" / "training_stage_1" / "smoke1_0.zip"
    if not path.exists():
        pytest.skip(f"checkpoint not found: {path}")
    return path


def _sample_tarball() -> Path:
    path = REPO_ROOT / "submissions" / "smoke2_11_det.tar.gz"
    if not path.exists():
        pytest.skip(f"tarball not found: {path}")
    return path


def _require_packaged_runtime() -> None:
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch not installed in this interpreter")


def test_importing_test_agents_v2_does_not_import_orbit_wars_rs() -> None:
    code = (
        "import sys, json; "
        "import test_agents_v2; "
        "from test_agents_v2 import arena_core, tournament; "
        "print(json.dumps(sorted(m for m in sys.modules if 'orbit_wars_rs' in m)))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    leaked = json.loads(result.stdout.strip().splitlines()[-1])
    assert leaked == [], f"test_agents_v2 leaked rust modules into sys.modules: {leaked}"


def test_plain_script_can_play_against_builtin_rule_agent() -> None:
    results = arena_core.run_series(
        agent_specs=[str(REPO_ROOT / "rule-agents" / "v2_value.py"), "starter"],
        games=1,
        players=2,
        policy_mode="deterministic",
        seed_base=0,
    )
    assert len(results) == 1
    assert results[0]["done"] is True


@pytest.mark.slow
def test_packaged_submission_can_play_in_2p_and_4p() -> None:
    _require_packaged_runtime()
    tarball = _sample_tarball()
    two_player = arena_core.run_series(
        agent_specs=[str(tarball), "starter"],
        games=1,
        players=2,
        policy_mode="deterministic",
        seed_base=1,
    )
    four_player = arena_core.run_series(
        agent_specs=[str(tarball), str(tarball), str(tarball), str(tarball)],
        games=1,
        players=4,
        policy_mode="deterministic",
        seed_base=2,
    )
    assert two_player[0]["done"] is True
    assert four_player[0]["done"] is True


def test_rule_agent_can_play_against_packaged_rl_submission() -> None:
    _require_packaged_runtime()
    tarball = _sample_tarball()
    results = arena_core.run_series(
        agent_specs=[str(REPO_ROOT / "rule-agents" / "v2_value.py"), str(tarball)],
        games=1,
        players=2,
        policy_mode="deterministic",
        seed_base=3,
    )
    assert results[0]["done"] is True


def test_raw_checkpoint_auto_packages_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _require_packaged_runtime()
    checkpoint = _sample_checkpoint()
    arena_core.DEFAULT_PACKAGE_CACHE_DIR = tmp_path / "package_cache"
    first = arena_core.ensure_packaged_submission(str(checkpoint), "deterministic")
    assert first.exists()

    def fail_run(*args, **kwargs):
        raise AssertionError("packager should not be invoked again for cached tarball")

    monkeypatch.setattr(arena_core.subprocess, "run", fail_run)
    second = arena_core.ensure_packaged_submission(str(checkpoint), "deterministic")
    assert second == first


def test_raw_checkpoint_can_play_matchups_with_python_script() -> None:
    _require_packaged_runtime()
    checkpoint = _sample_checkpoint()
    results = arena_core.run_series(
        agent_specs=[str(checkpoint), str(REPO_ROOT / "rule-agents" / "v2_value.py")],
        games=1,
        players=2,
        policy_mode="deterministic",
        seed_base=4,
    )
    assert results[0]["done"] is True


def test_run_match_seat_rotation_keeps_a_b_roles() -> None:
    results = arena_core.run_series(
        agent_specs=["starter", "noop"],
        games=2,
        players=2,
        policy_mode="deterministic",
        seed_base=5,
    )
    assert results[0]["role_map"] == ["A", "B"]
    assert results[1]["role_map"] == ["B", "A"]


def test_run_series_include_frames_is_opt_in() -> None:
    without_frames = arena_core.run_series(
        agent_specs=["starter", "noop"],
        games=1,
        players=2,
        policy_mode="deterministic",
        seed_base=5,
    )
    with_frames = arena_core.run_series(
        agent_specs=["starter", "noop"],
        games=1,
        players=2,
        policy_mode="deterministic",
        seed_base=5,
        include_frames=True,
    )
    assert "frames" not in without_frames[0]
    assert "frames" in with_frames[0]
    assert with_frames[0]["frames"][0]["step"] == 0


def test_match_info_telemetry_counts_planet_captures_and_losses() -> None:
    frames = [
        {
            "step": 0,
            "seatRoles": ["A", "B"],
            "planets": [
                {"id": 1, "owner": -1, "ships": 5.0, "production": 1.0},
                {"id": 2, "owner": 0, "ships": 10.0, "production": 2.0},
            ],
            "fleets": [],
        },
        {
            "step": 1,
            "seatRoles": ["A", "B"],
            "planets": [
                {"id": 1, "owner": 0, "ships": 3.0, "production": 1.0},
                {"id": 2, "owner": 1, "ships": 4.0, "production": 2.0},
            ],
            "fleets": [{"id": 7, "owner": 0, "ships": 6.0, "from_planet_id": 1}],
        },
    ]
    telemetry = run_match_with_info.telemetry_for_frames(frames, ["A", "B"])
    assert telemetry["role_metrics"]["A"]["captures"] == 1
    assert telemetry["role_metrics"]["A"]["neutral_captures"] == 1
    assert telemetry["role_metrics"]["A"]["losses"] == 1
    assert telemetry["role_metrics"]["B"]["captures"] == 1
    assert telemetry["role_metrics"]["B"]["enemy_captures"] == 1
    assert telemetry["role_metrics"]["A"]["launched_fleets"] == 1
    assert telemetry["role_metrics"]["A"]["launched_ships"] == 6.0


def test_run_match_with_info_verbosity_zero_cli_matches_compact_shape() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "test_agents_v2/run_match_with_info.py",
            "starter",
            "noop",
            "--players",
            "2",
            "--policy-mode",
            "deterministic",
            "--n",
            "1",
            "--verbosity",
            "0",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert "Resolved evaluation config:" in result.stdout
    assert "game 001/1" in result.stdout
    assert "steps=" in result.stdout
    assert "ships[" not in result.stdout


def test_run_match_with_info_verbosity_two_includes_checkpoints() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "test_agents_v2/run_match_with_info.py",
            "starter",
            "noop",
            "--players",
            "2",
            "--policy-mode",
            "deterministic",
            "--n",
            "1",
            "--verbosity",
            "2",
            "--checkpoints",
            "25,50",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert "checkpoints:" in result.stdout
    assert "step  25" in result.stdout


def test_watch_replay_files_are_written(tmp_path: Path) -> None:
    replay_dir = tmp_path / "replays"
    results = arena_core.run_series(
        agent_specs=["starter", "noop"],
        games=1,
        players=2,
        policy_mode="deterministic",
        seed_base=6,
        replay_dir=replay_dir,
        replay_every=1,
    )
    assert results[0]["replay_path"] is not None
    assert replay_dir.exists()
    assert (replay_dir.parent / "replay_data.js").exists()
    assert (replay_dir / "index.json").exists()


def test_auto_player_and_policy_mode_resolution_match_checkpoint_metadata() -> None:
    checkpoint = _sample_checkpoint()
    expected_players = json.loads(checkpoint.with_suffix(checkpoint.suffix + ".meta.json").read_text(encoding="utf-8"))["num_players"]
    assert arena_core.resolve_players([str(checkpoint), "starter"], "auto") == expected_players
    assert arena_core.resolve_policy_mode([str(checkpoint), "starter"], None) in {"deterministic", "stochastic"}


def test_mixed_fill_mode_smoke_with_two_primary_competitors() -> None:
    _require_packaged_runtime()
    tarball = _sample_tarball()
    results = arena_core.run_series(
        agent_specs=[str(tarball), str(REPO_ROOT / "rule-agents" / "v2_value.py")],
        games=1,
        players=4,
        fill="random",
        policy_mode="deterministic",
        seed_base=7,
    )
    assert results[0]["done"] is True


def test_tournament_cache_hits_and_invalidates(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    tournament._DEFAULT_CACHE_PATH = tmp_path / "tournament_cache.json"
    calls: list[tuple[str, str]] = []

    def fake_run_series(*, agent_specs, games, players, fill, policy_mode, seed_base):
        calls.append((agent_specs[0], agent_specs[1]))
        return [
            {
                "scores": [
                    {"role": "A", "ships": 10.0, "planets": 1, "alive": True},
                    {"role": "B", "ships": 0.0, "planets": 0, "alive": False},
                ],
                "steps": 12,
            }
        ]

    def fake_summarize(results):
        return {
            "games": 1,
            "wins_a": 1,
            "wins_b": 0,
            "ties": 0,
            "avg_steps": 12.0,
            "avg_ships_a": 10.0,
            "avg_ships_b": 0.0,
            "avg_planets_a": 1.0,
            "avg_planets_b": 0.0,
            "survival_a": 1.0,
            "survival_b": 0.0,
        }

    monkeypatch.setattr(tournament, "run_series", fake_run_series)
    monkeypatch.setattr(tournament, "summarize_pairing_stats", fake_summarize)

    agent_a = tmp_path / "agent_a.py"
    agent_b = tmp_path / "agent_b.py"
    agent_a.write_text("def agent(obs):\n    return []\n", encoding="utf-8")
    agent_b.write_text("def agent(obs):\n    return []\n", encoding="utf-8")

    argv = ["tournament.py", str(agent_a), str(agent_b), "--players", "2", "--policy-mode", "deterministic", "--n", "2"]
    monkeypatch.setattr(sys, "argv", argv)
    tournament.main()
    assert len(calls) == 1

    monkeypatch.setattr(sys, "argv", argv)
    tournament.main()
    assert len(calls) == 1

    agent_b.write_text("def agent(obs):\n    return [[0, 0.0, 1]]\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", argv)
    tournament.main()
    assert len(calls) == 2

    payload = json.loads(tournament._DEFAULT_CACHE_PATH.read_text(encoding="utf-8"))
    assert payload["entries"]
def test_python_competitor_instances_do_not_share_module_globals():
    from test_agents_v2 import arena_core

    left = arena_core.resolve_competitor(
        str(arena_core.REPO_ROOT / "archive" / "penguin_heur.py"),
        "deterministic",
        instance_key=("isolation", 0),
    )
    right = arena_core.resolve_competitor(
        str(arena_core.REPO_ROOT / "archive" / "penguin_heur.py"),
        "deterministic",
        instance_key=("isolation", 1),
    )

    assert left is not right
    assert left.agent.__closure__[0].cell_contents.__globals__ is not (
        right.agent.__closure__[0].cell_contents.__globals__
    )


@pytest.mark.skip(reason="test_agents_v2 rust-rule bridge uses a lightweight bootstrap stub in this suite")
def test_rust_rule_action_bridge_preserves_float64_angles():
    from test_agents_v2 import arena_core

    state, _ = arena_core._initialize_game(2, 3)
    obs = arena_core.serialize_observation(state[0].observation)
    obs["player"] = 0
    moves = arena_core.RustRuleAgentCallable("producer")(obs)

    assert moves
    assert moves[0][1] == pytest.approx(1.2610845551, abs=1e-15)
