from __future__ import annotations

import json
from pathlib import Path

import pytest

from test_agents_v1.arena_core import (
    build_roster,
    checkpoint_metadata_path,
    diagnostic_rollout,
    resolve_competitor,
    resolve_players,
    run_series,
    summarize_head_to_head,
)


def test_resolve_competitor_supports_rule_based_and_checkpoint_types(tmp_path: Path) -> None:
    zip_path = tmp_path / "dummy.zip"
    onnx_path = tmp_path / "dummy.onnx"
    zip_path.write_bytes(b"zip")
    onnx_path.write_bytes(b"onnx")

    assert resolve_competitor("random").kind == "rule_based"
    assert resolve_competitor(str(zip_path)).kind == "sb3"
    assert resolve_competitor(str(onnx_path)).kind == "onnx"


def test_resolve_players_auto_defaults_to_two_for_rule_based_agents() -> None:
    assert resolve_players(["starter", "random"], "auto") == 2


def test_resolve_players_auto_uses_checkpoint_metadata(tmp_path: Path) -> None:
    zip_path = tmp_path / "dummy.zip"
    zip_path.write_bytes(b"zip")
    checkpoint_metadata_path(str(zip_path)).write_text(
        json.dumps({"num_players": 4, "recommended_policy_mode": "stochastic"}),
        encoding="utf-8",
    )

    assert resolve_players([str(zip_path), "random"], "auto") == 4


def test_resolve_players_auto_requires_metadata_for_learned_checkpoints(tmp_path: Path) -> None:
    zip_path = tmp_path / "missing_meta.zip"
    zip_path.write_bytes(b"zip")

    with pytest.raises(ValueError, match="Missing metadata"):
        resolve_players([str(zip_path), "random"], "auto")


def test_build_roster_rotates_two_player_seats() -> None:
    roster0, roles0 = build_roster(["starter", "random"], players=2, fill=None, game_index=0)
    roster1, roles1 = build_roster(["starter", "random"], players=2, fill=None, game_index=1)

    assert roster0 == ["starter", "random"]
    assert roles0 == ["A", "B"]
    assert roster1 == ["random", "starter"]
    assert roles1 == ["B", "A"]


def test_build_roster_uses_extended_four_player_seat_cycle() -> None:
    agents = ["A", "B", "C", "D"]
    expected = [
        (["A", "B", "C", "D"], ["A", "B", "C", "D"]),
        (["B", "C", "D", "A"], ["B", "C", "D", "A"]),
        (["C", "D", "A", "B"], ["C", "D", "A", "B"]),
        (["D", "A", "B", "C"], ["D", "A", "B", "C"]),
        (["A", "B", "D", "C"], ["A", "B", "D", "C"]),
        (["A", "D", "C", "B"], ["A", "D", "C", "B"]),
        (["A", "B", "C", "D"], ["A", "B", "C", "D"]),
    ]

    for game_index, (expected_roster, expected_roles) in enumerate(expected):
        roster, roles = build_roster(agents, players=4, fill=None, game_index=game_index)
        assert roster == expected_roster
        assert roles == expected_roles


def test_replay_export_writes_valid_log(tmp_path: Path) -> None:
    results = run_series(
        agent_specs=["starter", "random"],
        games=1,
        players=2,
        deterministic=True,
        replay_dir=tmp_path,
        replay_every=1,
    )

    replay_path = Path(results[0]["replay_path"])
    payload = json.loads(replay_path.read_text(encoding="utf-8"))
    assert replay_path.exists()
    assert payload["numPlayers"] == 2
    assert payload["frames"]
    assert payload["match"]["winnerLabels"]
    assert "seed" in payload["match"]


def test_head_to_head_and_diagnostics_work_on_native_arena() -> None:
    results = run_series(
        agent_specs=["starter", "random"],
        games=1,
        players=2,
        deterministic=True,
    )
    wins_a, wins_b, ties = summarize_head_to_head(results)
    assert wins_a + wins_b + ties == 1

    stats = diagnostic_rollout("starter", opponent_spec="random", episodes=1, players=2)
    assert stats["self_target_rate"] == 0.0
    assert stats["invalid_target_rate"] == 0.0
