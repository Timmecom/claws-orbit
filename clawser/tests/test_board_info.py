from pathlib import Path

from clawser.clawser.board.info import board_info
from clawser.clawser.replay.loader import load_replay_file


def test_board_info_has_quadrant_totals():
    replay = load_replay_file(Path("replay_tool_archive/episode-75896068.json"))
    info = board_info(replay)
    assert info["planet_count"] > 0
    assert info["total_production"] == sum(info["production_by_quadrant"].values())
    assert set(info["production_by_quadrant"]) == {"Q1", "Q2", "Q3", "Q4"}

