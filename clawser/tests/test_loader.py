from pathlib import Path

from clawser.clawser.replay.loader import load_replay_file


def test_load_replay_file_episode_75896068():
    replay = load_replay_file(Path("replay_tool_archive/episode-75896068.json"))
    assert replay.id == "75896068"
    assert replay.num_steps > 0
    assert replay.step_at(0).planets
    assert replay.step_at(0).players[0].player == 0

