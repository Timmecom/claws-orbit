from pathlib import Path

import pytest

from clawser.clawser.model.obs_rebuild import rebuild_obs
from clawser.clawser.replay.loader import load_replay_file


def test_obs_rebuild_chokepoint_reports_state():
    replay = load_replay_file(Path("replay_tool_archive/episode-75896068.json"))
    result = rebuild_obs(replay, 0, 0)
    if not result["available"]:
        pytest.skip(result["reason"])
    assert len(result["obs"]) == 2929

