from pathlib import Path

from clawser.clawser.derived import compute_metrics
from clawser.clawser.derived.registry import DERIVED_CONFIG_PATH, set_metric_enabled
from clawser.clawser.replay.loader import load_replay_file


def test_metric_enable_disable_round_trip():
    replay = load_replay_file(Path("replay_tool_archive/episode-75896068.json"))
    original = DERIVED_CONFIG_PATH.read_text(encoding="utf-8") if DERIVED_CONFIG_PATH.exists() else None
    try:
        set_metric_enabled("idle_ship_share", False)
        assert "idle_ship_share" not in compute_metrics(replay)
        set_metric_enabled("idle_ship_share", True)
        assert "idle_ship_share" in compute_metrics(replay)
    finally:
        if original is None:
            DERIVED_CONFIG_PATH.unlink(missing_ok=True)
        else:
            DERIVED_CONFIG_PATH.write_text(original, encoding="utf-8")

