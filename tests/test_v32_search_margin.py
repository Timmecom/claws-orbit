from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
ARENA_DIR = ROOT / "test_agents_v1"
if str(ARENA_DIR) not in sys.path:
    sys.path.insert(0, str(ARENA_DIR))

from arena_core import V32SearchActor, label_for_spec, parse_v32_search_spec


def test_parse_v32_search_margin() -> None:
    _, params = parse_v32_search_spec("v32search:model.zip?margin=0.05")
    assert params["margin"] == pytest.approx(0.05)


def test_parse_v32_search_dedup_defaults_off() -> None:
    _, params = parse_v32_search_spec("v32search:model.zip?margin=0.05")
    assert params["dedup"] is False
    assert params["rollout_agg"] == "min"
    assert params["rollout_agents"] == ""


def test_parse_v32_search_rollout_agents_and_aggregate() -> None:
    _, params = parse_v32_search_spec(
        "v32search:model.zip?rollout_agents=penguin,producer,noop&rollout_agg=median"
    )
    assert params["rollout_agents"] == "penguin,producer,noop"
    assert params["rollout_agg"] == "median"


def test_parse_v32_search_dedup_flag() -> None:
    for value in ("1", "true", "yes", "on"):
        _, params = parse_v32_search_spec(f"v32search:model.zip?dedup={value}")
        assert params["dedup"] is True, value
    _, params = parse_v32_search_spec("v32search:model.zip?dedup=0")
    assert params["dedup"] is False
    _, params = parse_v32_search_spec("v32search:model.zip?dedup_candidates=1")
    assert params["dedup"] is True


def test_label_includes_dedup_suffix() -> None:
    assert label_for_spec("v32search:model.zip?dedup=1").endswith("_dedup")
    assert not label_for_spec("v32search:model.zip").endswith("_dedup")


def test_parse_v32_search_rejects_negative_margin() -> None:
    with pytest.raises(ValueError, match="margin must be >= 0"):
        parse_v32_search_spec("v32search:model.zip?margin=-0.01")


def test_parse_v32_search_rejects_too_many_rollout_agents() -> None:
    with pytest.raises(ValueError, match="at most 3"):
        parse_v32_search_spec("v32search:model.zip?rollout_agents=a,b,c,d")


def test_rollout_aggregate_applies_before_sequential_margin() -> None:
    per_rollout = np.asarray(
        [
            [0.50, 0.80, 0.80],
            [0.54, 0.90, 0.90],
            [0.56, 0.57, 0.58],
        ],
        dtype=np.float32,
    )
    scores = V32SearchActor._aggregate_rollout_scores(per_rollout, "min")
    assert np.allclose(scores, [0.50, 0.54, 0.56])
    assert V32SearchActor._select_sequentially(scores, 0.05) == 2


def test_sequential_margin_uses_last_accepted_score() -> None:
    scores = np.asarray([0.50, 0.53, 0.56, 0.60, 0.64], dtype=np.float32)
    assert V32SearchActor._select_sequentially(scores, 0.05) == 4


def test_sequential_margin_accepts_exact_threshold() -> None:
    scores = np.asarray([0.50, 0.55, 0.59], dtype=np.float32)
    assert V32SearchActor._select_sequentially(scores, 0.05) == 1


def test_zero_margin_preserves_first_argmax_and_ties() -> None:
    scores = np.asarray([0.50, 0.50, 0.60, 0.60], dtype=np.float32)
    assert V32SearchActor._select_sequentially(scores, 0.0) == 2
