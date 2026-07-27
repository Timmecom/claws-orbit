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
    assert params["use_maximum"] is False
    assert params["rollout_agg"] == "min"
    assert params["rollout_agents"] == ""


def test_parse_v32_search_rollout_agents_and_aggregate() -> None:
    _, params = parse_v32_search_spec(
        "v32search:model.zip?rollout_agents=penguin,producer,noop&rollout_agg=median"
    )
    assert params["rollout_agents"] == "penguin,producer,noop"
    assert params["rollout_agg"] == "median"


def test_parse_v32_search_paired_mode_values() -> None:
    _, params = parse_v32_search_spec(
        "v32search:model.zip?eval=heu|policy&h=15|30&w=0.1|0.2"
        "&opp=producer|penguin&rollout_agents=producer,penguin|noop"
        "&rule=producer|penguin,noop&margin=0.01|0.02"
    )
    assert params["eval_pair"] == ("heu", "policy")
    assert params["h_pair"] == (15, 30)
    assert params["w_pair"] == (0.1, 0.2)
    assert params["opp_pair"] == ("producer", "penguin")
    assert params["rollout_agents_pair"] == ("producer,penguin", "noop")
    assert params["rule_pair"] == ("producer", "penguin,noop")
    assert params["margin_pair"] == (0.01, 0.02)
    assert params["k_pair"] == (2, 3)


def test_parse_v32_search_policies_auto_k() -> None:
    _, params = parse_v32_search_spec(
        "v32search:model.zip?policies=alt1.zip,alt2.zip&rule=producer,penguin"
    )
    assert params["policies"] == ["alt1.zip", "alt2.zip"]
    assert params["rule"] == "producer,penguin"
    assert params["k"] == 5
    assert params["k_pair"] == (5, 5)


def test_parse_v32_search_paired_rule_auto_k_uses_larger_mode() -> None:
    _, params = parse_v32_search_spec(
        "v32search:model.zip?policies=alt1.zip&rule=producer|producer,penguin,noop"
    )
    assert params["k"] == 3
    assert params["k_pair"] == (3, 5)


def test_v32_search_actor_selects_mode_config() -> None:
    actor = V32SearchActor(
        "model.zip",
        num_candidate_pair=(3, 2),
        rollout_horizons=(15, 30),
        immediate_weights=(0.1, 0.2),
        opponent_agents=("producer", "penguin"),
        candidate_rule_agents=("producer", "penguin,noop"),
        rollout_agent_pairs=("producer,penguin", "noop"),
        selection_margins=(0.01, 0.02),
        evaluators=("heu", "policy"),
    )
    assert actor._search_config(2) == {
        "num_candidates": 3,
        "rollout_horizon": 15,
        "immediate_weight": 0.1,
        "opponent_agent": "producer",
        "candidate_rule_agent": "producer",
        "rollout_agents": "producer,penguin",
        "selection_margin": 0.01,
        "use_maximum": False,
        "evaluator": "heu",
    }
    assert actor._search_config(4) == {
        "num_candidates": 2,
        "rollout_horizon": 30,
        "immediate_weight": 0.2,
        "opponent_agent": "penguin",
        "candidate_rule_agent": "penguin,noop",
        "rollout_agents": "noop",
        "selection_margin": 0.02,
        "use_maximum": False,
        "evaluator": "policy",
    }


def test_parse_v32_search_explicit_k_wins_over_auto_k() -> None:
    _, params = parse_v32_search_spec(
        "v32search:model.zip?policies=alt1.zip,alt2.zip&rule=producer,penguin&k=5"
    )
    assert params["k"] == 5
    assert params["k_pair"] == (5, 5)


def test_parse_v32_search_explicit_paired_k() -> None:
    _, params = parse_v32_search_spec("v32search:model.zip?rule=producer|producer,penguin&k=2|3")
    assert params["k"] == 2
    assert params["k_pair"] == (2, 3)


def test_parse_v32_search_dedup_flag() -> None:
    for value in ("1", "true", "yes", "on"):
        _, params = parse_v32_search_spec(f"v32search:model.zip?dedup={value}")
        assert params["dedup"] is True, value
    _, params = parse_v32_search_spec("v32search:model.zip?dedup=0")
    assert params["dedup"] is False
    _, params = parse_v32_search_spec("v32search:model.zip?dedup_candidates=1")
    assert params["dedup"] is True


def test_parse_v32_search_use_maximum_flag() -> None:
    for key in ("use_maximum", "use_max", "max_after_first"):
        _, params = parse_v32_search_spec(f"v32search:model.zip?{key}=1")
        assert params["use_maximum"] is True, key


def test_label_includes_dedup_suffix() -> None:
    assert label_for_spec("v32search:model.zip?dedup=1").endswith("_dedup")
    assert not label_for_spec("v32search:model.zip").endswith("_dedup")


def test_label_includes_maximum_selection_suffix() -> None:
    assert label_for_spec("v32search:model.zip?use_maximum=1").endswith("_maxafterfirst")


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


def test_max_after_first_compares_best_later_candidate_to_baseline() -> None:
    scores = np.asarray([0.50, 0.56, 0.58], dtype=np.float32)
    assert V32SearchActor._select_sequentially(scores, 0.05) == 1
    assert V32SearchActor._select_max_after_first(scores, 0.05) == 2


def test_max_after_first_rejects_when_best_later_misses_baseline_margin() -> None:
    scores = np.asarray([0.50, 0.53, 0.54], dtype=np.float32)
    assert V32SearchActor._select_max_after_first(scores, 0.05) == 0


def test_select_candidate_preserves_default_sequential_behavior() -> None:
    scores = np.asarray([0.50, 0.56, 0.58], dtype=np.float32)
    assert V32SearchActor._select_candidate(scores, 0.05) == 1
    assert V32SearchActor._select_candidate(scores, 0.05, use_maximum=True) == 2
