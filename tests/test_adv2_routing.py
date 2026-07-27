"""Regression tests for the adv_2 template's 2p/4p routing.

A 4p seat whose rivals (seats 2 & 3) are eliminated must not be misclassified
as a 2-player game — that previously built a 2-agent Rust env and crashed with
`player_id out of range` (and would silently load the 2p policy mid-4p-game).
"""
from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUBMISSIONS = ROOT / "submissions"
if str(SUBMISSIONS) not in sys.path:
    sys.path.insert(0, str(SUBMISSIONS))

from package_adv_2 import _render_main_adv_2  # noqa: E402


def _load_template_module():
    src = _render_main_adv_2(
        is_v3_1=True, policy_kwargs={}, candidate_policy_kwargs=[],
        candidate_policy_filenames=[], num_candidates=(3, 2), num_rollouts=1,
        rollout_horizons=(50, 80), rollout_type=0, mcts_seed=42,
        opponent_agents=("producer", "penguin"),
        rollout_agent_pairs=(["producer"], ["penguin", "producer"]),
        rollout_aggregate="min",
        use_learned_value=False, immediate_value_weights=(0.1, 0.2),
        candidate_rule_agent_pairs=(["producer", "penguin"], ["penguin"]),
        selection_margins=(0.007, 0.009),
        use_maximum_selection=True,
        evaluators=("heu", "policy"), value_policy_kwargs={}, value_state_filename="win_value.pt",
        heuristic_profile_filename="heuristic_profile.json",
        has_policy_4p=True, policy_4p_kwargs={"d_model": 128},
        policy_4p_filename="policy_4p.pt", candidate_policy_4p_kwargs=[],
        candidate_policy_4p_filenames=[],
    )
    d = Path(tempfile.mkdtemp())
    (d / "main.py").write_text(src, encoding="utf-8")
    sys.modules.setdefault("numpy", np)
    spec = importlib.util.spec_from_file_location("adv2_routing_main", d / "main.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _obs(owners, step):
    return {"step": step, "planets": [(i, o, 10.0 + i, 10.0, 3.0, 20.0, 1.0)
                                      for i, o in enumerate(owners)]}


def test_2p_game_detected():
    m = _load_template_module()
    assert m._infer_num_agents(_obs([0, 1], step=0), 0) == 2


def test_4p_game_detected_at_start():
    m = _load_template_module()
    assert m._infer_num_agents(_obs([0, 1, 2, 3], step=0), 0) == 4


def test_4p_seat2_is_4p_even_if_only_owners_0_1_visible():
    """player_id >= 2 is a definitive 4p signal regardless of visible owners."""
    m = _load_template_module()
    assert m._infer_num_agents(_obs([0, 1], step=0), 2) == 4


def test_4p_latches_through_elimination():
    """Once a game is seen as 4p, later eliminations must not downgrade it —
    this is the case that crashed with player_id out of range."""
    m = _load_template_module()
    assert m._infer_num_agents(_obs([0, 1, 2, 3], step=0), 0) == 4  # opening
    assert m._infer_num_agents(_obs([0, 1], step=120), 0) == 4      # 2 & 3 dead
    # num_agents always covers the acting seat -> no out-of-range
    assert m._infer_num_agents(_obs([0, 1], step=121), 0) >= 0 + 1


def test_latch_resets_for_new_episode_at_step0():
    """The latch resets at step 0 so a fresh 2p episode in the same process is
    not stuck at 4p."""
    m = _load_template_module()
    assert m._infer_num_agents(_obs([0, 1, 2, 3], step=0), 0) == 4
    assert m._infer_num_agents(_obs([0, 1], step=0), 0) == 2  # new episode


def test_runtime_search_config_routes_2p_and_4p_values():
    m = _load_template_module()
    assert m._runtime_search_config(2) == {
        "num_candidates": 3,
        "rollout_horizon": 50,
        "opponent_agent": "producer",
        "rollout_agent_arg": "producer",
        "candidate_rule_agent_arg": "producer,penguin",
        "immediate_value_weight": 0.1,
        "selection_margin": 0.007,
        "evaluator": "heu",
    }
    assert m._runtime_search_config(4) == {
        "num_candidates": 2,
        "rollout_horizon": 80,
        "opponent_agent": "penguin",
        "rollout_agent_arg": "penguin,producer",
        "candidate_rule_agent_arg": "penguin",
        "immediate_value_weight": 0.2,
        "selection_margin": 0.009,
        "evaluator": "policy",
    }
