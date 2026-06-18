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
        is_v3_1=True, policy_kwargs={}, num_candidates=3, num_rollouts=1,
        rollout_horizon=50, rollout_type=0, mcts_seed=42, opponent_agent="producer",
        rollout_agents=["producer"], rollout_aggregate="min",
        use_learned_value=False, immediate_value_weight=0.1,
        candidate_rule_agents=["producer", "penguin"], selection_margin=0.007,
        evaluator="heu", value_policy_kwargs={}, value_state_filename="win_value.pt",
        heuristic_profile_filename="heuristic_profile.json",
        has_policy_4p=True, policy_4p_kwargs={"d_model": 128},
        policy_4p_filename="policy_4p.pt",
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
