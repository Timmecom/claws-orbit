from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBMISSIONS = ROOT / "submissions"
if str(SUBMISSIONS) not in sys.path:
    sys.path.insert(0, str(SUBMISSIONS))

from package_adv_2 import _render_main_adv_2  # noqa: E402


def _render(**overrides):
    kwargs = dict(
        is_v3_1=True,
        policy_kwargs={},
        candidate_policy_kwargs=[],
        candidate_policy_filenames=[],
        num_candidates=(5, 5),
        num_rollouts=1,
        rollout_horizons=(50, 50),
        rollout_type=0,
        mcts_seed=42,
        opponent_agents=("bleed_03h", "bleed_03h"),
        rollout_agent_pairs=(["bleed_03h"], ["bleed_03h"]),
        rollout_aggregate="min",
        use_learned_value=True,
        immediate_value_weights=(0.35, 0.35),
        candidate_rule_agent_pairs=([], []),
        selection_margins=(0.0, 0.0),
        use_maximum_selection=False,
        evaluators=("policy", "policy"),
        value_policy_kwargs={},
        value_state_filename="win_value.pt",
        heuristic_profile_filename="heuristic_profile.json",
        has_policy_4p=False,
        policy_4p_kwargs={},
        policy_4p_filename="policy_4p.pth",
        candidate_policy_4p_kwargs=[],
        candidate_policy_4p_filenames=[],
    )
    kwargs.update(overrides)
    return _render_main_adv_2(**kwargs)


def test_package_adv_2_renders_learned_value_path() -> None:
    source = _render()

    assert "USE_LEARNED_VALUE = True" in source
    assert "v32_candidate_observations" in source
    assert "predict_win_proba" in source
    compile(source, "main.py", "exec")


def test_package_adv_2_renders_per_mode_candidate_counts() -> None:
    source = _render(num_candidates=(3, 2))

    assert "NUM_CANDIDATES_2P = 3" in source
    assert "NUM_CANDIDATES_4P = 2" in source
    assert '"num_candidates": NUM_CANDIDATES_4P if is_4p else NUM_CANDIDATES_2P' in source
    assert 'num_candidates=int(search_config["num_candidates"])' in source
    compile(source, "main.py", "exec")


def test_package_adv_2_renders_ordered_rule_list() -> None:
    source = _render(candidate_rule_agent_pairs=(["producer", "penguin"], ["producer"]))

    assert "CANDIDATE_RULE_AGENT_2P = ['producer', 'penguin']" in source
    assert "CANDIDATE_RULE_AGENT_4P = ['producer']" in source
    # The Rust boundary receives a comma-separated string, order preserved.
    assert '"candidate_rule_agent_arg": ",".join(rule_agents)' in source
    ns: dict = {}
    exec(  # noqa: S102 - rendered template constants only
        "\n".join(
            line
            for line in source.splitlines()
            if line.startswith("CANDIDATE_RULE_AGENT") or line.startswith("EVALUATOR")
        ),
        ns,
    )
    compile(source, "main.py", "exec")


def test_package_adv_2_renders_rollout_agents_and_aggregate() -> None:
    source = _render(rollout_agent_pairs=(["penguin", "producer", "noop"], ["producer"]), rollout_aggregate="min")

    assert "ROLLOUT_AGENT_2P = ['penguin', 'producer', 'noop']" in source
    assert "ROLLOUT_AGENT_4P = ['producer']" in source
    assert "ROLLOUT_AGGREGATE = 'min'" in source
    assert 'rollout_agent=search_config["rollout_agent_arg"]' in source
    assert "rollout_aggregate=ROLLOUT_AGGREGATE" in source
    compile(source, "main.py", "exec")


def test_package_adv_2_renders_maximum_selection_flag() -> None:
    source = _render(use_maximum_selection=True)

    assert "USE_MAXIMUM_SELECTION = True" in source
    assert "def _select_max_after_first" in source
    assert "return _select_max_after_first(scores, selection_margin)" in source
    compile(source, "main.py", "exec")


def test_package_adv_2_renders_separate_4p_policy() -> None:
    source = _render(
        has_policy_4p=True,
        policy_4p_kwargs={"d_model": 128},
        policy_4p_filename="policy_4p.pth",
    )

    assert "HAS_POLICY_4P = True" in source
    assert "POLICY_KWARGS_4P = {'d_model': 128}" in source
    assert "POLICY_4P_FILENAME = 'policy_4p.pth'" in source
    assert "def _load_model_4p():" in source
    compile(source, "main.py", "exec")


def test_package_adv_2_renders_candidate_policies_and_4p_counterparts() -> None:
    source = _render(
        candidate_policy_kwargs=[{"d_model": 64}, {"d_model": 96}],
        candidate_policy_filenames=["candidate_policy_0.pth", "candidate_policy_1.pth"],
        candidate_policy_4p_kwargs=[{"d_model": 128}],
        candidate_policy_4p_filenames=["candidate_policy_4p_0.pth"],
    )

    assert "CANDIDATE_POLICY_FILES = ['candidate_policy_0.pth', 'candidate_policy_1.pth']" in source
    assert "CANDIDATE_POLICY_4P_FILES = ['candidate_policy_4p_0.pth']" in source
    assert "def _load_candidate_models(num_agents):" in source
    assert "initial_candidate_actions=" in source
    compile(source, "main.py", "exec")


def test_package_adv_2_candidate_policy_does_not_imply_4p_candidate() -> None:
    source = _render(
        candidate_policy_kwargs=[{"d_model": 64}],
        candidate_policy_filenames=["candidate_policy_0.pth"],
    )

    assert "CANDIDATE_POLICY_FILES = ['candidate_policy_0.pth']" in source
    assert "CANDIDATE_POLICY_4P_FILES = []" in source
    compile(source, "main.py", "exec")


def test_package_adv_2_defaults_omit_4p_policy() -> None:
    source = _render()

    assert "HAS_POLICY_4P = False" in source
    compile(source, "main.py", "exec")
