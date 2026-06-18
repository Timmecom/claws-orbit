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
        num_candidates=5,
        num_rollouts=1,
        rollout_horizon=50,
        rollout_type=0,
        mcts_seed=42,
        opponent_agent="bleed_03h",
        rollout_agents=["bleed_03h"],
        rollout_aggregate="min",
        use_learned_value=True,
        immediate_value_weight=0.35,
        candidate_rule_agents=[],
        selection_margin=0.0,
        evaluator="policy",
        value_policy_kwargs={},
        value_state_filename="win_value.pt",
        heuristic_profile_filename="heuristic_profile.json",
        has_policy_4p=False,
        policy_4p_kwargs={},
        policy_4p_filename="policy_4p.pth",
    )
    kwargs.update(overrides)
    return _render_main_adv_2(**kwargs)


def test_package_adv_2_renders_learned_value_path() -> None:
    source = _render()

    assert "USE_LEARNED_VALUE = True" in source
    assert "v32_candidate_observations" in source
    assert "predict_win_proba" in source
    compile(source, "main.py", "exec")


def test_package_adv_2_renders_ordered_rule_list() -> None:
    source = _render(candidate_rule_agents=["producer", "penguin"])

    assert "CANDIDATE_RULE_AGENT = ['producer', 'penguin']" in source
    # The Rust boundary receives a comma-separated string, order preserved.
    assert 'CANDIDATE_RULE_AGENT_ARG = ",".join(CANDIDATE_RULE_AGENT)' in source
    ns: dict = {}
    exec(  # noqa: S102 - rendered template constants only
        "\n".join(
            line
            for line in source.splitlines()
            if line.startswith("CANDIDATE_RULE_AGENT")
        ),
        ns,
    )
    assert ns["CANDIDATE_RULE_AGENT_ARG"] == "producer,penguin"
    compile(source, "main.py", "exec")


def test_package_adv_2_renders_rollout_agents_and_aggregate() -> None:
    source = _render(rollout_agents=["penguin", "producer", "noop"], rollout_aggregate="min")

    assert "ROLLOUT_AGENT = ['penguin', 'producer', 'noop']" in source
    assert 'ROLLOUT_AGENT_ARG = ",".join(ROLLOUT_AGENT)' in source
    assert "ROLLOUT_AGGREGATE = 'min'" in source
    assert "rollout_agent=ROLLOUT_AGENT_ARG" in source
    assert "rollout_aggregate=ROLLOUT_AGGREGATE" in source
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


def test_package_adv_2_defaults_omit_4p_policy() -> None:
    source = _render()

    assert "HAS_POLICY_4P = False" in source
    compile(source, "main.py", "exec")
