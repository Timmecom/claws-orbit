from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBMISSIONS = ROOT / "submissions"
if str(SUBMISSIONS) not in sys.path:
    sys.path.insert(0, str(SUBMISSIONS))

from package_adv_2 import _render_main_adv_2  # noqa: E402


def test_package_adv_2_renders_learned_value_path() -> None:
    source = _render_main_adv_2(
        is_v3_1=True,
        policy_kwargs={},
        num_candidates=5,
        num_rollouts=1,
        rollout_horizon=50,
        rollout_type=0,
        mcts_seed=42,
        opponent_agent="bleed_03h",
        use_learned_value=True,
        immediate_value_weight=0.35,
    )

    assert "USE_LEARNED_VALUE = True" in source
    assert "v32_candidate_observations" in source
    assert "predict_win_proba" in source
    compile(source, "main.py", "exec")
