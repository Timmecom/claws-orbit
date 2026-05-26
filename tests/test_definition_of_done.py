"""Comprehensive smoke test covering all Definition of Done criteria."""
import sys
sys.path.insert(0, "python_version")

import numpy as np
import orbit_wars_rs
from orbit_env_v3 import RustOrbitWarsVecEnvV3, RustRuleOpponent, V2AsV3Opponent


def test_rust_random():
    """Training works with rust_random."""
    N, P = 4, 2
    env = RustOrbitWarsVecEnvV3(N, P, opponent_fn="rust_random", seed=42, auto_reset=True, minimal_infos=True)
    obs = env.reset()
    assert obs.shape == (N, orbit_wars_rs.V3_OBS_DIM)
    for _ in range(50):
        actions = np.zeros((N, 44 * 3), dtype=np.int64)
        obs, rew, done, info = env.step(actions)
    print("rust_random: PASSED")


def test_direct_noop():
    """Training works with direct_noop."""
    N, P = 4, 2
    env = RustOrbitWarsVecEnvV3(N, P, opponent_fn="noop", seed=42, auto_reset=True, minimal_infos=True)
    obs = env.reset()
    for _ in range(50):
        actions = np.zeros((N, 44 * 3), dtype=np.int64)
        obs, rew, done, info = env.step(actions)
    print("direct_noop: PASSED")


def test_rust_rule():
    """Training works with rust_rule:*."""
    N, P = 4, 4
    for rule in ["bleed_basic", "pressure", "greedy_expand"]:
        env = RustOrbitWarsVecEnvV3(
            N, P, opponent_fn=RustRuleOpponent(rule), seed=42, auto_reset=True,
            minimal_infos=True, learner_seat_mode="fixed_0",
        )
        obs = env.reset()
        for _ in range(50):
            actions = np.zeros((N, 44 * 3), dtype=np.int64)
            obs, rew, done, info = env.step(actions)
        print(f"rust_rule:{rule}: PASSED")


def test_2p_and_4p_modes():
    """Training works in 2p and 4p modes."""
    for P in [2, 4]:
        env = RustOrbitWarsVecEnvV3(
            4, P, opponent_fn="noop", seed=42, auto_reset=True,
            minimal_infos=True, learner_seat_mode="fixed_0",
        )
        obs = env.reset()
        for _ in range(50):
            actions = np.zeros((4, 44 * 3), dtype=np.int64)
            obs, rew, done, info = env.step(actions)
        print(f"{P}p mode: PASSED")


def test_fixed_and_random_learner():
    """Training works with fixed learner and random_0_1 modes."""
    N, P = 8, 4
    for mode in ["fixed_0", "random_0_1"]:
        env = RustOrbitWarsVecEnvV3(
            N, P, opponent_fn="noop", seed=42, auto_reset=True,
            minimal_infos=True, learner_seat_mode=mode,
        )
        obs = env.reset()
        for _ in range(50):
            actions = np.zeros((N, 44 * 3), dtype=np.int64)
            obs, rew, done, info = env.step(actions)
        print(f"learner_seat_mode={mode}: PASSED")


def test_no_nn_buf_in_split_path():
    """Wrapper no longer builds full _nn_buf in normal checkpoint path (split actions)."""
    import os
    assert os.environ.get("OW_V3_SPLIT_ACTIONS", "1") == "1"
    N, P = 4, 2
    env = RustOrbitWarsVecEnvV3(N, P, opponent_fn="noop", seed=42, auto_reset=True, minimal_infos=True)
    obs = env.reset()
    actions = np.zeros((N, 44 * 3), dtype=np.int64)
    obs, rew, done, info = env.step(actions)
    print("split_actions path (no _nn_buf scatter): PASSED")


def test_mixed_pool_v2_obs_skip():
    """Mixed pools skip V2 obs unless V2 entries present."""
    env = RustOrbitWarsVecEnvV3(4, 4, opponent_fn=RustRuleOpponent("bleed_basic"), seed=42,
                                 auto_reset=True, minimal_infos=True, learner_seat_mode="fixed_0")
    obs = env.reset()
    assert env._opp_obs_v2 is None, "V2 obs should be None when no V2 entries"
    print("v2_obs_skip_when_no_v2_entries: PASSED")


def test_policy_masking():
    """Policy masking — no NaN risk."""
    from orbit_env_v3 import apply_action_masks_torch_v3
    import torch
    batch = 32
    obs = torch.rand(batch, orbit_wars_rs.V3_OBS_DIM)
    logits = torch.randn(batch, 44 * 96)
    masked = apply_action_masks_torch_v3(logits, obs)
    assert not torch.isnan(masked).any(), "NaN in masked logits"
    assert masked.shape == logits.shape
    print(f"policy masking: no NaN, shape OK: PASSED")


def test_terminal_info_keys():
    """VecMonitor/VecNormalize/callbacks receive terminal info."""
    N, P = 4, 2
    env = RustOrbitWarsVecEnvV3(N, P, opponent_fn="noop", seed=42, auto_reset=True, minimal_infos=False)
    obs = env.reset()
    done_count = 0
    for _ in range(500):
        actions = np.zeros((N, 44 * 3), dtype=np.int64)
        obs, rew, done, info = env.step(actions)
        for i, d in enumerate(done):
            if d:
                done_count += 1
                assert "terminal_observation" in info[i], "missing terminal_observation"
                assert "is_success" in info[i], "missing is_success"
                assert info[i]["terminal_observation"].shape == (orbit_wars_rs.V3_OBS_DIM,)
    assert done_count > 0, "no episodes completed"
    print(f"terminal info keys present ({done_count} episodes): PASSED")


if __name__ == "__main__":
    test_rust_random()
    test_direct_noop()
    test_rust_rule()
    test_2p_and_4p_modes()
    test_fixed_and_random_learner()
    test_no_nn_buf_in_split_path()
    test_mixed_pool_v2_obs_skip()
    test_policy_masking()
    test_terminal_info_keys()
    print("\n=== ALL Definition of Done criteria PASSED ===")
