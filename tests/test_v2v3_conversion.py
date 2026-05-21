"""Test V2↔V3 action conversion parity and V2 format endpoint."""
import numpy as np
import orbit_wars_rs

def test_v2_to_v3_conversion_parity():
    np.random.seed(42)
    for _ in range(1000):
        launch = np.random.choice([0.0, 1.0])
        target = float(np.random.randint(0, 88))
        bucket = float(np.random.randint(0, 4))
        rust_v3 = orbit_wars_rs.convert_v2_action_to_v3(launch, target, bucket)
        py_launch = 2.0 if launch >= 0.5 else 0.0
        py_target = target
        py_bucket = np.clip(bucket + 1.0, 1.0, 4.0)
        assert rust_v3[0] == py_launch, f"launch mismatch: {rust_v3[0]} vs {py_launch}"
        assert rust_v3[1] == py_target, f"target mismatch: {rust_v3[1]} vs {py_target}"
        assert rust_v3[2] == py_bucket, f"bucket mismatch: {rust_v3[2]} vs {py_bucket}"
    print("V2->V3 conversion: 1000/1000 match")


def test_v3_to_v2_conversion_parity():
    np.random.seed(42)
    for _ in range(1000):
        launch_mode = float(np.random.choice([0, 1, 2]))
        target = float(np.random.randint(0, 88))
        bucket = float(np.random.randint(0, 5))
        rust_v2 = orbit_wars_rs.convert_v3_action_to_v2(launch_mode, target, bucket)
        py_launch = 1.0 if launch_mode > 0 else 0.0
        py_target = target
        py_bucket = np.clip(bucket - 1.0, 0.0, 3.0)
        assert rust_v2[0] == py_launch, f"launch mismatch: {rust_v2[0]} vs {py_launch}"
        assert rust_v2[1] == py_target
        assert rust_v2[2] == py_bucket, f"bucket mismatch: {rust_v2[2]} vs {py_bucket}"
    print("V3->V2 conversion: 1000/1000 match")


def test_v2_format_in_multi_rule_endpoint():
    N = 4
    P = 4
    env = orbit_wars_rs.VectorizedOrbitWarsV3(N, P, auto_reset=True)
    env.set_shaping_scale(0.02)
    env.reset_learner(0)
    MNP = int(orbit_wars_rs.V3_MAX_NORMAL_PLANETS)
    num_opps = P - 1
    learner_actions = np.zeros((N, MNP, 3), dtype=np.float32)
    opp_actions = np.zeros((N, num_opps, MNP, 3), dtype=np.float32)
    learner_indices = np.zeros(N, dtype=np.int64)
    rule_names = ["bleed_basic"]
    rule_name_indices = np.full((N, num_opps), -1, dtype=np.int32)
    rule_name_indices[0, :] = -2  # V2 format
    rule_name_indices[1, :] = -2  # V2 format
    rule_name_indices[2, :] = 0   # bleed_basic
    # env 3 stays at -1 (V3 NN)

    result = env.step_compile_train_seated_with_multi_rule_opponents(
        learner_actions, opp_actions, rule_name_indices, learner_indices,
        rule_names, None, False,
    )
    obs_out = np.asarray(result["obs"], dtype=np.float32)
    assert obs_out.shape == (N, orbit_wars_rs.V3_OBS_DIM), f"obs shape mismatch: {obs_out.shape}"
    rew = np.asarray(result["reward"], dtype=np.float32)
    assert rew.shape == (N,), f"reward shape mismatch: {rew.shape}"
    print(f"obs shape: {obs_out.shape}, reward: {rew}")

    for i in range(10):
        env.step_compile_train_seated_with_multi_rule_opponents(
            learner_actions, opp_actions, rule_name_indices, learner_indices,
            rule_names, None, False,
        )
    print("10 additional steps: OK")

    # Test with v2 obs return
    result_v2 = env.step_compile_train_seated_with_multi_rule_opponents(
        learner_actions, opp_actions, rule_name_indices, learner_indices,
        rule_names, None, True,
    )
    opp_obs_v2 = np.asarray(result_v2["opp_obs_v2"], dtype=np.float32)
    assert opp_obs_v2.shape == (N, num_opps, orbit_wars_rs.OBS_DIM), f"opp_obs_v2 shape: {opp_obs_v2.shape}"
    print(f"opp_obs_v2 shape: {opp_obs_v2.shape}")

    # Test with only V2 entries (no rule names)
    rule_name_indices_v2_only = np.full((N, num_opps), -2, dtype=np.int32)
    result_v2_only = env.step_compile_train_seated_with_multi_rule_opponents(
        learner_actions, opp_actions, rule_name_indices_v2_only, learner_indices,
        [], None, False,
    )
    obs_v2_only = np.asarray(result_v2_only["obs"], dtype=np.float32)
    assert obs_v2_only.shape == (N, orbit_wars_rs.V3_OBS_DIM)
    print("V2-only endpoint (no rule names): OK")

    print("V2 format in multi-rule endpoint: PASSED")


if __name__ == "__main__":
    test_v2_to_v3_conversion_parity()
    test_v3_to_v2_conversion_parity()
    test_v2_format_in_multi_rule_endpoint()
    print("\nAll V2/V3 conversion tests PASSED")
