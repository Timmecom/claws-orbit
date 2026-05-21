"""Test Rust-side episode metric accumulation and done-only emission."""
import numpy as np
import orbit_wars_rs


def test_process_step_metrics():
    N = 8
    P = 2
    env = orbit_wars_rs.VectorizedOrbitWarsV3(N, P, auto_reset=True)
    env.set_shaping_scale(0.02)
    env.reset_learner(0)
    MNP = int(orbit_wars_rs.V3_MAX_NORMAL_PLANETS)

    # Simulate 5 steps with no dones
    for step in range(5):
        metrics = np.ones((N, 5), dtype=np.uint32) * (step + 1)
        dones = np.zeros(N, dtype=bool)
        result = env.process_step_metrics(metrics, dones)
        done_idx = np.asarray(result["done_indices"])
        assert len(done_idx) == 0, f"expected no dones at step {step}, got {len(done_idx)}"

    # Now simulate a done for env 2 and env 5
    metrics = np.ones((N, 5), dtype=np.uint32) * 6
    dones = np.zeros(N, dtype=bool)
    dones[2] = True
    dones[5] = True
    result = env.process_step_metrics(metrics, dones)
    done_idx = np.asarray(result["done_indices"])
    assert list(done_idx) == [2, 5], f"expected done_indices [2, 5], got {list(done_idx)}"

    ep_metrics = np.asarray(result["episode_metrics"])
    assert ep_metrics.shape == (2, 6), f"expected (2, 6), got {ep_metrics.shape}"

    # For env 2: 6 steps total (5 non-done + 1 done step)
    # Each step had metrics = [step+1]*5
    # Steps 1..5 accumulated: sum(1..5) = 15 for each metric
    # Plus step 6: +6 for each metric = 21 total
    # steps = 6
    assert ep_metrics[0, 0] == 6.0, f"expected 6 steps, got {ep_metrics[0, 0]}"
    assert ep_metrics[0, 1] == 21.0, f"expected 21 invalid, got {ep_metrics[0, 1]}"
    print(f"Env 2 episode metrics: steps={ep_metrics[0, 0]}, invalid={ep_metrics[0, 1]}")
    print(f"Env 5 episode metrics: steps={ep_metrics[1, 0]}, invalid={ep_metrics[1, 1]}")

    # After done, accumulators for envs 2 and 5 should be reset
    # Do one more step
    metrics2 = np.ones((N, 5), dtype=np.uint32) * 10
    dones2 = np.zeros(N, dtype=bool)
    dones2[2] = True
    result2 = env.process_step_metrics(metrics2, dones2)
    done_idx2 = np.asarray(result2["done_indices"])
    assert list(done_idx2) == [2]
    ep_metrics2 = np.asarray(result2["episode_metrics"])
    # Env 2 was just reset, so this is a 1-step episode
    assert ep_metrics2[0, 0] == 1.0, f"expected 1 step after reset, got {ep_metrics2[0, 0]}"
    assert ep_metrics2[0, 1] == 10.0, f"expected 10 invalid, got {ep_metrics2[0, 1]}"
    print(f"Env 2 after reset: steps={ep_metrics2[0, 0]}, invalid={ep_metrics2[0, 1]}")
    print("process_step_metrics: PASSED")


def test_include_step_metrics_toggle():
    N = 4
    P = 2
    env = orbit_wars_rs.VectorizedOrbitWarsV3(N, P, auto_reset=True)
    assert env.include_step_metrics is True
    env.set_include_step_metrics(False)
    assert env.include_step_metrics is False
    env.set_include_step_metrics(True)
    assert env.include_step_metrics is True
    print("include_step_metrics toggle: PASSED")


def test_minimal_infos_with_rust_env():
    """Test that the Python wrapper works with minimal_infos using Rust accumulators."""
    import sys
    sys.path.insert(0, "python_version")
    from orbit_env_v3 import RustOrbitWarsVecEnvV3

    N = 4
    P = 2
    env = RustOrbitWarsVecEnvV3(
        num_envs=N,
        num_players=P,
        opponent_fn="noop",
        seed=42,
        auto_reset=True,
        minimal_infos=True,
    )
    obs = env.reset()
    for _ in range(100):
        actions = np.zeros((N, 44 * 3), dtype=np.int64)
        obs, rewards, dones, infos = env.step(actions)
        assert len(infos) == N
        for i, d in enumerate(dones):
            if d:
                assert "terminal_observation" in infos[i]
                assert "is_success" in infos[i]
    print("minimal_infos=True with Rust env: PASSED")

    # Test with full infos
    env2 = RustOrbitWarsVecEnvV3(
        num_envs=N,
        num_players=P,
        opponent_fn="noop",
        seed=42,
        auto_reset=True,
        minimal_infos=False,
    )
    obs2 = env2.reset()
    done_count = 0
    for _ in range(500):
        actions = np.zeros((N, 44 * 3), dtype=np.int64)
        obs2, rewards2, dones2, infos2 = env2.step(actions)
        for i, d in enumerate(dones2):
            if d:
                done_count += 1
                assert "terminal_observation" in infos2[i], f"missing terminal_observation"
                assert "is_success" in infos2[i], f"missing is_success"
                assert "invalid_action_rate" in infos2[i], f"missing invalid_action_rate"
                assert "no_op_rate" in infos2[i], f"missing no_op_rate"
                assert "mode" in infos2[i], f"missing mode"
    print(f"minimal_infos=False with Rust accumulators: PASSED ({done_count} episodes)")


if __name__ == "__main__":
    test_process_step_metrics()
    test_include_step_metrics_toggle()
    test_minimal_infos_with_rust_env()
    print("\nAll episode metric tests PASSED")
