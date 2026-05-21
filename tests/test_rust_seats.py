"""Test Rust-side learner seat management."""
import numpy as np
import orbit_wars_rs


def test_fixed_0_seat():
    N = 8
    P = 4
    env = orbit_wars_rs.VectorizedOrbitWarsV3(N, P, auto_reset=True)
    env.set_learner_seat_mode("fixed_0")
    indices = np.asarray(env.get_learner_indices(), dtype=np.int64)
    assert np.all(indices == 0), f"expected all 0, got {indices}"
    print("fixed_0 seat mode: PASSED")


def test_random_01_seat():
    N = 1000
    P = 4
    env = orbit_wars_rs.VectorizedOrbitWarsV3(N, P, auto_reset=True)
    env.set_learner_seat_mode("random_0_1")
    all_done = np.ones(N, dtype=bool)
    indices = np.asarray(env.resample_done_seats(all_done), dtype=np.int64)
    assert set(indices.tolist()).issubset({0, 1}), f"expected only 0/1, got unique={np.unique(indices)}"
    count_0 = int((indices == 0).sum())
    count_1 = int((indices == 1).sum())
    ratio_0 = count_0 / N
    print(f"random_0_1: {count_0} zeros, {count_1} ones, ratio_0={ratio_0:.3f}")
    assert 0.35 < ratio_0 < 0.65, f"distribution too skewed: ratio_0={ratio_0}"
    print("random_0_1 seat mode: PASSED")


def test_resample_done_only():
    N = 8
    P = 4
    env = orbit_wars_rs.VectorizedOrbitWarsV3(N, P, auto_reset=True)
    env.set_learner_seat_mode("random_0_1")
    # Sample initial seats
    all_done = np.ones(N, dtype=bool)
    initial = np.asarray(env.resample_done_seats(all_done), dtype=np.int64)
    # Only resample env 3
    partial_done = np.zeros(N, dtype=bool)
    partial_done[3] = True
    next_seats = np.asarray(env.resample_done_seats(partial_done), dtype=np.int64)
    # Envs other than 3 should keep their seats
    for i in range(N):
        if i != 3:
            assert next_seats[i] == initial[i], f"env {i} seat changed from {initial[i]} to {next_seats[i]}"
    print("resample_done_only: PASSED")


def test_set_learner_indices():
    N = 4
    P = 4
    env = orbit_wars_rs.VectorizedOrbitWarsV3(N, P, auto_reset=True)
    custom = np.array([0, 1, 0, 1], dtype=np.int64)
    env.set_learner_indices_from_array(custom)
    result = np.asarray(env.get_learner_indices(), dtype=np.int64)
    assert np.array_equal(result, custom), f"expected {custom}, got {result}"
    print("set_learner_indices: PASSED")


def test_wrapper_rust_seats():
    """Test Python wrapper uses Rust seats properly."""
    import sys
    sys.path.insert(0, "python_version")
    from orbit_env_v3 import RustOrbitWarsVecEnvV3
    N = 8
    P = 4
    env = RustOrbitWarsVecEnvV3(
        num_envs=N,
        num_players=P,
        opponent_fn="noop",
        seed=42,
        auto_reset=True,
        learner_seat_mode="random_0_1",
        minimal_infos=True,
    )
    obs = env.reset()
    assert obs.shape == (N, int(orbit_wars_rs.V3_OBS_DIM))
    for _ in range(50):
        actions = np.zeros((N, 44 * 3), dtype=np.int64)
        obs, rewards, dones, infos = env.step(actions)
    print("wrapper with rust seats (random_0_1): PASSED")

    # Test fixed_0
    env2 = RustOrbitWarsVecEnvV3(
        num_envs=N,
        num_players=P,
        opponent_fn="noop",
        seed=42,
        auto_reset=True,
        learner_seat_mode="fixed_0",
        minimal_infos=True,
    )
    obs2 = env2.reset()
    for _ in range(50):
        actions = np.zeros((N, 44 * 3), dtype=np.int64)
        obs2, rewards2, dones2, infos2 = env2.step(actions)
    print("wrapper with rust seats (fixed_0): PASSED")


if __name__ == "__main__":
    test_fixed_0_seat()
    test_random_01_seat()
    test_resample_done_only()
    test_set_learner_indices()
    test_wrapper_rust_seats()
    print("\nAll Rust seat tests PASSED")
