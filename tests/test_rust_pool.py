"""Test Rust-side opponent pool management."""
import numpy as np
import orbit_wars_rs


def test_configure_pool():
    N = 8
    P = 4
    env = orbit_wars_rs.VectorizedOrbitWarsV3(N, P, auto_reset=True)
    env.set_shaping_scale(0.02)

    # Configure a pool: 3 entries
    # (kind, weight, rule_name_idx, python_slot)
    pool_spec = [
        ("v3_checkpoint", 0.5, -1, 0),
        ("rust_rule", 0.3, 0, 1),
        ("rust_rule", 0.2, 1, 2),
    ]
    env.configure_opponent_pool(pool_spec)
    assert env.is_pool_configured()

    # Get assignments
    assignments = np.asarray(env.get_pool_assignments(), dtype=np.int32)
    assert assignments.shape == (N, P - 1), f"expected ({N}, {P-1}), got {assignments.shape}"
    assert set(assignments.flatten().tolist()).issubset({0, 1, 2}), f"unexpected assignment values: {np.unique(assignments)}"

    # Get rule_name_indices
    rule_idx = np.asarray(env.get_pool_rule_name_indices(), dtype=np.int32)
    assert rule_idx.shape == (N, P - 1)
    # Entries: 0=v3_checkpoint (rule_idx=-1), 1=rust_rule (rule_idx=0), 2=rust_rule (rule_idx=1)
    for i in range(N):
        for j in range(P - 1):
            a = assignments[i, j]
            if a == 0:
                assert rule_idx[i, j] == -1, f"v3_checkpoint should be -1, got {rule_idx[i, j]}"
            elif a == 1:
                assert rule_idx[i, j] == 0, f"rust_rule 0 should be 0, got {rule_idx[i, j]}"
            elif a == 2:
                assert rule_idx[i, j] == 1, f"rust_rule 1 should be 1, got {rule_idx[i, j]}"
    print(f"Assignments:\n{assignments}")
    print(f"Rule indices:\n{rule_idx}")
    print("configure_pool: PASSED")


def test_resample_done():
    N = 8
    P = 4
    env = orbit_wars_rs.VectorizedOrbitWarsV3(N, P, auto_reset=True)
    pool_spec = [
        ("v3_checkpoint", 0.5, -1, 0),
        ("rust_rule", 0.5, 0, 1),
    ]
    env.configure_opponent_pool(pool_spec)
    initial = np.asarray(env.get_pool_assignments(), dtype=np.int32).copy()

    # Resample only env 3
    dones = np.zeros(N, dtype=bool)
    dones[3] = True
    env.resample_done_pool_assignments(dones)
    after = np.asarray(env.get_pool_assignments(), dtype=np.int32)

    # Envs other than 3 should be unchanged
    for i in range(N):
        if i != 3:
            assert np.array_equal(after[i], initial[i]), f"env {i} changed unexpectedly"
    print("resample_done: PASSED")


def test_weight_distribution():
    N = 10000
    P = 2  # 1 opp per env
    env = orbit_wars_rs.VectorizedOrbitWarsV3(N, P, auto_reset=True)
    pool_spec = [
        ("v3_checkpoint", 0.3, -1, 0),
        ("rust_rule", 0.7, 0, 1),
    ]
    env.configure_opponent_pool(pool_spec)
    assignments = np.asarray(env.get_pool_assignments(), dtype=np.int32).flatten()
    count_0 = int((assignments == 0).sum())
    count_1 = int((assignments == 1).sum())
    ratio_0 = count_0 / N
    print(f"Weight distribution: entry_0={count_0} ({ratio_0:.3f}), entry_1={count_1} ({1-ratio_0:.3f})")
    assert 0.25 < ratio_0 < 0.35, f"expected ~0.3, got {ratio_0}"
    print("weight_distribution: PASSED")


if __name__ == "__main__":
    test_configure_pool()
    test_resample_done()
    test_weight_distribution()
    print("\nAll Rust pool tests PASSED")
