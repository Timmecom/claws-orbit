from __future__ import annotations

import time

import orbit_wars_rs


def test_vectorized_reset_stays_below_local_throughput_budget() -> None:
    env = orbit_wars_rs.VectorizedOrbitWars(
        num_envs=64,
        num_agents=2,
        seed=7,
        auto_reset=False,
    )

    start = time.perf_counter()
    env.reset_learner(0)
    elapsed = time.perf_counter() - start

    assert elapsed < 2.0, f"64-env reset took {elapsed:.3f}s, expected < 2.0s"
