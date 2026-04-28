from __future__ import annotations

import numpy as np

import orbit_wars_rs


def _seat_views(num_agents: int, seed: int) -> list[np.ndarray]:
    views = []
    for seat in range(num_agents):
        env = orbit_wars_rs.VectorizedOrbitWars(num_envs=1, num_agents=num_agents, seed=seed, auto_reset=False)
        result = env.reset_learner(seat)
        views.append(np.asarray(result["obs"], dtype=np.float32)[0])
    return views


def test_four_player_d2_canonicalization_matches_across_seats() -> None:
    for seed in range(10):
        views = _seat_views(4, seed)
        for i in range(1, 4):
            assert np.allclose(views[0], views[i], atol=1e-6)


def test_two_player_canonicalization_matches_across_seats() -> None:
    for seed in range(10):
        views = _seat_views(2, seed)
        assert np.allclose(views[0], views[1], atol=1e-6)
