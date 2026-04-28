from __future__ import annotations

import numpy as np
import pytest

import orbit_wars_rs


OBS_EPS = 1e-6


def _assert_obs_bounds(arr: np.ndarray, label: str) -> None:
    arr = np.asarray(arr, dtype=np.float32)
    assert arr.size > 0, f"{label}: empty observation array"
    assert np.isfinite(arr).all(), f"{label}: found non-finite values"
    lo = float(arr.min())
    hi = float(arr.max())
    assert lo >= -1.0 - OBS_EPS, f"{label}: min {lo} fell below -1"
    assert hi <= 1.0 + OBS_EPS, f"{label}: max {hi} exceeded 1"


def _random_dense_actions(
    rng: np.random.Generator, num_envs: int, num_agents: int
) -> np.ndarray:
    actions = np.empty(
        (num_envs, num_agents, orbit_wars_rs.MAX_PLANETS, 3), dtype=np.float32
    )
    actions[..., 0] = rng.integers(0, 2, size=actions[..., 0].shape)
    actions[..., 1] = rng.integers(
        0, orbit_wars_rs.TARGET_INDEX_DIM, size=actions[..., 1].shape
    )
    actions[..., 2] = rng.integers(0, 4, size=actions[..., 2].shape)
    return actions


@pytest.mark.parametrize("num_agents", [2, 4])
def test_obs_bounds_reset_learner_and_step_compile_stress(num_agents: int) -> None:
    num_envs = 6
    steps = 30

    for learner_idx in range(num_agents):
        rng = np.random.default_rng(10_000 + 100 * num_agents + learner_idx)
        env = orbit_wars_rs.VectorizedOrbitWars(
            num_envs=num_envs,
            num_agents=num_agents,
            seed=1_000 + 10 * num_agents + learner_idx,
            auto_reset=False,
        )

        result = env.reset_learner(learner_idx)
        _assert_obs_bounds(result["obs"], f"reset_learner obs ({num_agents}p seat {learner_idx})")
        _assert_obs_bounds(
            result["opp_obs"], f"reset_learner opp_obs ({num_agents}p seat {learner_idx})"
        )

        for step in range(steps):
            result = env.step_compile(
                _random_dense_actions(rng, num_envs, num_agents),
                learner_idx=learner_idx,
            )
            _assert_obs_bounds(
                result["obs"],
                f"step_compile obs ({num_agents}p seat {learner_idx} step {step})",
            )
            _assert_obs_bounds(
                result["opp_obs"],
                f"step_compile opp_obs ({num_agents}p seat {learner_idx} step {step})",
            )


@pytest.mark.parametrize("num_agents", [2, 4])
def test_obs_bounds_legacy_reset_and_step_stress(num_agents: int) -> None:
    num_envs = 4
    steps = 20
    env = orbit_wars_rs.VectorizedOrbitWars(
        num_envs=num_envs,
        num_agents=num_agents,
        seed=2_000 + num_agents,
        auto_reset=False,
    )

    obs = np.asarray(env.reset(), dtype=np.float32)
    _assert_obs_bounds(obs, f"legacy reset obs ({num_agents}p)")

    noops = np.zeros((num_envs, num_agents, orbit_wars_rs.ACTION_DIM), dtype=np.float64)
    for step in range(steps):
        result = env.step(noops)
        _assert_obs_bounds(result["obs"], f"legacy step obs ({num_agents}p step {step})")


def test_obs_bounds_constant_contract() -> None:
    assert orbit_wars_rs.OBS_DIM == 2929
    assert orbit_wars_rs.MAX_PLANETS == 44
    assert orbit_wars_rs.PLANET_FEATS == 33
    assert orbit_wars_rs.GLOBAL_FEATS == 25
