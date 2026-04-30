from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from conftest import assert_planet_lists_equal, orbit_wars_rs


if importlib.util.find_spec("kaggle_environments") is None:
    pytest.skip("kaggle_environments not installed", allow_module_level=True)

from kaggle_environments import make


def _owned_ids(env: orbit_wars_rs.VectorizedOrbitWars) -> list[int]:
    return sorted(int(p[0]) for p in env.debug_get_planets(0) if int(p[1]) >= 0)


def test_first_reset_learner_keeps_constructor_episode_seed() -> None:
    env = orbit_wars_rs.VectorizedOrbitWars(num_envs=1, num_agents=2, seed=0, auto_reset=False)
    assert int(env.debug_episode_seed(0)) == 0
    assert _owned_ids(env) == [12, 15]

    result = env.reset_learner(0)

    assert int(env.debug_episode_seed(0)) == 0
    assert _owned_ids(env) == [12, 15]
    np.testing.assert_allclose(
        np.asarray(result["obs"], dtype=np.float32)[0],
        np.asarray(env.debug_observation(0, 0), dtype=np.float32),
        atol=1e-6,
    )


def test_first_reset_variants_keep_constructor_episode_seed() -> None:
    env = orbit_wars_rs.VectorizedOrbitWars(num_envs=1, num_agents=2, seed=0, auto_reset=False)
    reset_obs = np.asarray(env.reset(), dtype=np.float32)
    assert int(env.debug_episode_seed(0)) == 0
    assert reset_obs.shape == (1, 2, orbit_wars_rs.OBS_DIM)

    env = orbit_wars_rs.VectorizedOrbitWars(num_envs=1, num_agents=2, seed=0, auto_reset=False)
    learner_indices = np.array([0], dtype=np.int64)
    result = env.reset_learners(learner_indices)
    assert int(env.debug_episode_seed(0)) == 0
    np.testing.assert_allclose(
        np.asarray(result["obs"], dtype=np.float32)[0],
        np.asarray(env.debug_observation(0, 0), dtype=np.float32),
        atol=1e-6,
    )


@pytest.mark.parametrize("num_agents", [2, 4])
def test_constructor_opening_matches_local_kaggle(num_agents: int) -> None:
    seed = 0
    env = orbit_wars_rs.VectorizedOrbitWars(
        num_envs=1,
        num_agents=num_agents,
        seed=seed,
        auto_reset=False,
    )
    kaggle_env = make(
        "orbit_wars",
        configuration={"seed": seed, "actTimeout": 1.0, "agentTimeout": 60.0},
        debug=True,
    )
    kaggle_env.reset(num_agents)
    obs = kaggle_env.state[0].observation

    assert int(env.debug_episode_seed(0)) == seed
    assert env.debug_next_fleet_id(0) == int(obs["next_fleet_id"])
    assert env.debug_angular_velocity(0) == pytest.approx(float(obs["angular_velocity"]), abs=1e-12)
    assert_planet_lists_equal(
        list(env.debug_get_planets(0)),
        obs["planets"],
        tol=1e-12,
        context=f"seed={seed} players={num_agents}",
    )
    assert list(env.debug_get_initial_planets(0)) == [tuple(p) for p in obs["initial_planets"]]
