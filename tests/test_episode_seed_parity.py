from __future__ import annotations

from types import SimpleNamespace

import pytest

from conftest import assert_planet_lists_equal, make_config, orbit_wars_rs, py_orbit


def _init_python_episode(seed: int, num_agents: int):
    state = [
        SimpleNamespace(
            observation=SimpleNamespace(step=0),
            action=[],
            reward=0,
            status="ACTIVE",
        )
        for _ in range(num_agents)
    ]
    env = SimpleNamespace(configuration=make_config(), done=False, info={})
    env.configuration.seed = seed
    py_orbit.interpreter(state, env)
    return state[0].observation


@pytest.mark.parametrize("num_agents", [2, 4])
@pytest.mark.parametrize("seed", [0, 1, 2, 7, 42, 349])
def test_reset_matches_python_reference_for_same_episode_seed(seed: int, num_agents: int) -> None:
    env = orbit_wars_rs.VectorizedOrbitWars(
        num_envs=1,
        num_agents=num_agents,
        seed=seed,
        auto_reset=False,
    )
    py_obs = _init_python_episode(seed, num_agents)

    assert int(env.debug_episode_seed(0)) == seed
    assert env.debug_next_fleet_id(0) == int(py_obs.next_fleet_id)
    assert env.debug_angular_velocity(0) == pytest.approx(float(py_obs.angular_velocity), abs=1e-12)

    rs_planets = list(env.debug_get_planets(0))
    assert_planet_lists_equal(rs_planets, py_obs.planets, tol=1e-12, context=f"seed={seed} players={num_agents}")

    rs_initial = [(p[0], p[7], p[8], p[4], p[6]) for p in rs_planets]
    py_initial = [(p[0], p[2], p[3], p[4], p[6]) for p in py_obs.initial_planets]
    assert rs_initial == py_initial
