from __future__ import annotations

import math

import orbit_wars_rs


def _env(num_agents: int) -> orbit_wars_rs.VectorizedOrbitWars:
    return orbit_wars_rs.VectorizedOrbitWars(num_envs=1, num_agents=num_agents, seed=1, auto_reset=False)


def test_reward_tie_at_max_steps_matches_reference() -> None:
    env = _env(2)
    env.debug_set_state(
        0,
        [
            (0, 0, 80.0, 80.0, 3.0, 30.0, 1.0, 80.0, 80.0, False),
            (1, 1, 20.0, 20.0, 3.0, 30.0, 1.0, 20.0, 20.0, False),
        ],
        [],
        [],
        angular_velocity=0.01,
        step_count=498,
        next_fleet_id=0,
        next_planet_id=2,
    )
    done, rewards = env.debug_step_one(0, [[], []])
    assert done is True
    assert rewards == [1.0, 1.0]


def test_reward_all_eliminated_matches_reference() -> None:
    env = _env(2)
    env.debug_set_state(
        0,
        [(0, -1, 80.0, 80.0, 3.0, 50.0, 1.0, 80.0, 80.0, False)],
        [],
        [],
        angular_velocity=0.01,
        step_count=1,
        next_fleet_id=0,
        next_planet_id=1,
    )
    done, rewards = env.debug_step_one(0, [[], []])
    assert done is True
    assert rewards == [-1.0, -1.0]


def test_reward_four_player_elimination_matches_reference() -> None:
    env = _env(4)
    env.debug_set_state(
        0,
        [(0, 2, 80.0, 80.0, 3.0, 40.0, 1.0, 80.0, 80.0, False)],
        [],
        [],
        angular_velocity=0.01,
        step_count=1,
        next_fleet_id=0,
        next_planet_id=1,
    )
    done, rewards = env.debug_step_one(0, [[], [], [], []])
    assert done is True
    assert rewards == [-1.0, -1.0, 1.0, -1.0]


def test_reward_includes_fleet_ships_matches_reference() -> None:
    env = _env(2)
    env.debug_set_state(
        0,
        [
            (0, 0, 80.0, 80.0, 3.0, 10.0, 1.0, 80.0, 80.0, False),
            (1, 1, 20.0, 20.0, 3.0, 30.0, 1.0, 20.0, 20.0, False),
        ],
        [(0, 0, 50.0, 30.0, 0.0, 0, 50.0)],
        [],
        angular_velocity=0.01,
        step_count=498,
        next_fleet_id=1,
        next_planet_id=2,
    )
    done, rewards = env.debug_step_one(0, [[], []])
    assert done is True
    assert rewards == [1.0, -1.0]


def test_fast_fleet_hits_planet_before_sun_matches_reference() -> None:
    env = _env(2)
    env.debug_set_state(
        0,
        [(0, 1, 62.0, 50.0, 2.0, 50.0, 1.0, 62.0, 50.0, False)],
        [(0, 0, 65.0, 50.0, math.pi, 99, 1000.0)],
        [],
        angular_velocity=0.0,
        step_count=1,
        next_fleet_id=1,
        next_planet_id=1,
    )
    env.debug_step_one(0, [[], []])
    planet = env.debug_get_planets(0)[0]
    assert planet[1] == 0
    assert planet[5] == 949.0
    assert env.debug_get_fleets(0) == []
