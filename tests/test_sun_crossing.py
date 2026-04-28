from __future__ import annotations

import numpy as np

import orbit_wars_rs


def _make_actions(target_idx: float) -> np.ndarray:
    acts = np.zeros((1, 2, orbit_wars_rs.MAX_PLANETS, 3), dtype=np.float32)
    acts[0, 0, 0] = (1.0, target_idx, 3.0)
    return acts


def test_sun_crossing_launch_is_filtered() -> None:
    env = orbit_wars_rs.VectorizedOrbitWars(num_envs=1, num_agents=2, seed=1, auto_reset=False)
    env.debug_set_state(
        0,
        planets=[
            (0, 0, 10.0, 50.0, 3.0, 100.0, 0.0, 10.0, 50.0, False),
            (1, -1, 90.0, 50.0, 3.0, 5.0, 0.0, 90.0, 50.0, False),
        ],
        fleets=[],
        comets=[],
        angular_velocity=0.0,
        step_count=0,
        next_fleet_id=0,
        next_planet_id=2,
    )

    env.step_compile(_make_actions(float(orbit_wars_rs.MAX_PLANETS)), learner_idx=0)
    assert env.debug_get_fleets(0) == []
    assert env.debug_get_planets(0)[0][5] == 100.0


def test_non_crossing_launch_still_fires() -> None:
    env = orbit_wars_rs.VectorizedOrbitWars(num_envs=1, num_agents=2, seed=1, auto_reset=False)
    env.debug_set_state(
        0,
        planets=[
            (0, 0, 10.0, 10.0, 3.0, 100.0, 0.0, 10.0, 10.0, False),
            (1, -1, 90.0, 10.0, 3.0, 5.0, 0.0, 90.0, 10.0, False),
        ],
        fleets=[],
        comets=[],
        angular_velocity=0.0,
        step_count=0,
        next_fleet_id=0,
        next_planet_id=2,
    )

    env.step_compile(_make_actions(float(orbit_wars_rs.MAX_PLANETS)), learner_idx=0)
    fleets = env.debug_get_fleets(0)
    assert len(fleets) == 1
    assert env.debug_get_planets(0)[0][5] == 0.0
