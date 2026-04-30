from __future__ import annotations

import math

import pytest

import orbit_wars_rs


def _expected_speed(ships: float) -> float:
    return min(
        orbit_wars_rs.SHIP_SPEED,
        1.0
        + (orbit_wars_rs.SHIP_SPEED - 1.0)
        * (math.log(ships) / math.log(1000.0)) ** 1.5,
    )


@pytest.mark.parametrize("ships", [1, 2, 5, 10, 50, 100, 500, 1000])
def test_rust_fleet_speed_matches_python_formula(ships: int) -> None:
    env = orbit_wars_rs.VectorizedOrbitWars(num_envs=1, num_agents=2, seed=1, auto_reset=False)
    env.debug_set_state(
        0,
        [(0, -1, 90.0, 90.0, 1.0, 1.0, 0.0, 90.0, 90.0, False)],
        [(0, 0, 10.0, 10.0, 0.0, 0, float(ships))],
        [],
        angular_velocity=0.0,
        step_count=1,
        next_fleet_id=1,
        next_planet_id=1,
    )
    before = env.debug_get_fleets(0)[0]
    env.debug_step_one(0, [[], []])
    after = env.debug_get_fleets(0)[0]
    moved = math.hypot(float(after[2]) - float(before[2]), float(after[3]) - float(before[3]))
    assert moved == pytest.approx(_expected_speed(float(ships)), abs=1e-9)
