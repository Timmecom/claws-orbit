from __future__ import annotations

import math

import numpy as np
import pytest

import orbit_wars_rs


@pytest.mark.parametrize("omega", [0.025, 0.05])
@pytest.mark.parametrize("radius", [15.0, 25.0, 40.0])
def test_intercept_tracks_orbiting_target(omega: float, radius: float) -> None:
    env = orbit_wars_rs.VectorizedOrbitWars(num_envs=1, num_agents=2, seed=5, auto_reset=False)
    target_x = orbit_wars_rs.CENTER + radius
    env.debug_set_state(
        0,
        planets=[
            (0, 0, 15.0, 50.0, 3.0, 120.0, 0.0, 15.0, 50.0, False),
            (1, -1, target_x, 50.0, 2.0, 5.0, 1.0, target_x, 50.0, False),
        ],
        fleets=[],
        comets=[],
        angular_velocity=omega,
        step_count=0,
        next_fleet_id=0,
        next_planet_id=2,
    )

    nn = np.zeros((1, 2, orbit_wars_rs.MAX_PLANETS, 3), dtype=np.float32)
    nn[0, 0, 0] = (1.0, float(orbit_wars_rs.MAX_PLANETS), 3.0)
    env.step_compile(nn, learner_idx=0)

    zero = np.zeros_like(nn)
    landed = False
    for _ in range(40):
        env.step_compile(zero, learner_idx=0)
        planets = env.debug_get_planets(0)
        target = next(p for p in planets if p[0] == 1)
        if target[1] == 0:
            landed = True
            break

    assert landed, f"fleet never intercepted orbiting target for omega={omega}, radius={radius}"
