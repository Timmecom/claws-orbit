from __future__ import annotations

import numpy as np

import orbit_wars_rs


def test_pointer_action_compiles_and_launches_expected_target() -> None:
    env = orbit_wars_rs.VectorizedOrbitWars(num_envs=1, num_agents=2, seed=7, auto_reset=False)
    env.debug_set_state(
        0,
        planets=[
            (0, 0, 10.0, 10.0, 5.0, 100.0, 0.0, 10.0, 10.0, False),
            (5, -1, 70.0, 10.0, 5.0, 10.0, 0.0, 70.0, 10.0, False),
        ],
        fleets=[],
        comets=[],
        angular_velocity=0.0,
        step_count=0,
        next_fleet_id=0,
        next_planet_id=6,
    )

    nn_actions = np.zeros((1, 2, orbit_wars_rs.MAX_PLANETS, 3), dtype=np.float32)
    nn_actions[0, 0, 0] = (1.0, float(orbit_wars_rs.MAX_PLANETS), 2.0)

    env.step_compile(nn_actions, learner_idx=0)
    fleets_after = env.debug_get_fleets(0)

    assert len(fleets_after) == 1
    fleet = fleets_after[0]
    assert fleet[1] == 0
    assert fleet[5] == 0
    assert fleet[6] == 75.0
