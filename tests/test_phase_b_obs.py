from __future__ import annotations

import numpy as np

import orbit_wars_rs


def test_phase_b_obs_layout_and_activity() -> None:
    env = orbit_wars_rs.VectorizedOrbitWars(num_envs=1, num_agents=2, seed=11, auto_reset=False)
    result = env.reset_learner(0)
    obs = np.asarray(result["obs"], dtype=np.float32)

    assert obs.shape == (1, orbit_wars_rs.OBS_DIM)
    assert orbit_wars_rs.OBS_DIM == 2929

    my_block = obs[0, : orbit_wars_rs.MY_PLANET_BLOCK].reshape(
        orbit_wars_rs.MAX_PLANETS, orbit_wars_rs.PLANET_FEATS
    )
    enemy_block = obs[
        0, orbit_wars_rs.MY_PLANET_BLOCK : orbit_wars_rs.MY_PLANET_BLOCK + orbit_wars_rs.ENEMY_PLANET_BLOCK
    ].reshape(orbit_wars_rs.MAX_PLANETS, orbit_wars_rs.PLANET_FEATS)
    globals_block = obs[0, -orbit_wars_rs.GLOBAL_FEATS :]

    assert np.any(my_block[:, 0] == 1.0)
    assert np.any(enemy_block[:, 0] == 1.0)
    assert globals_block.shape == (orbit_wars_rs.GLOBAL_FEATS,)
    assert np.all(my_block[my_block[:, 0] < 0][:, 1:] == 0.0)
