from __future__ import annotations

import numpy as np

import orbit_wars_rs


def test_obs_schema_constants_and_masks() -> None:
    env = orbit_wars_rs.VectorizedOrbitWars(num_envs=2, num_agents=2, seed=3, auto_reset=False)
    result = env.reset_learner(0)

    assert orbit_wars_rs.MAX_PLANETS == 44
    assert orbit_wars_rs.PLANET_FEATS == 33
    assert orbit_wars_rs.GLOBAL_FEATS == 25
    assert orbit_wars_rs.TARGET_INDEX_DIM == 88
    assert orbit_wars_rs.OBS_DIM == 2929
    assert orbit_wars_rs.ACTION_DIM == 132

    obs = np.asarray(result["obs"], dtype=np.float32)
    assert obs.shape == (2, 2929)

    step = env.step_compile(
        np.zeros((2, 2, orbit_wars_rs.MAX_PLANETS, 3), dtype=np.float32),
        learner_idx=0,
    )
    source_mask = np.asarray(step["source_mask"], dtype=np.float32)
    target_mask = np.asarray(step["target_mask"], dtype=np.float32)
    assert source_mask.shape == (2, 44)
    assert target_mask.shape == (2, 88)
