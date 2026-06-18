from __future__ import annotations

import numpy as np


def _scalar_v2_obs(env, num_envs: int, num_agents: int, obs_dim: int) -> np.ndarray:
    out = np.empty((num_envs, num_agents, obs_dim), dtype=np.float32)
    for env_idx in range(num_envs):
        for player_id in range(num_agents):
            out[env_idx, player_id] = np.asarray(
                env.debug_observation_v2(env_idx, player_id),
                dtype=np.float32,
            )
    return out


def test_debug_observations_v2_matches_scalar_after_reset(rs_module):
    num_envs = 4
    num_agents = 4
    env = rs_module.VectorizedOrbitWarsV3(
        num_envs=num_envs,
        num_agents=num_agents,
        seed=123,
        auto_reset=False,
    )
    env.reset()

    batch = np.asarray(env.debug_observations_v2(), dtype=np.float32)
    scalar = _scalar_v2_obs(env, num_envs, num_agents, int(rs_module.OBS_DIM))

    assert batch.shape == (num_envs, num_agents, int(rs_module.OBS_DIM))
    np.testing.assert_array_equal(batch, scalar)


def test_debug_observations_v2_matches_scalar_after_step(rs_module):
    num_envs = 3
    num_agents = 2
    env = rs_module.VectorizedOrbitWarsV3(
        num_envs=num_envs,
        num_agents=num_agents,
        seed=456,
        auto_reset=False,
    )
    env.reset()
    actions = np.zeros(
        (num_envs, num_agents, int(rs_module.V3_MAX_NORMAL_PLANETS), 3),
        dtype=np.float32,
    )
    env.step_compile(actions, 0)

    batch = np.asarray(env.debug_observations_v2(), dtype=np.float32)
    scalar = _scalar_v2_obs(env, num_envs, num_agents, int(rs_module.OBS_DIM))

    assert batch.shape == (num_envs, num_agents, int(rs_module.OBS_DIM))
    np.testing.assert_array_equal(batch, scalar)


def test_step_compile_eval_active_matches_step_compile_for_active_rows(rs_module):
    num_envs = 4
    num_agents = 2
    env_old = rs_module.VectorizedOrbitWarsV3(
        num_envs=num_envs,
        num_agents=num_agents,
        seed=789,
        auto_reset=False,
    )
    env_new = rs_module.VectorizedOrbitWarsV3(
        num_envs=num_envs,
        num_agents=num_agents,
        seed=789,
        auto_reset=False,
    )
    env_old.reset()
    env_new.reset()
    actions = np.zeros(
        (num_envs, num_agents, int(rs_module.V3_MAX_NORMAL_PLANETS), 3),
        dtype=np.float32,
    )
    active = np.asarray([0, 2, 3], dtype=np.int64)

    old = env_old.step_compile(actions, 0)
    new = env_new.step_compile_eval_active(actions, active, return_v2_obs=True)
    old_obs = np.empty((num_envs, num_agents, int(rs_module.V3_OBS_DIM)), dtype=np.float32)
    old_obs[:, 0] = np.asarray(old["obs"], dtype=np.float32)
    old_obs[:, 1:] = np.asarray(old["opp_obs"], dtype=np.float32)
    new_obs = np.asarray(new["obs"], dtype=np.float32)

    assert np.asarray(new["done"]).shape == (len(active),)
    assert new_obs.shape == (len(active), num_agents, int(rs_module.V3_OBS_DIM))
    np.testing.assert_array_equal(np.asarray(new["done"]), np.asarray(old["done"])[active])
    np.testing.assert_array_equal(new_obs, old_obs[active])
    assert np.asarray(new["obs_v2"], dtype=np.float32).shape == (
        len(active),
        num_agents,
        int(rs_module.OBS_DIM),
    )
