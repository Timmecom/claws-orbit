from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import orbit_wars_rs
from test_agents_v1.arena_core import assemble_full_obs, resolve_competitor


def _require_checkpoint() -> str:
    checkpoint = Path("rl/checkpoints/training_stage_1/smoke5__20.zip")
    if not checkpoint.exists():
        pytest.skip(f"checkpoint not found: {checkpoint}")
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch not installed in this interpreter")
    return str(checkpoint)


def test_resolve_competitor_loads_smoke_checkpoint_and_acts() -> None:
    competitor = resolve_competitor(_require_checkpoint(), deterministic=True)
    env = orbit_wars_rs.VectorizedOrbitWars(
        num_envs=1,
        num_agents=2,
        seed=1,
        auto_reset=False,
    )
    result = env.reset_learner(0)
    obs = np.asarray(result["obs"], dtype=np.float32)
    actions = competitor.act(obs)
    assert actions.shape == (1, orbit_wars_rs.MAX_PLANETS, 3)


def test_seed_zero_watch_path_starts_from_public_seed_opening() -> None:
    competitor = resolve_competitor(_require_checkpoint(), deterministic=True)
    env = orbit_wars_rs.VectorizedOrbitWars(
        num_envs=1,
        num_agents=2,
        seed=0,
        auto_reset=False,
    )
    result = env.reset_learner(0)
    full_obs = assemble_full_obs(result, 2)

    assert int(env.debug_episode_seed(0)) == 0
    owned_ids = sorted(int(p[0]) for p in env.debug_get_planets(0) if int(p[1]) >= 0)
    assert owned_ids == [12, 15]

    seen_launch_sources: set[int] = set()
    for _step in range(15):
        actions0 = competitor.act(full_obs[:, 0])
        actions1 = competitor.act(full_obs[:, 1])
        for seat, seat_actions in enumerate((actions0, actions1)):
            compiled = env.debug_compile_nn_action_row(0, seat, seat_actions[0])
            seen_launch_sources.update(int(move[0]) for move in compiled)

        actions = np.zeros((1, 2, orbit_wars_rs.MAX_PLANETS, 3), dtype=np.float32)
        actions[:, 0] = actions0
        actions[:, 1] = actions1
        result = env.step_compile(actions, learner_idx=0)
        full_obs = assemble_full_obs(result, 2)

    assert seen_launch_sources.issubset({12, 15})


@pytest.mark.parametrize("seed", [1, 2])
def test_two_player_deterministic_self_play_stays_mirrored_through_first_comet_wave(seed: int) -> None:
    competitor = resolve_competitor(_require_checkpoint(), deterministic=True)
    env = orbit_wars_rs.VectorizedOrbitWars(
        num_envs=1,
        num_agents=2,
        seed=seed,
        auto_reset=False,
    )
    result = env.reset_learner(0)
    full_obs = assemble_full_obs(result, 2)

    for step in range(60):
        np.testing.assert_allclose(
            np.asarray(full_obs[0, 0], dtype=np.float32),
            np.asarray(full_obs[0, 1], dtype=np.float32),
            atol=1e-6,
            err_msg=f"seat symmetry broke at step {step} for seed {seed}",
        )
        actions0 = competitor.act(full_obs[:, 0])
        actions1 = competitor.act(full_obs[:, 1])
        np.testing.assert_array_equal(actions0, actions1)

        actions = np.zeros((1, 2, orbit_wars_rs.MAX_PLANETS, 3), dtype=np.float32)
        actions[:, 0] = actions0
        actions[:, 1] = actions1
        result = env.step_compile(actions, learner_idx=0)
        full_obs = assemble_full_obs(result, 2)
