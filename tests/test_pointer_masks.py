from __future__ import annotations

import numpy as np
import torch

import orbit_wars_rs
from orbit_env import (
    ACTION_LOGITS_PER_PLANET,
    LAUNCH_CHOICES,
    MASK_FILL_VALUE,
    MAX_PLANETS,
    OBS_DIM,
    PLANET_FEATS,
    action_legality_stats,
    apply_action_masks_torch,
    decode_action_logits_numpy,
    random_opponent,
)


def _make_obs() -> np.ndarray:
    obs = np.zeros((1, OBS_DIM), dtype=np.float32)
    planets = obs[:, : MAX_PLANETS * PLANET_FEATS].reshape(1, MAX_PLANETS, PLANET_FEATS)

    planets[0, 0, 0] = 1.0
    planets[0, 0, 2] = 1.0

    planets[0, 1, 0] = 1.0
    planets[0, 1, 3] = 1.0

    planets[0, 2, 0] = 1.0
    planets[0, 2, 2] = 1.0

    return obs


def test_pointer_masks_self_and_inactive_targets() -> None:
    obs = _make_obs()
    logits = torch.zeros((1, MAX_PLANETS * ACTION_LOGITS_PER_PLANET), dtype=torch.float32)
    masked = apply_action_masks_torch(logits, torch.from_numpy(obs)).reshape(1, MAX_PLANETS, ACTION_LOGITS_PER_PLANET)

    target_start = LAUNCH_CHOICES
    assert masked[0, 0, target_start + 0].item() == MASK_FILL_VALUE
    assert masked[0, 0, target_start + 1].item() == 0.0
    assert masked[0, 0, target_start + 5].item() == MASK_FILL_VALUE


def test_pointer_masks_illegal_sources_cannot_launch() -> None:
    obs = _make_obs()
    logits = torch.zeros((1, MAX_PLANETS * ACTION_LOGITS_PER_PLANET), dtype=torch.float32)
    masked = apply_action_masks_torch(logits, torch.from_numpy(obs)).reshape(1, MAX_PLANETS, ACTION_LOGITS_PER_PLANET)

    assert masked[0, 0, 1].item() == 0.0
    assert masked[0, 1, 1].item() == MASK_FILL_VALUE


def test_decode_action_logits_avoids_masked_targets_and_sources() -> None:
    obs = _make_obs()
    logits = np.zeros((1, MAX_PLANETS * ACTION_LOGITS_PER_PLANET), dtype=np.float32).reshape(
        1, MAX_PLANETS, ACTION_LOGITS_PER_PLANET
    )

    logits[0, 0, 1] = 5.0
    logits[0, 0, LAUNCH_CHOICES + 0] = 100.0
    logits[0, 0, LAUNCH_CHOICES + 1] = 50.0

    logits[0, 1, 1] = 100.0
    logits[0, 1, LAUNCH_CHOICES + 0] = 100.0

    actions = decode_action_logits_numpy(logits.reshape(1, -1), obs, deterministic=True).reshape(1, MAX_PLANETS, 3)

    assert actions[0, 0, 0] == 1.0
    assert actions[0, 0, 1] == 1.0
    assert actions[0, 1, 0] == 0.0


def test_random_opponent_now_produces_compilable_actions() -> None:
    env = orbit_wars_rs.VectorizedOrbitWars(num_envs=64, num_agents=2, seed=7, auto_reset=False)
    result = env.reset_learner(0)
    learner_obs = np.asarray(result["obs"], dtype=np.float32).reshape(64, 1, OBS_DIM)
    actions = random_opponent(learner_obs)
    stats = action_legality_stats(learner_obs, actions)

    assert stats["self_target_rate"] == 0.0
    assert stats["invalid_target_rate"] == 0.0
    assert stats["compiled_launches_per_step"] > 0.0
