from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

THIS_DIR = Path(__file__).resolve().parent
PYTHON_DIR = THIS_DIR.parent / "python_version"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from orbit_env_v3 import (  # noqa: E402
    MASK_FILL_VALUE,
    OrbitWarsActionDistributionV3,
    OrbitWarsActionDistributionV3_1,
    V3_ACTION_CHANNELS,
    V3_ACTION_LOGITS_PER_PLANET,
    V3_LAUNCH_CHOICES,
    V3_MAX_NORMAL_PLANETS,
    V3_SHIP_BUCKETS,
    V3_TARGET_INDEX_DIM,
    V3_1_ACTION_CHANNELS,
    V3_1_ACTION_LOGITS_PER_PLANET,
    V3_1_LAUNCH_CHOICES,
)


def _expected_average(per_row: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
    active = active_mask.detach().float()
    return (per_row * active).sum(dim=1) / active.sum(dim=1).clamp(min=1.0)


def test_v3_log_prob_and_entropy_average_only_active_rows() -> None:
    batch = 2
    logits = torch.zeros(batch, V3_MAX_NORMAL_PLANETS, V3_ACTION_LOGITS_PER_PLANET)
    logits[:, 1:, 1:V3_LAUNCH_CHOICES] = MASK_FILL_VALUE
    logits[:, 1:, V3_LAUNCH_CHOICES:V3_LAUNCH_CHOICES + V3_TARGET_INDEX_DIM] = MASK_FILL_VALUE
    logits[:, 1:, V3_LAUNCH_CHOICES] = 0.0
    logits[:, 1:, V3_LAUNCH_CHOICES + V3_TARGET_INDEX_DIM:] = MASK_FILL_VALUE
    logits[:, 1:, V3_LAUNCH_CHOICES + V3_TARGET_INDEX_DIM] = 0.0

    dist = OrbitWarsActionDistributionV3().proba_distribution(logits.reshape(batch, -1))
    actions = torch.zeros(batch, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS)
    actions[:, 0, 0] = 2.0
    actions = actions.reshape(batch, -1)

    acts = actions.reshape(batch, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS).long()
    per_row_log_prob = (
        dist.launch_dist.log_prob(acts[:, :, 0])
        + dist.target_dist.log_prob(acts[:, :, 1])
        + dist.pct_dist.log_prob(acts[:, :, 2])
    )
    per_row_entropy = (
        dist.launch_dist.entropy()
        + dist.target_dist.entropy()
        + dist.pct_dist.entropy()
    )
    active_mask = torch.zeros(batch, V3_MAX_NORMAL_PLANETS, dtype=torch.bool)
    active_mask[:, 0] = True

    assert torch.allclose(dist._active_planet_mask, active_mask.float())
    assert torch.allclose(dist.log_prob(actions), _expected_average(per_row_log_prob, active_mask))
    assert torch.allclose(dist.entropy(), _expected_average(per_row_entropy, active_mask))


def test_v31_log_prob_and_entropy_average_only_active_rows() -> None:
    batch = 2
    logits = torch.zeros(batch, V3_MAX_NORMAL_PLANETS, V3_1_ACTION_LOGITS_PER_PLANET)
    logits[:, 2:, 1:V3_1_LAUNCH_CHOICES] = MASK_FILL_VALUE
    logits[:, 2:, V3_1_LAUNCH_CHOICES:V3_1_LAUNCH_CHOICES + V3_TARGET_INDEX_DIM] = MASK_FILL_VALUE
    logits[:, 2:, V3_1_LAUNCH_CHOICES] = 0.0

    dist = OrbitWarsActionDistributionV3_1().proba_distribution(logits.reshape(batch, -1))
    actions = torch.zeros(batch, V3_MAX_NORMAL_PLANETS, V3_1_ACTION_CHANNELS)
    actions[:, :2, 0] = 1.0
    actions = actions.reshape(batch, -1)

    acts = actions.reshape(batch, V3_MAX_NORMAL_PLANETS, V3_1_ACTION_CHANNELS).long()
    per_row_log_prob = (
        dist.launch_dist.log_prob(acts[:, :, 0])
        + dist.target_dist.log_prob(acts[:, :, 1])
    )
    per_row_entropy = dist.launch_dist.entropy() + dist.target_dist.entropy()
    active_mask = torch.zeros(batch, V3_MAX_NORMAL_PLANETS, dtype=torch.bool)
    active_mask[:, :2] = True

    assert torch.allclose(dist._active_planet_mask, active_mask.float())
    assert torch.allclose(dist.log_prob(actions), _expected_average(per_row_log_prob, active_mask))
    assert torch.allclose(dist.entropy(), _expected_average(per_row_entropy, active_mask))


def test_option2_scale_is_independent_of_duplicate_active_rows() -> None:
    one_active = torch.zeros(1, V3_MAX_NORMAL_PLANETS, V3_1_ACTION_LOGITS_PER_PLANET)
    many_active = one_active.clone()
    one_active[:, 1:, 1:V3_1_LAUNCH_CHOICES] = MASK_FILL_VALUE
    many_active[:, 20:, 1:V3_1_LAUNCH_CHOICES] = MASK_FILL_VALUE

    action = torch.zeros(1, V3_MAX_NORMAL_PLANETS, V3_1_ACTION_CHANNELS)
    action[:, :, 0] = 1.0
    action = action.reshape(1, -1)

    dist_one = OrbitWarsActionDistributionV3_1().proba_distribution(one_active.reshape(1, -1))
    dist_many = OrbitWarsActionDistributionV3_1().proba_distribution(many_active.reshape(1, -1))

    assert dist_one._n_active_planets.item() == pytest.approx(1.0)
    assert dist_many._n_active_planets.item() == pytest.approx(20.0)
    assert dist_one.log_prob(action).item() == pytest.approx(dist_many.log_prob(action).item())
    assert dist_one.entropy().item() == pytest.approx(dist_many.entropy().item())
