from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from gymnasium import spaces

THIS_DIR = Path(__file__).resolve().parent
PYTHON_DIR = THIS_DIR.parent / "python_version"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from orbit_env_v3 import OrbitWarsTransformerPolicyV3_2, V3_1_ACTION_DIM, V3_OBS_DIM  # noqa: E402
from train_v3 import (  # noqa: E402
    WinValueEpisodeCollectorCallback,
    WinValueReplayBuffer,
    train_win_value_head,
)


class _Logger:
    def record(self, *_args, **_kwargs) -> None:
        pass


def _policy() -> OrbitWarsTransformerPolicyV3_2:
    obs_space = spaces.Box(low=-1.0, high=1.0, shape=(V3_OBS_DIM,), dtype=np.float32)
    action_space = spaces.Box(low=0.0, high=1.0, shape=(V3_1_ACTION_DIM,), dtype=np.float32)
    return OrbitWarsTransformerPolicyV3_2(
        obs_space,
        action_space,
        lr_schedule=lambda _: 1e-4,
        d_model=16,
        nhead=4,
        num_layers=1,
    )


def test_win_value_replay_buffer_stores_smoothed_episode_targets() -> None:
    replay = WinValueReplayBuffer(capacity=3)
    episode_a = [np.full(V3_OBS_DIM, 1.0, dtype=np.float32), np.full(V3_OBS_DIM, 2.0, dtype=np.float32)]
    episode_b = [np.full(V3_OBS_DIM, 3.0, dtype=np.float32), np.full(V3_OBS_DIM, 4.0, dtype=np.float32)]

    replay.add_episode(episode_a, 0.95, num_players=2)
    replay.add_episode(episode_b, 0.05, num_players=4)

    assert len(replay) == 3
    assert replay.total_added == 4

    obs, targets = replay.sample(8, np.random.default_rng(0))
    assert obs.shape == (3, V3_OBS_DIM)
    assert targets.shape == (3, 1)
    rounded = np.round(targets.reshape(-1), 2)
    assert np.all(np.isclose(rounded, 0.05) | np.isclose(rounded, 0.95))


def test_win_value_collector_labels_completed_episodes_from_is_success() -> None:
    replay = WinValueReplayBuffer(capacity=16)
    callback = WinValueEpisodeCollectorCallback(replay, label_smoothing=0.05, default_num_players=4)
    callback._episodes = [[] for _ in range(2)]
    algo = SimpleNamespace(_last_obs=np.stack([
        np.full(V3_OBS_DIM, 1.0, dtype=np.float32),
        np.full(V3_OBS_DIM, 2.0, dtype=np.float32),
    ]))
    callback.locals = {
        "self": algo,
        "dones": np.array([True, True]),
        "rewards": np.array([-1.0, 1.0], dtype=np.float32),
        "infos": [{"is_success": True, "mode": "2p"}, {"is_success": False, "mode": "4p"}],
    }

    assert callback._on_step()
    _, targets = replay.sample(16, np.random.default_rng(1))
    rounded = np.round(targets.reshape(-1), 2)
    assert np.any(np.isclose(rounded, 0.05))
    assert np.any(np.isclose(rounded, 0.95))
    assert callback.completed_episodes == 2


def test_win_value_aux_training_updates_head_only_when_trunk_is_frozen() -> None:
    torch.manual_seed(0)
    policy = _policy()
    model = SimpleNamespace(policy=policy, device=torch.device("cpu"), logger=_Logger())
    replay = WinValueReplayBuffer(capacity=32)
    replay.add_episode(
        [np.random.default_rng(0).normal(size=V3_OBS_DIM).astype(np.float32) for _ in range(16)],
        0.95,
        num_players=4,
    )
    replay.add_episode(
        [np.random.default_rng(1).normal(size=V3_OBS_DIM).astype(np.float32) for _ in range(16)],
        0.05,
        num_players=4,
    )

    before = {name: param.detach().clone() for name, param in policy.named_parameters()}
    metrics = train_win_value_head(
        model,
        replay,
        updates=3,
        batch_size=8,
        learning_rate=1e-3,
        min_buffer_size=1,
        freeze_trunk=True,
    )

    changed = [name for name, param in policy.named_parameters() if not torch.allclose(before[name], param.detach())]
    assert metrics["loss"] > 0.0
    assert 0.0 <= metrics["brier"] <= 1.0
    assert 0.0 <= metrics["ece"] <= 1.0
    assert metrics["two_player_rate"] == 0.0
    assert changed
    assert all(name.startswith("win_value_net.") for name in changed)
