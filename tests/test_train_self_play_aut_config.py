from __future__ import annotations

import numpy as np
import pytest
import torch
from pathlib import Path

from orbit_env import ACTION_CHANNELS, MAX_PLANETS, OpponentPool, RustOrbitWarsVecEnv, SB3Opponent
from orbit_wars_rs_bootstrap import ensure_orbit_wars_rs
import train_self_play_aut as train_script


orbit_wars_rs = ensure_orbit_wars_rs()


def test_build_gen_schedule_keeps_phase_local_flags() -> None:
    phases = [
        {
            "name": "Fixed",
            "gen_count": 2,
            "opponents": ["noop", "starter"],
            "num_players": 4,
            "mix_opponents_per_episode": False,
            "learner_seat_mode": "fixed_0",
        },
        {
            "name": "Mixed",
            "gen_count": 1,
            "opponents": ["noop", "starter"],
            "num_players": 4,
            "mix_opponents_per_episode": True,
            "learner_seat_mode": "random_0_1",
        },
    ]

    schedule = train_script.build_gen_schedule(phases)

    assert schedule[0]["opponent_spec"] == "noop"
    assert schedule[1]["opponent_spec"] == "starter"
    assert schedule[0]["mix_opponents_per_episode"] is False
    assert schedule[0]["learner_seat_mode"] == "fixed_0"

    assert schedule[2]["opponent_spec"] is None
    assert schedule[2]["opponent_specs"] == ["noop", "starter"]
    assert schedule[2]["opponent_mode"] == "mixed_phase_pool"
    assert schedule[2]["learner_seat_mode"] == "random_0_1"


def test_resolve_gen_opponent_keeps_fixed_plain_specs_as_single_callable() -> None:
    opponent_fn = train_script.resolve_gen_opponent(
        "noop",
        opponent_specs=["noop"],
        mix_opponents_per_episode=False,
        latest_model_path=None,
        current_generation=0,
        save_dir=".",
        run_name="test",
        device=torch.device("cpu"),
    )

    assert callable(opponent_fn)
    assert not isinstance(opponent_fn, OpponentPool)


def test_resolve_gen_opponent_keeps_self_pool_as_per_seat_pool() -> None:
    spec = {
        "type": "self_pool",
        "rule_agents": ["noop", "starter"],
        "rule_weight": 1.0,
    }
    opponent_fn = train_script.resolve_gen_opponent(
        spec,
        opponent_specs=[spec],
        mix_opponents_per_episode=False,
        latest_model_path=None,
        current_generation=0,
        save_dir=".",
        run_name="test",
        device=torch.device("cpu"),
    )

    assert isinstance(opponent_fn, OpponentPool)
    opponent_fn.reset_assignments(num_envs=5, num_opps=3)
    assert opponent_fn._assignments is not None
    assert opponent_fn._assignments.shape == (5, 3)


def test_mixed_phase_plain_opponents_build_top_level_pool() -> None:
    opponent_fn = train_script.resolve_gen_opponent(
        None,
        opponent_specs=["noop", "starter"],
        mix_opponents_per_episode=True,
        latest_model_path=None,
        current_generation=0,
        save_dir=".",
        run_name="test",
        device=torch.device("cpu"),
    )

    assert isinstance(opponent_fn, OpponentPool)
    labels = {entry["label"] for entry in opponent_fn.entries}
    assert labels == {"noop", "starter"}
    opponent_fn.reset_assignments(num_envs=4, num_opps=3)
    assert opponent_fn._assignments is not None
    assert opponent_fn._assignments.shape == (4, 3)


def test_mixed_phase_flattens_self_pool_and_preserves_weights() -> None:
    self_pool_spec = {
        "type": "self_pool",
        "rule_agents": ["starter"],
        "rule_weight": 2.0,
    }
    opponent_fn = train_script.resolve_gen_opponent(
        None,
        opponent_specs=["noop", self_pool_spec],
        mix_opponents_per_episode=True,
        latest_model_path=None,
        current_generation=0,
        save_dir=".",
        run_name="test",
        device=torch.device("cpu"),
    )

    assert isinstance(opponent_fn, OpponentPool)
    weights = {entry["label"]: entry["weight"] for entry in opponent_fn.entries}
    assert set(weights) == {"noop", "starter"}
    assert weights["noop"] == pytest.approx(1.0 / 3.0)
    assert weights["starter"] == pytest.approx(2.0 / 3.0)


def test_opponent_pool_close_clears_entries_and_assignments() -> None:
    class DummyOpponent:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    dummy = DummyOpponent()
    pool = OpponentPool([
        {
            "label": "dummy",
            "opponent": dummy,
            "weight": 1.0,
            "sources": ["test"],
            "deterministic": False,
        }
    ])
    pool.reset_assignments(num_envs=2, num_opps=3)

    pool.close()

    assert dummy.closed is True
    assert pool.entries == []
    assert pool._assignments is None


def test_sb3_opponent_close_drops_loaded_model_reference() -> None:
    opponent = SB3Opponent("fake_model.zip", device="cpu")
    opponent._model = object()

    opponent.close()

    assert opponent._model is None


def test_cleanup_generation_resources_closes_and_clears_cuda_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    class DummyEnv:
        def close(self) -> None:
            events.append("env.close")

    class DummyOpponent:
        def close(self) -> None:
            events.append("opponent.close")

    monkeypatch.setattr(train_script.gc, "collect", lambda: events.append("gc.collect"))
    monkeypatch.setattr(train_script, "log_cuda_memory", lambda *args, **kwargs: events.append("log_cuda_memory"))
    monkeypatch.setattr(train_script.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(train_script.torch.cuda, "empty_cache", lambda: events.append("torch.cuda.empty_cache"))

    train_script.cleanup_generation_resources(
        DummyEnv(),
        DummyOpponent(),
        device=torch.device("cuda"),
        generation=3,
    )

    assert events == ["env.close", "opponent.close", "gc.collect", "torch.cuda.empty_cache", "log_cuda_memory"]


def test_vecenv_fixed_and_random_seat_modes_use_expected_learner_indices() -> None:
    fixed = RustOrbitWarsVecEnv(
        num_envs=2,
        num_players=4,
        opponent_fn=None,
        seed=11,
        auto_reset=False,
        learner_seat_mode="fixed_0",
    )
    fixed_obs = fixed.reset()
    assert fixed_obs.shape == (2, orbit_wars_rs.OBS_DIM)
    np.testing.assert_array_equal(fixed._learner_indices, np.array([0, 0], dtype=np.int64))
    np.testing.assert_array_equal(fixed._opponent_abs_seats, np.array([[1, 2, 3], [1, 2, 3]], dtype=np.int64))
    fixed.close()

    seated = RustOrbitWarsVecEnv(
        num_envs=2,
        num_players=4,
        opponent_fn=None,
        seed=11,
        auto_reset=False,
        learner_seat_mode="random_0_1",
    )
    seated._sample_learner_seats = lambda num_envs: np.array([0, 1], dtype=np.int64)
    obs = seated.reset()

    np.testing.assert_array_equal(seated._learner_indices, np.array([0, 1], dtype=np.int64))
    np.testing.assert_array_equal(seated._opponent_abs_seats, np.array([[1, 2, 3], [0, 2, 3]], dtype=np.int64))

    learner_indices = np.array([0, 1], dtype=np.int64)
    zero_actions = np.zeros((2, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)
    seated.step_async(zero_actions)
    obs_step, rewards, dones, _ = seated.step_wait()

    raw_env = orbit_wars_rs.VectorizedOrbitWars(num_envs=2, num_agents=4, seed=11, auto_reset=False)
    raw_reset = raw_env.reset_learners(learner_indices)
    np.testing.assert_allclose(obs, np.asarray(raw_reset["obs"], dtype=np.float32), atol=1e-6)

    full_actions = np.zeros((2, 4, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)
    full_actions[np.arange(2), learner_indices] = zero_actions
    raw_step = raw_env.step_compile_train_seated(full_actions, learner_indices, learner_indices, False)

    np.testing.assert_allclose(obs_step, np.asarray(raw_step["obs"], dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(rewards, np.asarray(raw_step["reward"], dtype=np.float32), atol=1e-6)
    np.testing.assert_array_equal(dones, np.asarray(raw_step["done"], dtype=bool))
    seated.close()


def test_training_script_cli_and_metadata_defaults_snapshot() -> None:
    parser = train_script.argparse.ArgumentParser()
    parser.add_argument("--run-name", type=str, default="self_play__")
    parser.add_argument("--total-timesteps", type=int, default=train_script.STEPS_PER_GEN)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--num-players", type=int, default=2)
    parser.add_argument("--load-model", type=str, default=None)
    parser.add_argument("--start-gen", type=int, default=0)
    parser.add_argument("--n-steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--checkpoints-per-gen", type=int, default=10)
    parser.add_argument("--save-dir", type=str, default="rl/checkpoints/training_stage_1")
    parser.add_argument("--log-dir", type=str, default="rl/tensorboard")
    args = parser.parse_args([])

    assert args.run_name == "self_play__"
    assert args.total_timesteps == 2_000_000
    assert args.num_envs == 128
    assert args.num_players == 2
    assert args.n_steps == 0
    assert args.batch_size == 8192
    assert args.learning_rate == pytest.approx(2e-4)
    assert args.checkpoints_per_gen == 10
    assert args.save_dir == "rl/checkpoints/training_stage_1"
    assert args.log_dir == "rl/tensorboard"

    meta = train_script.build_checkpoint_metadata(
        run_name="self_play__",
        generation=3,
        phase_index=1,
        phase_name="phase",
        opponent_tag="starter",
        opponent_mode="fixed",
        learner_seat_mode="random_0_1",
        num_players=4,
        total_timesteps=123,
        checkpoint_kind="final",
    )
    assert meta["recommended_policy_mode"] == "stochastic"
    assert meta["source"] == "python_version/train_self_play_aut.py"
