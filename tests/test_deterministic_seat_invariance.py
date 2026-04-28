from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import orbit_wars_rs
from test_agents_v1.arena_core import (
    ACTION_CHANNELS,
    MAX_PLANETS,
    assemble_full_obs,
    compute_player_scores,
    compute_winner_seats,
    resolve_competitor,
)


def _run_single_policy_seat(spec: str, *, players: int, seat: int, seed: int) -> tuple[list[tuple[int, tuple[tuple[int, int, int], ...]]], int, bool]:
    competitor = resolve_competitor(spec, deterministic=True)
    assert not competitor.needs_structured_state

    env = orbit_wars_rs.VectorizedOrbitWars(
        num_envs=1,
        num_agents=players,
        seed=seed,
        auto_reset=False,
    )
    result = env.reset_learner(0)
    full_obs = assemble_full_obs(result, players)
    trace: list[tuple[int, tuple[tuple[int, int, int], ...]]] = []

    for step in range(int(orbit_wars_rs.EPISODE_STEPS)):
        actions = np.zeros((1, players, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)
        actions[:, seat] = competitor.act(full_obs[:, seat])

        seat_actions = actions[0, seat]
        launched = np.flatnonzero(seat_actions[:, 0] > 0.5)
        if launched.size:
            trace.append(
                (
                    step,
                    tuple(
                        (int(src), int(seat_actions[src, 1]), int(seat_actions[src, 2]))
                        for src in launched
                    ),
                )
            )

        result = env.step_compile(actions, 0)
        full_obs = assemble_full_obs(result, players)
        if bool(np.asarray(result["done"], dtype=bool)[0]):
            scores = compute_player_scores(env.debug_get_planets(0), env.debug_get_fleets(0), players)
            won = seat in compute_winner_seats(scores)
            return trace, step + 1, won

    raise AssertionError("episode did not terminate within EPISODE_STEPS")


def _assert_seat_invariant_rollout(spec: str, *, players: int, seed: int) -> None:
    runs = [_run_single_policy_seat(spec, players=players, seat=seat, seed=seed) for seat in range(players)]
    base_trace, base_steps, base_won = runs[0]
    for trace, steps, won in runs[1:]:
        assert trace == base_trace
        assert steps == base_steps
        assert won == base_won


def _assert_pairwise_seat_invariant_rollout(
    spec: str,
    *,
    players: int,
    seed: int,
    pairs: list[tuple[int, int]],
) -> None:
    runs = {
        seat: _run_single_policy_seat(spec, players=players, seat=seat, seed=seed)
        for pair in pairs
        for seat in pair
    }
    for left, right in pairs:
        left_trace, left_steps, left_won = runs[left]
        right_trace, right_steps, right_won = runs[right]
        assert left_steps == right_steps
        assert left_won == right_won
        assert len(left_trace) == len(right_trace)


def test_starter_is_seat_invariant_against_noops() -> None:
    _assert_pairwise_seat_invariant_rollout(
        "starter",
        players=4,
        seed=7,
        pairs=[(0, 3), (1, 2)],
    )
    _assert_pairwise_seat_invariant_rollout(
        "starter",
        players=2,
        seed=7,
        pairs=[(0, 1)],
    )


def test_checkpoint_is_seat_invariant_against_noops_if_present() -> None:
    checkpoint = Path("rl/checkpoints/training_stage_1/smoke2_2.zip")
    if not checkpoint.exists():
        pytest.skip(f"checkpoint not found: {checkpoint}")
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch not installed in this interpreter")

    _assert_pairwise_seat_invariant_rollout(
        str(checkpoint),
        players=4,
        seed=7,
        pairs=[(0, 3), (1, 2)],
    )
