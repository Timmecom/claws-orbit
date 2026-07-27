import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / "python_version"
if str(PY) not in sys.path:
    sys.path.insert(0, str(PY))

import orbit_wars_rs


P = int(orbit_wars_rs.V3_PLANET_FEATS)
N = int(orbit_wars_rs.V3_MAX_NORMAL_PLANETS)
PF = int(orbit_wars_rs.V3_PLAYER_FEATS)
QF = int(orbit_wars_rs.V3_QUADRANT_FEATS)
BF = int(orbit_wars_rs.V3_BOARDSPEC_FEATS)
EF = int(orbit_wars_rs.V3_EXPANSION_FEATS)
GF = int(orbit_wars_rs.V3_GLOBAL_FEATS)
MY = N * P
ENEMY = MY
PLAYERS = 4 * PF
QUADS = 4 * QF
BOARD = BF
EXP = int(orbit_wars_rs.V3_MAX_EXPANSION_CANDIDATES) * EF
GLOBAL_BASE = MY + ENEMY + PLAYERS + QUADS + BOARD + EXP
BOARD_BASE = MY + ENEMY + PLAYERS + QUADS


def denorm(v):
    return (float(v) + 1.0) / 2.0


def noop_actions(num_envs=1, num_agents=2):
    return np.zeros((num_envs, num_agents, N, 3), dtype=np.float32)


def _make_v3_launch(target_idx: float, bucket: float = 4.0, launch_mode: float = 2.0) -> np.ndarray:
    acts = noop_actions()
    acts[0, 0, 0] = (launch_mode, target_idx, bucket)
    return acts


def reset_obs(num_agents=2, seed=7, seat=0):
    env = orbit_wars_rs.VectorizedOrbitWarsV3(1, num_agents, seed, False)
    return np.asarray(env.reset(), dtype=np.float32)[0, seat]


def test_v3_global_slots_are_explicit_not_v2_copied():
    obs = reset_obs(num_agents=2, seed=7)
    g = obs[GLOBAL_BASE : GLOBAL_BASE + GF]
    assert denorm(g[4]) == pytest.approx(0.5, abs=1e-6)  # num_agents / 4
    assert denorm(g[5]) == pytest.approx(0.5, abs=1e-6)  # alive players / 4 at reset
    assert 0.0 <= denorm(g[6]) <= 1.0
    assert 0.0 <= denorm(g[7]) <= 1.0
    assert 0.0 <= denorm(g[8]) <= 1.0
    assert 0.0 <= denorm(g[9]) <= 1.0


def test_v3_board_clusters_match_frozen_model_sample():
    sys.path.insert(0, str(ROOT / "board_analysis"))
    from orbit_cluster_embedded_1m import classify_seed

    for seed in range(20):
        obs = reset_obs(num_agents=2, seed=seed)
        board = obs[BOARD_BASE : BOARD_BASE + BOARD]
        rust_ids = np.rint((board[:3] + 1.0) * 1.5).astype(int).tolist()
        py_ids = [
            classify_seed(seed)["clusters"][axis]["cluster"]
            for axis in ("economy", "orbit", "spatial")
        ]
        assert rust_ids == py_ids


def test_v3_board_spec_does_not_inject_seat_identity_on_symmetric_reset():
    for seed in range(40):
        obs = np.asarray(
            orbit_wars_rs.VectorizedOrbitWarsV3(1, 4, seed, False).reset(),
            dtype=np.float32,
        )[0]
        boards = [obs[seat, BOARD_BASE : BOARD_BASE + BOARD] for seat in range(4)]
        for board in boards[1:]:
            assert np.allclose(boards[0], board)


def test_v3_board_cluster_distances_are_log_clipped():
    for seed in range(20):
        obs = reset_obs(num_agents=2, seed=seed)
        board = obs[BOARD_BASE : BOARD_BASE + BOARD]
        dists = board[3:15]
        assert np.all(dists >= -1.0)
        assert np.all(dists <= 1.0)
        assert np.any(dists > -0.5), "distance block looks over-compressed, not log1p-normalized"


def test_v3_constants_are_split_from_restored_v2_constants():
    assert float(orbit_wars_rs.SHAPING_SCALE) == pytest.approx(0.002)
    assert float(orbit_wars_rs.REWARD_CLIP) == pytest.approx(1.05)
    assert float(orbit_wars_rs.V3_SHAPING_SCALE) == pytest.approx(0.2)
    assert float(orbit_wars_rs.V3_INVALID_PENALTY) == pytest.approx(0.0001)
    assert float(orbit_wars_rs.V3_REWARD_CLIP) == pytest.approx(2.0)


def test_v3_invalid_launch_modes_penalize_each_invalid_slot():
    env = orbit_wars_rs.VectorizedOrbitWarsV3(1, 2, 123, False)
    env.set_shaping_scale(0.0)
    env.reset()
    actions = noop_actions()
    actions[:, 0, :, 0] = 3.0
    result = env.step_compile_train_seated(actions, np.array([0], dtype=np.int64))
    invalid = int(np.asarray(result["learner_metrics"])[0, 0])
    assert invalid == N
    assert np.asarray(result["reward"], dtype=np.float32)[0] == pytest.approx(
        -float(orbit_wars_rs.V3_INVALID_PENALTY) * N,
        abs=1e-6,
    )


def test_v3_invalid_ship_buckets_are_penalized():
    env = orbit_wars_rs.VectorizedOrbitWarsV3(1, 2, 123, False)
    env.set_shaping_scale(0.0)
    env.reset()
    actions = noop_actions()
    actions[:, 0, 0, 0] = 2.0
    actions[:, 0, 0, 1] = float(N)
    actions[:, 0, 0, 2] = float(orbit_wars_rs.V3_SHIP_BUCKETS)
    result = env.step_compile_train_seated(actions, np.array([0], dtype=np.int64))
    assert int(np.asarray(result["learner_metrics"])[0, 0]) == 1
    assert np.asarray(result["reward"], dtype=np.float32)[0] == pytest.approx(
        -float(orbit_wars_rs.V3_INVALID_PENALTY),
        abs=1e-6,
    )


def test_v3_sun_crossing_launch_is_penalized_and_filtered():
    env = orbit_wars_rs.VectorizedOrbitWarsV3(1, 2, 1, False)
    env.set_shaping_scale(0.0)
    env.debug_set_state(
        0,
        planets=[
            (0, 0, 10.0, 50.0, 3.0, 100.0, 0.0, 10.0, 50.0, False),
            (1, -1, 90.0, 50.0, 3.0, 5.0, 0.0, 90.0, 50.0, False),
            (2, 1, 90.0, 90.0, 3.0, 20.0, 0.0, 90.0, 90.0, False),
        ],
        fleets=[],
        comets=[],
        angular_velocity=0.0,
        step_count=0,
        next_fleet_id=0,
        next_planet_id=3,
    )

    result = env.step_compile_train_seated(_make_v3_launch(float(N)), np.array([0], dtype=np.int64))
    assert env.debug_get_fleets(0) == []
    assert env.debug_get_planets(0)[0][5] == 100.0
    assert int(np.asarray(result["learner_metrics"])[0, 0]) == 1
    assert np.asarray(result["reward"], dtype=np.float32)[0] == pytest.approx(
        -float(orbit_wars_rs.V3_INVALID_PENALTY),
        abs=1e-6,
    )


def test_v3_target_mode_overask_counts_as_invalid():
    env = orbit_wars_rs.VectorizedOrbitWarsV3(1, 2, 1, False)
    env.set_shaping_scale(0.0)
    env.debug_set_state(
        0,
        planets=[
            (0, 0, 10.0, 10.0, 3.0, 10.0, 0.0, 10.0, 10.0, False),
            (1, -1, 90.0, 10.0, 3.0, 100.0, 0.0, 90.0, 10.0, False),
            (2, 1, 90.0, 90.0, 3.0, 20.0, 0.0, 90.0, 90.0, False),
        ],
        fleets=[],
        comets=[],
        angular_velocity=0.0,
        step_count=0,
        next_fleet_id=0,
        next_planet_id=3,
    )

    result = env.step_compile_train_seated(
        _make_v3_launch(float(N), bucket=3.0, launch_mode=1.0),
        np.array([0], dtype=np.int64),
    )
    assert env.debug_get_fleets(0) == []
    assert env.debug_get_planets(0)[0][5] == 10.0
    assert int(np.asarray(result["learner_metrics"])[0, 0]) == 1
    assert np.asarray(result["reward"], dtype=np.float32)[0] == pytest.approx(
        -float(orbit_wars_rs.V3_INVALID_PENALTY),
        abs=1e-6,
    )


def test_v3_non_crossing_launch_still_fires():
    env = orbit_wars_rs.VectorizedOrbitWarsV3(1, 2, 1, False)
    env.debug_set_state(
        0,
        planets=[
            (0, 0, 10.0, 10.0, 3.0, 100.0, 0.0, 10.0, 10.0, False),
            (1, -1, 90.0, 10.0, 3.0, 5.0, 0.0, 90.0, 10.0, False),
        ],
        fleets=[],
        comets=[],
        angular_velocity=0.0,
        step_count=0,
        next_fleet_id=0,
        next_planet_id=2,
    )

    env.step_compile(_make_v3_launch(float(N)), learner_idx=0)
    fleets = env.debug_get_fleets(0)
    assert len(fleets) == 1
    assert env.debug_get_planets(0)[0][5] == 0.0


@pytest.mark.parametrize("omega", [0.025, 0.05])
@pytest.mark.parametrize("radius", [15.0, 25.0, 40.0])
def test_v3_intercept_tracks_orbiting_target(omega: float, radius: float):
    env = orbit_wars_rs.VectorizedOrbitWarsV3(1, 2, 5, False)
    target_x = float(orbit_wars_rs.CENTER + radius)
    env.debug_set_state(
        0,
        planets=[
            (0, 0, 50.0, 15.0, 3.0, 120.0, 0.0, 50.0, 15.0, False),
            (1, -1, target_x, 50.0, 2.0, 5.0, 1.0, target_x, 50.0, False),
            (2, 1, 90.0, 90.0, 3.0, 20.0, 0.0, 90.0, 90.0, False),
        ],
        fleets=[],
        comets=[],
        angular_velocity=omega,
        step_count=0,
        next_fleet_id=0,
        next_planet_id=3,
    )

    env.step_compile(_make_v3_launch(float(N)), learner_idx=0)
    zero = noop_actions()
    landed = False
    for _ in range(40):
        env.step_compile(zero, learner_idx=0)
        target = next(p for p in env.debug_get_planets(0) if p[0] == 1)
        if target[1] == 0:
            landed = True
            break

    assert landed, f"fleet never intercepted orbiting target for omega={omega}, radius={radius}"


def test_v3_slow_sun_crossing_launch_is_penalized_for_full_route():
    env = orbit_wars_rs.VectorizedOrbitWarsV3(1, 2, 1, False)
    env.set_shaping_scale(0.0)
    env.debug_set_state(
        0,
        planets=[
            (0, 0, 50.0, 20.0, 3.0, 4.0, 0.0, 50.0, 20.0, False),
            (1, -1, 50.0, 80.0, 3.0, 1.0, 0.0, 50.0, 80.0, False),
            (2, 1, 90.0, 90.0, 3.0, 20.0, 0.0, 90.0, 90.0, False),
        ],
        fleets=[],
        comets=[],
        angular_velocity=0.0,
        step_count=0,
        next_fleet_id=0,
        next_planet_id=3,
    )

    result = env.step_compile_train_seated(_make_v3_launch(float(N), bucket=0.0), np.array([0], dtype=np.int64))
    assert env.debug_get_fleets(0) == []
    assert env.debug_get_planets(0)[0][5] == 4.0
    assert int(np.asarray(result["learner_metrics"])[0, 0]) == 1
    assert np.asarray(result["reward"], dtype=np.float32)[0] == pytest.approx(
        -float(orbit_wars_rs.V3_INVALID_PENALTY),
        abs=1e-6,
    )


def test_v3_time_limit_returns_terminal_obs_and_reset_obs_separately():
    env = orbit_wars_rs.VectorizedOrbitWarsV3(1, 2, 5, True)
    env.set_shaping_scale(0.0)
    env.reset()
    learner = np.array([0], dtype=np.int64)
    result = None
    for _ in range(int(orbit_wars_rs.EPISODE_STEPS) + 5):
        result = env.step_compile_train_seated(noop_actions(), learner)
        if bool(np.asarray(result["done"])[0]):
            break
    assert result is not None
    assert bool(np.asarray(result["done"])[0])
    assert not bool(np.asarray(result["truncated"])[0])
    assert bool(np.asarray(result["terminated"])[0])
    terminal = np.asarray(result["terminal_obs"], dtype=np.float32)[0]
    reset = np.asarray(result["obs"], dtype=np.float32)[0]
    assert terminal[GLOBAL_BASE] > 0.9
    assert reset[GLOBAL_BASE] < -0.9


def test_v3_tie_is_not_success_and_not_positive_reward():
    env = orbit_wars_rs.VectorizedOrbitWarsV3(1, 4, 5, False)
    env.set_shaping_scale(0.0)
    env.reset()
    learner = np.array([0], dtype=np.int64)
    result = None
    for _ in range(int(orbit_wars_rs.EPISODE_STEPS) + 5):
        result = env.step_compile_train_seated(noop_actions(1, 4), learner)
        if bool(np.asarray(result["done"])[0]):
            break
    assert result is not None
    assert bool(np.asarray(result["done"])[0])
    assert np.asarray(result["reward"], dtype=np.float32)[0] == pytest.approx(-1.0)
    assert not bool(np.asarray(result["is_success"])[0])


def test_v3_random_opponents_sample_v3_enemy_target_indices():
    env = orbit_wars_rs.VectorizedOrbitWarsV3(64, 4, 99, True)
    env.reset()
    actions = np.asarray(env.sample_random_opponent_actions_seated(np.zeros(64, dtype=np.int64)))
    launched = actions[..., 0] > 0.5
    targets = actions[..., 1][launched]
    assert targets.size > 0
    assert np.all(targets >= N)
    assert np.all(targets < 2 * N)


def test_v3_reset_learners_can_skip_v2_opp_obs():
    env = orbit_wars_rs.VectorizedOrbitWarsV3(4, 4, 99, True)
    learners = np.zeros(4, dtype=np.int64)
    without_v2 = env.reset_learners(learners, False)
    assert "obs" in without_v2
    assert "opp_obs" in without_v2
    assert "opp_obs_v2" not in without_v2

    with_v2 = env.reset_learners(learners, True)
    assert np.asarray(with_v2["opp_obs_v2"]).shape == (4, 3, int(orbit_wars_rs.OBS_DIM))


def test_v3_debug_observation_uses_direct_writer_matching_training():
    for num_agents in (2, 4):
        env = orbit_wars_rs.VectorizedOrbitWarsV3(2, num_agents, 123, True)
        learner = np.zeros(2, dtype=np.int64)
        result = env.reset_learners(learner, False)
        train_obs = np.asarray(result["obs"], dtype=np.float32)
        for env_idx in range(2):
            debug = np.asarray(env.debug_observation(env_idx, int(learner[env_idx])), dtype=np.float32)
            assert np.allclose(debug, train_obs[env_idx], atol=1e-6), (
                num_agents,
                env_idx,
                np.max(np.abs(debug - train_obs[env_idx])),
            )


def _extract_state(env, idx=0):
    planets = list(env.debug_get_planets(idx))
    rp = [
        (int(p[0]), int(p[1]), float(p[2]), float(p[3]),
         float(p[4]), float(p[5]), float(p[6]),
         float(p[7]), float(p[8]), bool(p[9]))
        for p in planets
    ]
    rf = [
        (int(f[0]), int(f[1]), float(f[2]), float(f[3]),
         float(f[4]), int(f[5]), float(f[6]))
        for f in env.debug_get_fleets(idx)
    ]
    rc = [
        (list(map(int, c[0])),
         [[(float(x), float(y)) for x, y in path] for path in c[1]],
         int(c[2]))
        for c in env.debug_get_comets(idx)
    ]
    return (rp, rf, rc,
            env.debug_angular_velocity(idx),
            env.debug_step_count(idx),
            env.debug_next_fleet_id(idx),
            env.debug_next_planet_id(idx))


def test_v3_debug_set_state_roundtrip_obs_parity_with_comets():
    """debug_set_state + debug_observation must match training obs, even during comet periods."""
    for num_agents in (2, 4):
        env = orbit_wars_rs.VectorizedOrbitWarsV3(1, num_agents, 42, False)
        learner = np.zeros(1, dtype=np.int64)
        env.reset_learners(learner, False)
        env2 = orbit_wars_rs.VectorizedOrbitWarsV3(1, num_agents, 0, False)
        env2.reset_learners(np.zeros(1, dtype=np.int64), False)
        state0 = _extract_state(env)
        env2.debug_set_state(0, *state0)
        noop = np.zeros((1, num_agents, N, 3), dtype=np.float32)
        for step_i in range(80):
            result = env.step_compile(noop, learner_idx=0)
        train_obs = np.asarray(result["obs"], dtype=np.float32)[0]
        step_count = env.debug_step_count(0)
        assert step_count >= 50, f"should be past comet spawn, got step {step_count}"
        planets = list(env.debug_get_planets(0))
        has_comet = any(bool(p[9]) for p in planets)
        assert has_comet, "expected comets present at step 80"
        state80 = _extract_state(env)
        env2.debug_set_state(0, *state80)
        debug_obs = np.asarray(env2.debug_observation(0, int(learner[0])), dtype=np.float32)
        max_diff = float(np.max(np.abs(debug_obs - train_obs)))
        assert np.allclose(debug_obs, train_obs, atol=1e-6), (
            f"num_agents={num_agents} step={step_count} max_diff={max_diff}"
        )


def test_v3_snapshot_load_roundtrip_obs_and_target_mask_parity():
    target_mask_start = GLOBAL_BASE + GF
    target_mask_stop = target_mask_start + int(orbit_wars_rs.V3_TARGET_MASK_BLOCK)
    for num_agents in (2, 4):
        env = orbit_wars_rs.VectorizedOrbitWarsV3(1, num_agents, 42, False)
        learner = np.zeros(1, dtype=np.int64)
        env.reset_learners(learner, False)
        noops = np.zeros((1, num_agents, N, 3), dtype=np.float32)
        for _ in range(80):
            result = env.step_compile(noops, learner_idx=0)
        expected = np.asarray(result["obs"], dtype=np.float32)[0]

        snapshots = env.snapshot_states([0])
        env2 = orbit_wars_rs.VectorizedOrbitWarsV3(1, num_agents, 999, False)
        env2.reset_learners(learner, False)
        loaded = env2.load_states([0], snapshots, learner, False)
        restored = np.asarray(loaded["obs"], dtype=np.float32)[0]

        np.testing.assert_allclose(restored, expected, atol=1e-6)
        np.testing.assert_allclose(
            restored[target_mask_start:target_mask_stop],
            expected[target_mask_start:target_mask_stop],
            atol=1e-6,
        )
        assert list(np.asarray(loaded["loaded_indices"], dtype=np.uint32)) == [0]
        assert len(loaded["rejected_reasons"]) == 0


def test_v3_snapshot_load_preserves_random_opponent_one_step_continuation():
    env = orbit_wars_rs.VectorizedOrbitWarsV3(2, 4, 123, True)
    learners = np.zeros(2, dtype=np.int64)
    resets = np.zeros(2, dtype=np.int64)
    env.reset_learners(learners, False)
    learner_actions = np.zeros((2, N, 3), dtype=np.float32)
    for _ in range(7):
        env.step_compile_train_seated_with_random_opponents(learner_actions, learners, resets)

    snapshots = env.snapshot_states([0, 1])
    env2 = orbit_wars_rs.VectorizedOrbitWarsV3(2, 4, 999, True)
    env2.reset_learners(learners, False)
    load_result = env2.load_states([0, 1], snapshots, learners, False)
    assert list(np.asarray(load_result["loaded_indices"], dtype=np.uint32)) == [0, 1]

    a = env.step_compile_train_seated_with_random_opponents(learner_actions, learners, resets)
    b = env2.step_compile_train_seated_with_random_opponents(learner_actions, learners, resets)

    np.testing.assert_allclose(np.asarray(b["obs"]), np.asarray(a["obs"]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(b["reward"]), np.asarray(a["reward"]), atol=1e-6)
    np.testing.assert_array_equal(np.asarray(b["done"]), np.asarray(a["done"]))


def test_v3_snapshot_load_preserves_rule_opponent_one_step_continuation():
    env = orbit_wars_rs.VectorizedOrbitWarsV3(2, 2, 456, True)
    learners = np.zeros(2, dtype=np.int64)
    resets = np.zeros(2, dtype=np.int64)
    env.reset_learners(learners, False)
    learner_actions = np.zeros((2, N, 3), dtype=np.float32)
    for _ in range(5):
        env.step_compile_train_seated_with_rule_opponents(learner_actions, learners, "greedy_expand", resets)

    snapshots = env.snapshot_states([0, 1])
    env2 = orbit_wars_rs.VectorizedOrbitWarsV3(2, 2, 999, True)
    env2.reset_learners(learners, False)
    load_result = env2.load_states([0, 1], snapshots, learners, False)
    assert list(np.asarray(load_result["loaded_indices"], dtype=np.uint32)) == [0, 1]

    a = env.step_compile_train_seated_with_rule_opponents(learner_actions, learners, "greedy_expand", resets)
    b = env2.step_compile_train_seated_with_rule_opponents(learner_actions, learners, "greedy_expand", resets)

    np.testing.assert_allclose(np.asarray(b["obs"]), np.asarray(a["obs"]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(b["reward"]), np.asarray(a["reward"]), atol=1e-6)
    np.testing.assert_array_equal(np.asarray(b["done"]), np.asarray(a["done"]))


def test_v3_fused_random_opponents_step_contract():
    env = orbit_wars_rs.VectorizedOrbitWarsV3(8, 4, 99, True)
    learners = np.zeros(8, dtype=np.int64)
    resets = np.zeros(8, dtype=np.int64)
    env.reset_learners(learners, False)
    result = env.step_compile_train_seated_with_random_opponents(
        np.zeros((8, N, 3), dtype=np.float32),
        learners,
        resets,
    )
    assert np.asarray(result["obs"]).shape == (8, int(orbit_wars_rs.V3_OBS_DIM))
    assert np.asarray(result["opp_obs"]).shape == (8, 3, int(orbit_wars_rs.V3_OBS_DIM))
    assert np.asarray(result["reward"]).shape == (8,)
    assert np.asarray(result["done"]).shape == (8,)
    assert np.asarray(result["learner_metrics"]).shape == (8, 5)


def test_v3_fused_random_opponents_can_skip_opp_obs():
    env = orbit_wars_rs.VectorizedOrbitWarsV3(8, 4, 99, True)
    learners = np.zeros(8, dtype=np.int64)
    resets = np.zeros(8, dtype=np.int64)
    env.reset_learners(learners, False)
    result = env.step_compile_train_seated_with_random_opponents(
        np.zeros((8, N, 3), dtype=np.float32),
        learners,
        resets,
        False,
    )
    assert np.asarray(result["obs"]).shape == (8, int(orbit_wars_rs.V3_OBS_DIM))
    assert "opp_obs" not in result


def test_v3_rust_rule_opponents_can_skip_opp_obs():
    env = orbit_wars_rs.VectorizedOrbitWarsV3(4, 4, 99, True)
    learners = np.zeros(4, dtype=np.int64)
    resets = np.zeros(4, dtype=np.int64)
    env.reset_learners(learners, False)
    result = env.step_compile_train_seated_with_rule_opponents(
        np.zeros((4, N, 3), dtype=np.float32),
        learners,
        "pressure",
        resets,
        False,
    )
    assert np.asarray(result["obs"]).shape == (4, int(orbit_wars_rs.V3_OBS_DIM))
    assert "opp_obs" not in result


def test_v3_normal_planet_blocks_do_not_expose_comet_slots():
    env = orbit_wars_rs.VectorizedOrbitWarsV3(8, 2, 1, False)
    obs = np.asarray(env.reset(), dtype=np.float32)
    learner = np.zeros(8, dtype=np.int64)
    for _ in range(60):
        result = env.step_compile_train_seated(noop_actions(8, 2), learner)
        obs = np.asarray(result["obs"], dtype=np.float32)
    for block in (obs[:, :MY], obs[:, MY : MY + ENEMY]):
        planets = block.reshape(-1, N, P)
        active = planets[:, :, 0] > 0
        assert not np.any(planets[:, :, 1][active] > 0.0)


def test_v3_two_player_player_block_pads_cw_ccw_and_uses_diag():
    obs = reset_obs(num_agents=2, seed=7)
    players = obs[MY + ENEMY : MY + ENEMY + PLAYERS].reshape(4, PF)
    assert players[0, 0] == 1.0
    assert players[1, 0] == -1.0
    assert np.allclose(players[1, 1:], 0.0)
    assert players[2, 0] == -1.0
    assert np.allclose(players[2, 1:], 0.0)
    assert players[3, 0] == 1.0


def test_v3_two_player_opponent_relation_is_diagonal():
    obs = reset_obs(num_agents=2, seed=7)
    enemy = obs[MY : MY + ENEMY].reshape(N, P)
    live_enemy = enemy[enemy[:, 0] > 0]
    relation_ids = np.rint((live_enemy[:, 44] + 1.0) * 2.0).astype(int)
    assert 4 in relation_ids
    assert 2 not in relation_ids
    assert 3 not in relation_ids


def test_v3_home_quadrant_and_expansion_candidates_are_canonical_for_2p_mirror():
    obs = np.asarray(
        orbit_wars_rs.VectorizedOrbitWarsV3(1, 2, 7, False).reset(),
        dtype=np.float32,
    )[0]
    mine0 = obs[0, :MY].reshape(N, P)
    live_mine0 = mine0[mine0[:, 0] > 0]
    quadrant_ids = np.rint((live_mine0[:, 43] + 1.0) * 1.5).astype(int)
    assert 0 in quadrant_ids

    exp_base = MY + ENEMY + PLAYERS + QUADS + BOARD
    exp0 = obs[0, exp_base : exp_base + EXP]
    exp1 = obs[1, exp_base : exp_base + EXP]
    assert np.allclose(exp0, exp1)


def test_v3_policy_embeddings_and_prenorm_smoke():
    torch = pytest.importorskip("torch")
    spaces = pytest.importorskip("gymnasium.spaces")
    import orbit_env_v3 as v3

    obs_space = spaces.Box(low=-1.0, high=1.0, shape=(v3.V3_OBS_DIM,), dtype=np.float32)
    extractor = v3.EntityTransformerExtractorV3(obs_space, d_model=32, nhead=4, num_layers=1)
    assert hasattr(extractor, "player_relation_embed")
    assert hasattr(extractor, "economy_cluster_embed")
    assert hasattr(extractor, "orbit_cluster_embed")
    assert hasattr(extractor, "spatial_cluster_embed")
    assert extractor.transformer.layers[0].norm_first is True
    out = extractor(torch.zeros(2, v3.V3_OBS_DIM))
    assert tuple(out.shape) == (2, 2 * v3.V3_MAX_NORMAL_PLANETS * 32 + 5 * 32)


def test_v3_source_conditioned_target_heads_preserve_logit_shapes():
    torch = pytest.importorskip("torch")
    import orbit_env_v3 as v3

    latent = torch.zeros(2, 2 * v3.V3_MAX_NORMAL_PLANETS * 32)
    v3_head = v3._PerPlanetActionNetV3(32, use_source_conditioned_targets=True)
    v31_head = v3._PerPlanetActionNetV3_1(
        32,
        use_relation_target_keys=True,
        use_source_conditioned_targets=True,
    )
    assert tuple(v3_head(latent).shape) == (
        2,
        v3.V3_MAX_NORMAL_PLANETS * v3.V3_ACTION_LOGITS_PER_PLANET,
    )
    assert tuple(v31_head(latent).shape) == (
        2,
        v3.V3_MAX_NORMAL_PLANETS * v3.V3_1_ACTION_LOGITS_PER_PLANET,
    )


def test_v3_as_v2_bridge_distinguishes_launch_modes():
    import orbit_env_v3 as v3

    def opponent(obs):
        actions = np.zeros((1, 1, v3.V3_MAX_NORMAL_PLANETS, 3), dtype=np.float32)
        actions[..., 0, 0] = 1.0
        actions[..., 0, 2] = 4.0
        actions[..., 1, 0] = 2.0
        actions[..., 1, 2] = 4.0
        return actions

    bridge = v3.V3AsV2Opponent(opponent)
    out = bridge(np.zeros((1, 1, v3.V3_OBS_DIM), dtype=np.float32))
    assert out[0, 0, 0, 0] == 1.0
    assert out[0, 0, 1, 0] == 1.0
    assert out[0, 0, 0, 2] == 3.0
    assert out[0, 0, 1, 2] == 3.0


def test_v3_distribution_preserves_noop_target_and_bucket_samples():
    import orbit_env_v3 as v3
    import torch

    dist = v3.OrbitWarsActionDistributionV3()
    logits = torch.full((2, v3.V3_MAX_NORMAL_PLANETS, v3.V3_ACTION_LOGITS_PER_PLANET), -20.0)
    logits[:, :, 0] = 20.0
    logits[:, :, v3.V3_LAUNCH_CHOICES + 17] = 20.0
    logits[:, :, v3.V3_LAUNCH_CHOICES + v3.V3_TARGET_INDEX_DIM + 4] = 20.0
    dist.proba_distribution(logits.reshape(2, -1))

    for actions in (dist.mode(), dist.sample()):
        shaped = actions.reshape(2, v3.V3_MAX_NORMAL_PLANETS, 3)
        assert torch.all(shaped[:, :, 0] == 0)
        assert torch.all(shaped[:, :, 1] == 17)
        assert torch.all(shaped[:, :, 2] == 4)


def test_v3_rust_rule_agents_resolve_and_step():
    import orbit_env_v3 as v3

    for name in (
        "greedy_expand",
        "pressure",
        "bleed_basic",
        "bleed_mid",
        "bleed_03b",
        "bleed_advanced",
        "bleed_03h",
    ):
        env = v3.RustOrbitWarsVecEnvV3(
            2,
            num_players=2,
            opponent_fn=v3.RustRuleOpponent(name),
            seed=11,
            auto_reset=True,
        )
        obs = env.reset()
        env.step_async(np.zeros((2, v3.V3_ACTION_DIM), dtype=np.float32))
        obs2, rewards, dones, infos = env.step_wait()
        assert obs.shape == (2, v3.V3_OBS_DIM)
        assert obs2.shape == (2, v3.V3_OBS_DIM)
        assert rewards.shape == (2,)


def test_v3_rule_agent_debug_bench_resolves_all_training_rules():
    env = orbit_wars_rs.VectorizedOrbitWarsV3(1, 4, 99, True)
    for name in (
        "greedy_expand",
        "pressure",
        "bleed_basic",
        "bleed_mid",
        "bleed_03b",
        "bleed_advanced",
        "bleed_03h",
        "producer",
        "producer_lite",
        "penguin",
    ):
        result = env.debug_bench_v3_rule_agent(name, 2, 0, 0)
        assert result["agent"] == name
        assert int(result["iters"]) == 2
        assert int(result["rule_agent_act_ns"]) >= 0


def test_producer_rule_agent_actions_are_finite_for_2p_and_4p():
    for players in (2, 4):
        env = orbit_wars_rs.VectorizedOrbitWarsV3(2, players, 1, True)
        actions = np.asarray(env.rule_agent_actions("producer", [0, 1], 0))
        assert actions.shape[0] == 2
        assert actions.shape[2] == 3
        assert np.isfinite(actions).all()
        valid = actions[:, :, 0] >= 0
        assert np.all(actions[:, :, 2][valid] >= 1.0)
        if players == 2:
            assert np.count_nonzero(valid) > 0


def test_penguin_rule_agent_actions_are_finite_for_2p_and_4p():
    for players in (2, 4):
        env = orbit_wars_rs.VectorizedOrbitWarsV3(2, players, 7, True)
        actions = np.asarray(env.rule_agent_actions("penguin", [0, 1], 0))
        assert actions.shape[0] == 2
        assert actions.shape[2] == 3
        assert np.isfinite(actions).all()
        valid = actions[:, :, 0] >= 0
        assert np.all(actions[:, :, 2][valid] >= 1.0)


@pytest.mark.parametrize("agent_name", ("producer", "penguin"))
def test_multi_rule_training_agents_persist_and_reset_on_state_load(agent_name):
    env = orbit_wars_rs.VectorizedOrbitWarsV3(1, 2, 23, True)
    learner_actions = np.zeros((1, 44, 3), dtype=np.float32)
    opponent_actions = np.zeros((1, 1, 44, 3), dtype=np.float32)
    rule_indices = np.zeros((1, 1), dtype=np.int32)
    learners = np.zeros(1, dtype=np.int64)

    env.step_compile_train_seated_with_multi_rule_opponents(
        learner_actions,
        opponent_actions,
        rule_indices,
        learners,
        [agent_name],
        learners,
        False,
    )
    snapshot = env.snapshot_states([0])
    env.step_compile_train_seated_with_multi_rule_opponents(
        learner_actions,
        opponent_actions,
        rule_indices,
        learners,
        [agent_name],
        learners,
        False,
    )

    stats = env.debug_training_rule_agent_stats(0)
    assert stats == [
        {
            "seat": 1,
            "name": agent_name,
            "act_calls": 2,
            "reset_calls": 0,
        }
    ]

    loaded = env.load_states([0], snapshot, learners, False, True)
    assert np.asarray(loaded["loaded_indices"]).tolist() == [0]
    stats = env.debug_training_rule_agent_stats(0)
    assert stats[0]["act_calls"] == 2
    assert stats[0]["reset_calls"] == 1

    env.step_compile_train_seated_with_multi_rule_opponents(
        learner_actions,
        opponent_actions,
        rule_indices,
        learners,
        [agent_name],
        learners,
        False,
    )
    stats = env.debug_training_rule_agent_stats(0)
    assert stats[0]["act_calls"] == 3
    assert stats[0]["reset_calls"] == 1


def test_direct_rule_training_agents_are_isolated_by_seat_and_reset_manually():
    env = orbit_wars_rs.VectorizedOrbitWarsV3(1, 4, 29, True)
    learner_actions = np.zeros((1, 44, 3), dtype=np.float32)
    learners = np.zeros(1, dtype=np.int64)

    for _ in range(2):
        env.step_compile_train_seated_with_rule_opponents(
            learner_actions,
            learners,
            "penguin",
            learners,
            False,
        )

    stats = env.debug_training_rule_agent_stats(0)
    assert [(row["seat"], row["act_calls"]) for row in stats] == [
        (1, 2),
        (2, 2),
        (3, 2),
    ]
    assert all(row["reset_calls"] == 0 for row in stats)

    env.reset_learners(learners, False)
    stats = env.debug_training_rule_agent_stats(0)
    assert all(row["reset_calls"] == 1 for row in stats)


def test_v32_candidate_observations_return_fixed_shapes_and_rust_obs():
    import orbit_env_v3 as v3

    env = orbit_wars_rs.VectorizedOrbitWarsV3(1, 4, 99, False)
    obs = np.asarray(env.reset())
    row = obs[0, 0]
    target_mask = row[
        v3._TARGET_MASK_OFFSET:v3._TARGET_MASK_OFFSET + v3.V3_TARGET_MASK_BLOCK
    ].reshape(v3.V3_MAX_NORMAL_PLANETS, v3.V3_TARGET_INDEX_DIM)
    logits = np.zeros(
        (v3.V3_MAX_NORMAL_PLANETS, v3.V3_ACTION_LOGITS_PER_PLANET),
        dtype=np.float32,
    )
    logits[:, 0] = 5.0

    result = env.v32_candidate_observations(
        0,
        0,
        logits,
        np.ascontiguousarray(target_mask, dtype=np.float32),
        num_candidates=5,
        rollout_horizon=0,
        opponent_agent="bleed_03h",
        seed=123,
    )

    assert result["candidate_actions"].shape == (5, v3.V3_MAX_NORMAL_PLANETS, 3)
    assert result["immediate_obs"].shape == (5, v3.V3_OBS_DIM)
    assert result["rollout_obs"].shape == (5, v3.V3_OBS_DIM)
    assert result["immediate_terminal"].shape == (5,)
    assert result["rollout_terminal"].shape == (5,)
    assert result["immediate_rewards"].shape == (5,)
    assert result["rollout_rewards"].shape == (5,)
    np.testing.assert_allclose(result["immediate_obs"], result["rollout_obs"])


def test_v32_candidate_observations_support_multiple_rollout_agents():
    import orbit_env_v3 as v3

    env = orbit_wars_rs.VectorizedOrbitWarsV3(1, 4, 99, False)
    obs = np.asarray(env.reset())
    row = obs[0, 0]
    target_mask = row[
        v3._TARGET_MASK_OFFSET:v3._TARGET_MASK_OFFSET + v3.V3_TARGET_MASK_BLOCK
    ].reshape(v3.V3_MAX_NORMAL_PLANETS, v3.V3_TARGET_INDEX_DIM)
    logits = np.zeros(
        (v3.V3_MAX_NORMAL_PLANETS, v3.V3_ACTION_LOGITS_PER_PLANET),
        dtype=np.float32,
    )
    logits[:, 0] = 5.0

    result = env.v32_candidate_observations(
        0,
        0,
        logits,
        np.ascontiguousarray(target_mask, dtype=np.float32),
        num_candidates=2,
        rollout_horizon=2,
        opponent_agent="producer",
        seed=123,
        rollout_agent="penguin,producer,noop",
        rollout_aggregate="min",
    )

    assert result["candidate_actions"].shape == (2, v3.V3_MAX_NORMAL_PLANETS, 3)
    assert result["immediate_obs"].shape == (2, v3.V3_OBS_DIM)
    assert result["rollout_count"] == 3
    assert list(result["rollout_agents"]) == ["penguin", "producer", "noop"]
    assert result["rollout_obs"].shape == (6, v3.V3_OBS_DIM)
    assert result["rollout_terminal"].shape == (6,)
    assert result["rollout_rewards"].shape == (6,)


def _v32_search_inputs(env, num_envs):
    import orbit_env_v3 as v3

    obs = np.asarray(env.reset())
    logits = np.zeros(
        (num_envs, v3.V3_MAX_NORMAL_PLANETS, v3.V3_ACTION_LOGITS_PER_PLANET),
        dtype=np.float32,
    )
    logits[:, :, 0] = 5.0
    masks = np.ascontiguousarray(
        obs[:, 0, v3._TARGET_MASK_OFFSET:v3._TARGET_MASK_OFFSET + v3.V3_TARGET_MASK_BLOCK]
        .reshape(num_envs, v3.V3_MAX_NORMAL_PLANETS, v3.V3_TARGET_INDEX_DIM),
        dtype=np.float32,
    )
    return logits, masks


def test_v32_candidate_observations_batch_matches_single_calls():
    env = orbit_wars_rs.VectorizedOrbitWarsV3(3, 2, 99, False)
    logits, masks = _v32_search_inputs(env, 3)
    kwargs = dict(
        num_candidates=4,
        rollout_horizon=5,
        opponent_agent="producer",
        candidate_rule_agent="producer",
        seed=123,
    )

    batch = env.v32_candidate_observations_batch([0, 1, 2], 0, logits, masks, **kwargs)
    assert len(batch) == 3
    for env_idx in range(3):
        single = env.v32_candidate_observations(
            env_idx,
            0,
            logits[env_idx],
            masks[env_idx],
            num_candidates=4,
            rollout_horizon=5,
            opponent_agent="producer",
            candidate_rule_agent="producer",
            seed=123 + env_idx,
        )
        for key in (
            "candidate_actions",
            "immediate_obs",
            "rollout_obs",
            "immediate_terminal",
            "rollout_terminal",
            "immediate_rewards",
            "rollout_rewards",
        ):
            np.testing.assert_array_equal(
                np.asarray(batch[env_idx][key]), np.asarray(single[key]), err_msg=key
            )
        assert [row["value_01"] for row in batch[env_idx]["immediate_eval"]] == [
            row["value_01"] for row in single["immediate_eval"]
        ]
        assert [row["value_01"] for row in batch[env_idx]["rollout_eval"]] == [
            row["value_01"] for row in single["rollout_eval"]
        ]


def test_v32_candidate_observations_dedup_drops_duplicate_actions():
    env = orbit_wars_rs.VectorizedOrbitWarsV3(1, 2, 7, False)
    logits, masks = _v32_search_inputs(env, 1)
    kwargs = dict(
        num_candidates=6,
        rollout_horizon=0,
        opponent_agent="producer",
        seed=11,
    )

    full = env.v32_candidate_observations(0, 0, logits[0], masks[0], **kwargs)
    deduped = env.v32_candidate_observations(
        0, 0, logits[0], masks[0], dedup_candidates=True, **kwargs
    )

    full_actions = np.asarray(full["candidate_actions"])
    dedup_actions = np.asarray(deduped["candidate_actions"])

    # The high no-launch logits make greedy an all-no-op row, which the
    # zero-action fallback candidate duplicates; dedup must drop it.
    flat = full_actions.reshape(full_actions.shape[0], -1)
    n_unique = len({row.tobytes() for row in flat})
    assert n_unique < full_actions.shape[0]
    assert dedup_actions.shape[0] == n_unique

    # Dedup keeps first occurrences in order.
    seen = set()
    expected = []
    for row in flat:
        key = row.tobytes()
        if key not in seen:
            seen.add(key)
            expected.append(row)
    np.testing.assert_array_equal(
        dedup_actions.reshape(dedup_actions.shape[0], -1), np.asarray(expected)
    )


def test_v32_candidate_observations_prepends_initial_candidates():
    import orbit_env_v3 as v3

    env = orbit_wars_rs.VectorizedOrbitWarsV3(1, 2, 7, False)
    logits, masks = _v32_search_inputs(env, 1)
    initial = np.zeros((2, v3.V3_MAX_NORMAL_PLANETS, 3), dtype=np.float32)
    initial[1, 0, 0] = 2.0
    initial[1, 0, 1] = 1.0
    initial[1, 0, 2] = float(v3.V3_SHIP_BUCKETS - 1)

    result = env.v32_candidate_observations(
        0,
        0,
        logits[0],
        masks[0],
        num_candidates=3,
        rollout_horizon=0,
        opponent_agent="producer",
        seed=11,
        initial_candidate_actions=initial,
    )

    actions = np.asarray(result["candidate_actions"])
    np.testing.assert_array_equal(actions[:2], initial)


def test_v3_direct_noop_opponent_path_returns_stats_and_shapes():
    import orbit_env_v3 as v3

    env = orbit_wars_rs.VectorizedOrbitWarsV3(3, 4, 17, True)
    actions = np.zeros((3, v3.V3_MAX_NORMAL_PLANETS, 3), dtype=np.float32)
    learners = np.zeros((3,), dtype=np.int64)
    result = env.step_compile_train_seated_with_noop_opponents(
        actions,
        learners,
        learners,
        False,
    )
    assert result["obs"].shape == (3, v3.V3_OBS_DIM)
    assert result["reward"].shape == (3,)
    assert result["done"].shape == (3,)
    assert int(result["generated_actions"]) == 0
    assert float(result["actions_per_step"]) == 0.0
    assert "fleets_avg" in result
    assert "owned_planets_avg" in result


def test_v3_fused_rule_and_random_paths_return_bench_stats():
    import orbit_env_v3 as v3

    env = orbit_wars_rs.VectorizedOrbitWarsV3(2, 4, 19, True)
    actions = np.zeros((2, v3.V3_MAX_NORMAL_PLANETS, 3), dtype=np.float32)
    learners = np.zeros((2,), dtype=np.int64)
    for result in (
        env.step_compile_train_seated_with_random_opponents(actions, learners, learners, False),
        env.step_compile_train_seated_with_rule_opponents(
            actions,
            learners,
            "pressure",
            learners,
            False,
        ),
    ):
        assert result["obs"].shape == (2, v3.V3_OBS_DIM)
        assert "actions_per_step" in result
        assert "fleets_avg" in result
        assert "done_rate" in result


def test_v3_shared_threat_cache_matches_legacy_helpers():
    import orbit_env_v3 as v3

    env = orbit_wars_rs.VectorizedOrbitWarsV3(2, 4, 23, True)
    actions = np.zeros((2, v3.V3_MAX_NORMAL_PLANETS, 3), dtype=np.float32)
    learners = np.array([0, 1], dtype=np.int64)
    env.reset_learners(learners, False)

    for env_idx in range(2):
        parity = env.debug_v3_threat_cache_parity(env_idx)
        assert int(parity["checked"]) > 0
        assert float(parity["max_abs"]) == pytest.approx(0.0, abs=1e-9)

    for _ in range(8):
        env.step_compile_train_seated_with_random_opponents(actions, learners, learners, False)

    for env_idx in range(2):
        parity = env.debug_v3_threat_cache_parity(env_idx)
        assert int(parity["checked"]) > 0
        assert float(parity["max_abs"]) == pytest.approx(0.0, abs=1e-9)


def test_v3_vecenv_minimal_infos_smoke():
    import orbit_env_v3 as v3

    env = v3.RustOrbitWarsVecEnvV3(
        4,
        num_players=4,
        opponent_fn="rust_random",
        seed=11,
        auto_reset=True,
        minimal_infos=True,
    )
    obs = env.reset()
    env.step_async(np.zeros((4, v3.V3_MAX_NORMAL_PLANETS, 3), dtype=np.float32))
    obs2, rewards, dones, infos = env.step_wait()
    assert obs.shape == (4, v3.V3_OBS_DIM)
    assert obs2.shape == (4, v3.V3_OBS_DIM)
    assert rewards.shape == (4,)
    assert dones.shape == (4,)
    assert len(infos) == 4


def test_v3_checkpoint_load_custom_objects_are_explicit():
    import orbit_env_v3 as v3

    custom = v3._load_custom_objects(v3.OrbitWarsTransformerPolicyV3, learning_rate=1e-4)
    assert custom["policy_class"] is v3.OrbitWarsTransformerPolicyV3
    assert custom["n_steps"] == 1
    assert custom["n_envs"] == 1
    assert custom["learning_rate"] == pytest.approx(1e-4)
    assert custom["lr_schedule"](0.5) == pytest.approx(0.0)


def test_v3_2_checkpoint_metadata_selects_v3_2_policy_and_opponent(tmp_path):
    import train_v3
    import orbit_env_v3 as v3

    ckpt = tmp_path / "model.zip"
    ckpt.write_bytes(b"fake")
    ckpt.with_suffix(ckpt.suffix + ".meta.json").write_text(
        '{"space_version": "v3.2"}',
        encoding="utf-8",
    )

    assert train_v3.checkpoint_policy_class(str(ckpt)) is v3.OrbitWarsTransformerPolicyV3_2
    assert train_v3.checkpoint_opponent_class(str(ckpt)) is train_v3.SB3OpponentV3_2


def test_v4_checkpoint_metadata_selects_v4_policy_and_opponent(tmp_path):
    import train_v3
    import orbit_env_v3 as v3

    ckpt = tmp_path / "model.zip"
    ckpt.write_bytes(b"fake")
    ckpt.with_suffix(ckpt.suffix + ".meta.json").write_text(
        '{"space_version": "v4.0"}',
        encoding="utf-8",
    )

    assert train_v3.checkpoint_policy_class(str(ckpt)) is v3.OrbitWarsTransformerPolicyV4_0
    assert train_v3.checkpoint_opponent_class(str(ckpt)) is train_v3.SB3OpponentV4_0


def test_v3_opponent_pool_rotates_done_assignments():
    import train_v3

    def opp_a(obs):
        return np.zeros((obs.shape[0], 1, N, 3), dtype=np.float32)

    def opp_b(obs):
        out = np.zeros((obs.shape[0], 1, N, 3), dtype=np.float32)
        out[..., 0, 0] = 2.0
        return out

    pool = train_v3.OpponentPoolV3([
        {"label": "a", "opponent": opp_a, "weight": 0.0},
        {"label": "b", "opponent": opp_b, "weight": 1.0},
    ])
    pool._assignments = np.zeros((2, 1), dtype=np.int32)
    pool.on_episode_end(np.array([True, False]))
    assert pool._assignments[0, 0] == 1
    assert pool._assignments[1, 0] == 0


def test_v3_mixed_rust_rule_python_pool_resolves():
    import train_v3
    import orbit_env_v3 as v3

    pool = train_v3.resolve_gen_opponent(
        {
            "type": "self_pool",
            "v2_models": ["missing.zip"],
            "v2_weight": 1.0,
            "rust_rules": ["bleed_03h"],
            "rust_rule_weight": 1.0,
        },
        latest_model_path=None,
        current_generation=0,
        save_dir="rl/checkpoints/v3",
        run_name="v3__",
        device="cpu",
    )
    assert isinstance(pool, train_v3.OpponentPoolV3)
    assert pool.rust_rule_name == "bleed_03h"
    assert any(isinstance(e["opponent"], v3.RustRuleOpponent) for e in pool.entries)


def test_v3_1_checkpoint_metadata_selects_v3_1_opponent_for_resolver_paths(tmp_path, monkeypatch):
    import train_v3

    ckpt = tmp_path / "model.zip"
    ckpt.write_bytes(b"fake")
    ckpt.with_suffix(ckpt.suffix + ".meta.json").write_text(
        '{"space_version": "v3.1"}',
        encoding="utf-8",
    )

    class FakeV3Opponent:
        def __init__(self, model_path, device="cuda", deterministic=False):
            self.model_path = model_path
            self.device = device
            self.deterministic = deterministic

        def __call__(self, obs):
            raise AssertionError("V3 wrapper should not be used for V3.1 checkpoint metadata")

    class FakeV31Opponent(FakeV3Opponent):
        def __call__(self, obs):
            batch, num_opps, _ = obs.shape
            out = np.zeros((batch, num_opps, N, 3), dtype=np.float32)
            out[..., 0] = 2.0
            out[..., 2] = 4.0
            return out

    monkeypatch.setattr(train_v3, "SB3OpponentV3", FakeV3Opponent)
    monkeypatch.setattr(train_v3, "SB3OpponentV3_1", FakeV31Opponent)

    obs = np.zeros((2, 3, 10), dtype=np.float32)

    resolved = [
        train_v3.resolve_single_opponent({"type": "v3_checkpoint", "path": str(ckpt)}, device="cpu"),
        train_v3.resolve_gen_opponent(
            "self",
            latest_model_path=str(ckpt),
            current_generation=1,
            save_dir=str(tmp_path),
            run_name="run__",
            device="cpu",
        ),
    ]

    for spec in (
        str(ckpt),
        {"type": "v3_checkpoint", "path": str(ckpt), "weight": 1.0},
        {"type": "self_pool", "latest_weight": 1.0},
    ):
        opponent = train_v3.resolve_gen_opponent(
            spec,
            opponent_specs=[spec],
            mix_opponents_per_episode=spec != {"type": "self_pool", "latest_weight": 1.0},
            latest_model_path=str(ckpt),
            current_generation=1,
            save_dir=str(tmp_path),
            run_name="run__",
            device="cpu",
        )
        if isinstance(opponent, train_v3.OpponentPoolV3):
            resolved.extend(entry["opponent"] for entry in opponent.entries)
        else:
            resolved.append(opponent)

    assert resolved
    for opponent in resolved:
        assert isinstance(opponent, FakeV31Opponent)
        assert opponent(obs).shape == (2, 3, N, 3)
