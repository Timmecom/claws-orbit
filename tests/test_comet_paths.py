"""Comet path generation is invoked indirectly via env stepping: the Rust env
spawns comets at steps in COMET_SPAWN_STEPS. We drive an env forward to those
steps and verify the invariants the Python version enforces."""
from __future__ import annotations

import math

import orbit_wars_rs
from orbit_wars_rs import (
    BOARD_SIZE,
    CENTER,
    COMET_RADIUS,
    COMET_SPAWN_STEPS,
    SUN_RADIUS,
)


def _run_to_step(env, target_step: int):
    """Advance env 0 to (just past) `target_step` using null actions."""
    num_agents = env.num_agents
    while env.debug_step_count(0) < target_step:
        actions = [[] for _ in range(num_agents)]
        env.debug_step_one(0, actions)


def test_comets_spawn_by_first_step_range():
    """After step COMET_SPAWN_STEPS[0] comets should exist (they spawn with
    spawn_step = step+1, i.e., Python step=49 spawns with spawn_step=50)."""
    # Try multiple seeds — the occasional seed may fail path generation
    # (no valid trajectory in 300 attempts). Require spawn in most cases.
    spawn_count = 0
    for seed in range(20):
        env = orbit_wars_rs.VectorizedOrbitWars(1, 2, seed, auto_reset=False)
        _run_to_step(env, COMET_SPAWN_STEPS[0])
        comets = env.debug_get_comets(0)
        if comets:
            spawn_count += 1
    # Path generation is stochastic but should succeed more often than not.
    assert spawn_count >= 10, f"Only {spawn_count}/20 seeds spawned comets"


def test_comet_group_is_four_symmetric_paths():
    for seed in range(20):
        env = orbit_wars_rs.VectorizedOrbitWars(1, 2, seed, auto_reset=False)
        _run_to_step(env, COMET_SPAWN_STEPS[0])
        comets = env.debug_get_comets(0)
        if not comets:
            continue
        planet_ids, paths, path_index = comets[0]
        assert len(paths) == 4, f"seed {seed}: {len(paths)} paths, expected 4"
        assert len(planet_ids) == 4
        # Each path must have same length.
        lens = [len(p) for p in paths]
        assert len(set(lens)) == 1, f"seed {seed}: path lens {lens}"
        L = lens[0]
        assert 5 <= L <= 40, f"seed {seed}: path length {L} outside [5,40]"
        # Verify 4-fold rotational symmetry.
        for i in range(L):
            x0, y0 = paths[0][i]
            x1, y1 = paths[1][i]
            x2, y2 = paths[2][i]
            x3, y3 = paths[3][i]
            assert abs((BOARD_SIZE - y0) - x1) < 1e-9
            assert abs(x0 - y1) < 1e-9
            assert abs((BOARD_SIZE - y1) - x3) < 1e-9
            assert abs(x1 - y3) < 1e-9
            assert abs((BOARD_SIZE - y3) - x2) < 1e-9
            assert abs(x3 - y2) < 1e-9


def test_comet_paths_on_board():
    for seed in range(10):
        env = orbit_wars_rs.VectorizedOrbitWars(1, 2, seed, auto_reset=False)
        _run_to_step(env, COMET_SPAWN_STEPS[0])
        comets = env.debug_get_comets(0)
        if not comets:
            continue
        planet_ids, paths, _ = comets[0]
        for path in paths:
            for (x, y) in path:
                assert 0.0 <= x <= BOARD_SIZE + 1e-9
                assert 0.0 <= y <= BOARD_SIZE + 1e-9


def test_comet_paths_avoid_sun():
    for seed in range(10):
        env = orbit_wars_rs.VectorizedOrbitWars(1, 2, seed, auto_reset=False)
        _run_to_step(env, COMET_SPAWN_STEPS[0])
        comets = env.debug_get_comets(0)
        if not comets:
            continue
        for path in comets[0][1]:
            for (x, y) in path:
                d = math.hypot(x - CENTER, y - CENTER)
                assert d >= SUN_RADIUS + COMET_RADIUS - 1e-6


def test_comet_step_distance_is_speed():
    """Consecutive comet path points are ~COMET_SPEED (4) apart in arc length."""
    from orbit_wars_rs import COMET_SPEED
    for seed in range(10):
        env = orbit_wars_rs.VectorizedOrbitWars(1, 2, seed, auto_reset=False)
        _run_to_step(env, COMET_SPAWN_STEPS[0])
        comets = env.debug_get_comets(0)
        if not comets:
            continue
        path = comets[0][1][0]
        if len(path) < 2:
            continue
        dists = [
            math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
            for i in range(len(path) - 1)
        ]
        # Tolerance is generous because the algorithm resamples a dense curve
        # at arc-length multiples of COMET_SPEED; residuals are at most ~1 sample.
        for d in dists:
            assert 0.5 * COMET_SPEED <= d <= 1.5 * COMET_SPEED, f"seed {seed}: step {d}"


def test_comet_planets_marked_comet():
    for seed in range(10):
        env = orbit_wars_rs.VectorizedOrbitWars(1, 2, seed, auto_reset=False)
        _run_to_step(env, COMET_SPAWN_STEPS[0])
        comets = env.debug_get_comets(0)
        if not comets:
            continue
        comet_ids = set(comets[0][0])
        planets = env.debug_get_planets(0)
        for p in planets:
            if p[0] in comet_ids:
                assert p[9] is True, f"seed {seed}: comet planet {p[0]} not marked"
                assert p[4] == COMET_RADIUS
                assert p[6] == 1.0  # COMET_PRODUCTION


def test_comet_expires_after_path():
    """After the path is exhausted the comet and its planet are removed."""
    for seed in range(5):
        env = orbit_wars_rs.VectorizedOrbitWars(1, 2, seed, auto_reset=False)
        # Advance to first spawn.
        _run_to_step(env, COMET_SPAWN_STEPS[0])
        comets = env.debug_get_comets(0)
        if not comets:
            continue
        path_len = len(comets[0][1][0])
        initial_ids = set(comets[0][0])
        # Step forward enough for all path entries to be consumed.
        for _ in range(path_len + 2):
            env.debug_step_one(0, [[] for _ in range(env.num_agents)])
        comets_after = env.debug_get_comets(0)
        # The group should be gone (or at least our original comet IDs).
        remaining_ids = set()
        for g in comets_after:
            remaining_ids.update(g[0])
        assert initial_ids.isdisjoint(remaining_ids)
        planet_ids = {p[0] for p in env.debug_get_planets(0)}
        assert initial_ids.isdisjoint(planet_ids)
