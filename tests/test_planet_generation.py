"""Property tests for Rust planet generation.

The original Python generator uses unseeded `random`, so we can't compare exact
values. Instead we verify the same structural invariants the Python code tries
to enforce."""
from __future__ import annotations

import math

import pytest

import orbit_wars_rs
from orbit_wars_rs import (
    BOARD_SIZE,
    CENTER,
    PLANET_CLEARANCE,
    ROTATION_RADIUS_LIMIT,
    SUN_RADIUS,
)


def _is_rotating(x, y, r):
    orbital = math.hypot(x - CENTER, y - CENTER)
    return orbital + r < ROTATION_RADIUS_LIMIT


@pytest.fixture(scope="module")
def seeds_range():
    return list(range(32))


def _fresh_env(seed: int, num_agents: int = 2):
    env = orbit_wars_rs.VectorizedOrbitWars(
        num_envs=1, num_agents=num_agents, seed=seed, auto_reset=False
    )
    return env


def test_generates_planets_per_seed(seeds_range):
    for seed in seeds_range:
        env = _fresh_env(seed)
        planets = env.debug_get_planets(0)
        assert len(planets) >= 4, f"seed {seed}: fewer than 1 group"
        # must be a multiple of 4 (symmetric quadrant groups)
        assert len(planets) % 4 == 0


def test_planets_fit_inside_board(seeds_range):
    for seed in seeds_range:
        env = _fresh_env(seed)
        planets = env.debug_get_planets(0)
        for p in planets:
            _, _, x, y, r, *_ = p
            # static planets must fit the board; rotating planets must fit their swept circle
            if _is_rotating(x, y, r):
                # fits swept circle inside board
                orbital = math.hypot(x - CENTER, y - CENTER)
                assert orbital + r <= ROTATION_RADIUS_LIMIT + 1e-6
            else:
                assert x - r >= -1e-9, f"x={x} r={r}"
                assert x + r <= BOARD_SIZE + 1e-9
                assert y - r >= -1e-9
                assert y + r <= BOARD_SIZE + 1e-9


def test_no_initial_overlap(seeds_range):
    for seed in seeds_range:
        env = _fresh_env(seed)
        planets = env.debug_get_planets(0)
        for i, p in enumerate(planets):
            for q in planets[i + 1 :]:
                d = math.hypot(p[2] - q[2], p[3] - q[3])
                # Allow a tiny epsilon for floating point.
                assert d + 1e-6 >= p[4] + q[4] + PLANET_CLEARANCE, (
                    f"seed {seed}: planets {p[0]}/{q[0]} overlap: d={d} needs>={p[4]+q[4]+PLANET_CLEARANCE}"
                )


def test_rotating_vs_static_clearance(seeds_range):
    """A rotating planet must never enter the exclusion zone of a static planet
    at any rotation angle — implied by |orbital_r_1 - orbital_r_2| >= r1+r2+clearance."""
    for seed in seeds_range:
        env = _fresh_env(seed)
        planets = env.debug_get_planets(0)
        for i, p in enumerate(planets):
            p_orb = math.hypot(p[2] - CENTER, p[3] - CENTER)
            p_rot = _is_rotating(p[2], p[3], p[4])
            for q in planets[i + 1 :]:
                q_orb = math.hypot(q[2] - CENTER, q[3] - CENTER)
                q_rot = _is_rotating(q[2], q[3], q[4])
                if p_rot != q_rot:
                    # one rotating, one static
                    assert abs(p_orb - q_orb) + 1e-6 >= p[4] + q[4] + PLANET_CLEARANCE


def test_symmetric_quadrants(seeds_range):
    """Planets are generated in groups of 4 mirrored across both axes of the
    board (Q1, Q2, Q3, Q4)."""
    for seed in seeds_range:
        env = _fresh_env(seed)
        planets = env.debug_get_planets(0)
        for g in range(0, len(planets), 4):
            p0 = planets[g]
            p1 = planets[g + 1]
            p2 = planets[g + 2]
            p3 = planets[g + 3]
            # Radii and production identical within a group; ships may differ
            # because exactly one quadrant is the player's home (10 ships) and
            # the others are neutral with an independent random count.
            for other in (p1, p2, p3):
                assert other[4] == p0[4], f"seed {seed}: radius differs"
                assert other[6] == p0[6], f"seed {seed}: production differs"
            # Mirror coordinates.
            assert abs((BOARD_SIZE - p0[2]) - p1[2]) < 1e-9
            assert abs(p0[3] - p1[3]) < 1e-9
            assert abs(p0[2] - p2[2]) < 1e-9
            assert abs((BOARD_SIZE - p0[3]) - p2[3]) < 1e-9
            assert abs((BOARD_SIZE - p0[2]) - p3[2]) < 1e-9
            assert abs((BOARD_SIZE - p0[3]) - p3[3]) < 1e-9


def test_neutral_at_start(seeds_range):
    """All planets except the home group are neutral (-1)."""
    for seed in seeds_range:
        env = _fresh_env(seed)
        planets = env.debug_get_planets(0)
        owned = [p for p in planets if p[1] != -1]
        # Exactly num_agents owned planets.
        assert len(owned) == 2, f"seed {seed}: {len(owned)} owned"
        # Owned planets always start with exactly 10 ships.
        for p in owned:
            assert p[5] == 10.0


def test_no_planet_inside_sun(seeds_range):
    for seed in seeds_range:
        env = _fresh_env(seed)
        planets = env.debug_get_planets(0)
        for p in planets:
            d = math.hypot(p[2] - CENTER, p[3] - CENTER)
            assert d - p[4] >= 0.0, f"seed {seed}: planet {p[0]} overlaps sun"
            if _is_rotating(p[2], p[3], p[4]):
                # Phase 2 enforces a 10-unit buffer around the sun for rotating planets.
                assert d >= SUN_RADIUS + p[4] + 10.0 - 1e-6


def test_deterministic_per_seed():
    """Same seed → same planet layout."""
    env_a = _fresh_env(12345)
    env_b = _fresh_env(12345)
    a = env_a.debug_get_planets(0)
    b = env_b.debug_get_planets(0)
    assert a == b


def test_different_seeds_differ():
    """Different seeds → at least sometimes different layouts."""
    a = _fresh_env(1).debug_get_planets(0)
    b = _fresh_env(2).debug_get_planets(0)
    # Sizes may match, positions should differ.
    assert a != b


def test_4_agent_diagonal_home(seeds_range):
    """In 4-agent games the home group must be on the y=x diagonal if orbiting."""
    for seed in seeds_range:
        env = orbit_wars_rs.VectorizedOrbitWars(1, 4, seed, auto_reset=False)
        planets = env.debug_get_planets(0)
        owned = [p for p in planets if p[1] != -1]
        assert len(owned) == 4, f"seed {seed}: {len(owned)} owned in 4p"
        owners = sorted(p[1] for p in owned)
        assert owners == [0, 1, 2, 3]
        # If those owned planets are rotating, they must lie on the diagonal.
        if _is_rotating(owned[0][2], owned[0][3], owned[0][4]):
            q1 = owned[0]
            assert abs((q1[2] - CENTER) - (q1[3] - CENTER)) < 1e-2, (
                f"seed {seed}: orbiting 4p home not on diagonal: {q1}"
            )
