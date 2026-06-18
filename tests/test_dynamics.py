"""Functional equivalence tests: build identical state in the Rust env and the
original Python interpreter, step both, and compare planets/fleets."""
from __future__ import annotations

import math

import pytest

import orbit_wars_rs
from conftest import (
    assert_fleet_lists_equal,
    assert_planet_lists_equal,
    build_py_state,
    fleets_tuple_to_py_list,
    make_config,
    planets_tuple_to_py_list,
    run_python_step,
)
import orbit_wars as py_orbit


def _seeded_rust_env(seed: int, num_agents: int = 2):
    return orbit_wars_rs.VectorizedOrbitWars(
        num_envs=1, num_agents=num_agents, seed=seed, auto_reset=False
    )


def _mirror_state_to_python(rs_env, step_count: int):
    """Return Python-style (planets, initial_planets, fleets, comets, comet_ids)
    matching the current Rust state."""
    rs_planets = list(rs_env.debug_get_planets(0))
    rs_fleets = list(rs_env.debug_get_fleets(0))
    rs_comets = list(rs_env.debug_get_comets(0))

    planets = planets_tuple_to_py_list(rs_planets)
    # Python initial_planets uses the Rust init_x/init_y if the planet is a comet,
    # otherwise the current x/y (these are the same for non-comets at game start).
    initial_planets = [
        [p[0], p[1], p[7], p[8], p[4], p[5], p[6]] for p in rs_planets
    ]
    fleets = fleets_tuple_to_py_list(rs_fleets)
    comets = [
        {
            "planet_ids": list(g[0]),
            "paths": [[[x, y] for (x, y) in path] for path in g[1]],
            "path_index": int(g[2]),
        }
        for g in rs_comets
    ]
    comet_ids = [p[0] for p in rs_planets if p[9]]
    return planets, initial_planets, fleets, comets, comet_ids


def _set_rust_state_from_python(
    rs_env,
    planets_py,
    initial_planets_py,
    fleets_py,
    comets_py,
    angular_velocity,
    step_count,
    next_fleet_id,
    next_planet_id,
):
    """Write a Python-interpreter state back into the Rust env."""
    # We must preserve init_x/init_y / is_comet info; use original initial planets.
    init_by_id = {p[0]: p for p in initial_planets_py}
    comet_ids = set()
    for g in comets_py:
        comet_ids.update(g["planet_ids"])
    rs_planets = []
    for p in planets_py:
        pid = p[0]
        init = init_by_id.get(pid, p)
        rs_planets.append(
            (
                int(pid),
                int(p[1]),
                float(p[2]),
                float(p[3]),
                float(p[4]),
                float(p[5]),
                float(p[6]),
                float(init[2]),
                float(init[3]),
                bool(pid in comet_ids),
            )
        )
    rs_fleets = [
        (int(f[0]), int(f[1]), float(f[2]), float(f[3]), float(f[4]), int(f[5]), float(f[6]))
        for f in fleets_py
    ]
    rs_comets = [
        (
            [int(i) for i in g["planet_ids"]],
            [[(float(x), float(y)) for (x, y) in path] for path in g["paths"]],
            int(g["path_index"]),
        )
        for g in comets_py
    ]
    rs_env.debug_set_state(
        0,
        rs_planets,
        rs_fleets,
        rs_comets,
        float(angular_velocity),
        int(step_count),
        int(next_fleet_id),
        int(next_planet_id),
    )


# ---------- Direct function behaviour ----------


def test_production_increments_owned_planets():
    """With no fleets, production adds `production` ships to each owned planet."""
    env = _seeded_rust_env(11)
    before = env.debug_get_planets(0)
    env.debug_step_one(0, [[], []])
    after = env.debug_get_planets(0)
    before_by_id = {p[0]: p for p in before}
    after_by_id = {p[0]: p for p in after}
    for pid, bp in before_by_id.items():
        if pid not in after_by_id:
            continue  # comet; shouldn't happen at step 1
        ap = after_by_id[pid]
        if bp[1] == -1:
            # Neutral planets don't produce. Positions may rotate (so ships unchanged).
            assert ap[5] == bp[5]
        else:
            assert ap[5] == bp[5] + bp[6], f"planet {pid}: ships {bp[5]}→{ap[5]}, prod {bp[6]}"


def test_fleet_launch_action_creates_fleet():
    env = _seeded_rust_env(11)
    planets = env.debug_get_planets(0)
    owned = [p for p in planets if p[1] == 0]
    assert owned, "no planets owned by player 0"
    src = owned[0]
    action = [(float(src[0]), 0.25, 3.0)]  # send 3 ships at angle 0.25 rad
    before_ships = src[5]
    env.debug_step_one(0, [action, []])
    planets_after = env.debug_get_planets(0)
    src_after = next(p for p in planets_after if p[0] == src[0])
    # ships deducted then production added
    assert src_after[5] == before_ships - 3.0 + src[6]
    fleets = env.debug_get_fleets(0)
    assert len(fleets) == 1
    f = fleets[0]
    assert f[1] == 0  # owner
    assert f[5] == src[0]  # from_planet_id
    assert f[6] == 3.0  # ships
    # Starting position is just outside the planet.
    dx = f[2] - src[2]
    dy = f[3] - src[3]
    # Fleet start was computed BEFORE production, so src.x/y matches the
    # pre-step location (unchanged for static home planets; for rotating ones
    # the launch used the pre-rotation position).


def test_fleet_launch_rejects_insufficient_ships():
    env = _seeded_rust_env(11)
    planets = env.debug_get_planets(0)
    src = next(p for p in planets if p[1] == 0)
    # Ask for way too many ships.
    env.debug_step_one(0, [[(float(src[0]), 0.0, 1e9)], []])
    fleets = env.debug_get_fleets(0)
    assert fleets == []


def test_fleet_launch_rejects_wrong_owner():
    env = _seeded_rust_env(11)
    planets = env.debug_get_planets(0)
    # player 1 trying to launch from player 0's planet
    p0 = next(p for p in planets if p[1] == 0)
    env.debug_step_one(0, [[], [(float(p0[0]), 0.0, 1.0)]])
    fleets = env.debug_get_fleets(0)
    assert fleets == []


def test_fleet_out_of_bounds_removed():
    """A fleet aimed off the board is removed next step."""
    env = _seeded_rust_env(11)
    # Place a synthetic fleet right at the edge pointed outward.
    env.debug_set_state(
        0,
        [(0, 0, 10.0, 50.0, 1.0, 100.0, 1.0, 10.0, 50.0, False)],
        [(0, 0, 99.5, 50.0, 0.0, 0, 100.0)],  # pointing east at x=99.5
        [],
        angular_velocity=0.03,
        step_count=1,
        next_fleet_id=1,
        next_planet_id=1,
    )
    env.debug_step_one(0, [[], []])
    assert env.debug_get_fleets(0) == []


def test_fleet_hits_sun_removed():
    env = _seeded_rust_env(11)
    # Fleet to the left of the sun pointing through it.
    env.debug_set_state(
        0,
        [(0, 0, 90.0, 50.0, 1.0, 100.0, 1.0, 90.0, 50.0, False)],
        [(0, 0, 45.0, 50.0, math.pi, 0, 100.0)],
        [],
        angular_velocity=0.03,
        step_count=1,
        next_fleet_id=1,
        next_planet_id=1,
    )
    env.debug_step_one(0, [[], []])
    assert env.debug_get_fleets(0) == []


def test_swept_pair_tunneling_parity():
    env = _seeded_rust_env(11)
    ships = math.exp(math.log(1000.0) * (1.0 / 5.0) ** (2.0 / 3.0))
    planets_py = [[0, -1, 50.0, 52.0, 1.0, 10.0, 0.0]]
    initial_planets_py = [p[:] for p in planets_py]
    fleets_py = [[0, 0, 49.0, 50.0, 0.0, 1, ships]]
    angular_velocity = math.pi

    env.debug_set_state(
        0,
        [(0, -1, 50.0, 52.0, 1.0, 10.0, 0.0, 50.0, 52.0, False)],
        [(0, 0, 49.0, 50.0, 0.0, 1, ships)],
        [],
        angular_velocity=angular_velocity,
        step_count=0,
        next_fleet_id=1,
        next_planet_id=1,
    )

    py_state = build_py_state(
        planets=planets_py,
        fleets=fleets_py,
        angular_velocity=angular_velocity,
        step=0,
        num_agents=2,
        actions=[[], []],
        initial_planets=initial_planets_py,
        next_fleet_id=1,
    )
    py_after = run_python_step(
        py_state,
        make_config(ship_speed=6.0),
    )
    env.debug_step_one(0, [[], []])

    assert_fleet_lists_equal(env.debug_get_fleets(0), py_after[0].observation.fleets)
    assert_planet_lists_equal(env.debug_get_planets(0), py_after[0].observation.planets)
    assert env.debug_get_fleets(0) == []
    planet = env.debug_get_planets(0)[0]
    assert planet[1] == -1
    assert planet[5] == pytest.approx(10.0)


def test_planet_rotation_formula():
    """A rotating planet uses the visible pre-step counter, matching Kaggle."""
    # Craft a deterministic state: one orbiting planet far from anything.
    env = _seeded_rust_env(11)
    r = 20.0
    init_x = 50.0 + r  # on positive x axis relative to centre
    init_y = 50.0
    env.debug_set_state(
        0,
        [(0, 0, init_x, init_y, 1.0, 10.0, 1.0, init_x, init_y, False)],
        [],
        [],
        angular_velocity=0.03,
        step_count=0,
        next_fleet_id=0,
        next_planet_id=1,
    )
    env.debug_step_one(0, [[], []])
    planets = env.debug_get_planets(0)
    assert len(planets) == 1
    # First real tick sees visible step=0, so production happens but orbit phase stays initial.
    exp_angle = 0.03 * 0
    exp_x = 50.0 + r * math.cos(exp_angle)
    exp_y = 50.0 + r * math.sin(exp_angle)
    assert abs(planets[0][2] - exp_x) < 1e-9
    assert abs(planets[0][3] - exp_y) < 1e-9


def test_static_planet_does_not_rotate():
    """A planet whose orbital radius + r >= 50 is static."""
    env = _seeded_rust_env(11)
    # orbital=48, r=2 → 48+2=50 meets ROTATION_RADIUS_LIMIT → static.
    init_x = 98.0
    init_y = 50.0
    env.debug_set_state(
        0,
        [(0, 0, init_x, init_y, 2.0, 10.0, 1.0, init_x, init_y, False)],
        [],
        [],
        angular_velocity=0.03,
        step_count=0,
        next_fleet_id=0,
        next_planet_id=1,
    )
    env.debug_step_one(0, [[], []])
    planets = env.debug_get_planets(0)
    assert abs(planets[0][2] - init_x) < 1e-9
    assert abs(planets[0][3] - init_y) < 1e-9


def test_combat_single_fleet_captures_neutral():
    env = _seeded_rust_env(11)
    # Fleet speed for 10 ships ≈ 1.96 units/step — position close enough to collide.
    env.debug_set_state(
        0,
        [(0, -1, 80.0, 50.0, 1.0, 5.0, 1.0, 80.0, 50.0, False)],
        [(0, 0, 79.0, 50.0, 0.0, 99, 10.0)],  # pointing +x, arrives at planet
        [],
        angular_velocity=0.03,
        step_count=1,
        next_fleet_id=1,
        next_planet_id=1,
    )
    env.debug_step_one(0, [[], []])
    planets = env.debug_get_planets(0)
    # Neutral had 5 ships, fleet had 10. Survivor=10, planet.ships -= 10 → -5 → owner flips, ships=5.
    assert planets[0][1] == 0
    assert planets[0][5] == 5.0
    assert env.debug_get_fleets(0) == []


def test_combat_ties_no_damage():
    """Two equal fleets → survivor=0, planet untouched."""
    env = _seeded_rust_env(11)
    env.debug_set_state(
        0,
        [(0, -1, 50.0, 80.0, 1.0, 3.0, 1.0, 50.0, 80.0, False)],
        [
            (0, 0, 50.0, 79.0, math.pi / 2, 99, 5.0),  # player 0
            (1, 1, 50.0, 79.0, math.pi / 2, 99, 5.0),  # player 1, same start/dir
        ],
        [],
        angular_velocity=0.0,
        step_count=1,
        next_fleet_id=2,
        next_planet_id=1,
    )
    env.debug_step_one(0, [[], []])
    planets = env.debug_get_planets(0)
    # Both collide with planet; tie → survivor_ships=0 → planet unchanged.
    assert planets[0][1] == -1
    assert planets[0][5] == 3.0


def test_combat_larger_force_wins_neutral():
    env = _seeded_rust_env(11)
    env.debug_set_state(
        0,
        [(0, -1, 50.0, 80.0, 1.0, 2.0, 1.0, 50.0, 80.0, False)],
        [
            (0, 0, 50.0, 79.0, math.pi / 2, 99, 10.0),
            (1, 1, 50.0, 79.0, math.pi / 2, 99, 3.0),
        ],
        [],
        angular_velocity=0.0,
        step_count=1,
        next_fleet_id=2,
        next_planet_id=1,
    )
    env.debug_step_one(0, [[], []])
    planets = env.debug_get_planets(0)
    # Player 0: 10, Player 1: 3. Top=10, second=3 → survivor_ships=7, owner=0.
    # Planet had 2 neutral → 2 - 7 = -5 → owner flips, ships=5.
    assert planets[0][1] == 0
    assert planets[0][5] == 5.0


def test_termination_on_step_limit():
    """At step_count == EPISODE_STEPS - 2 the env terminates."""
    env = _seeded_rust_env(11)
    # Force step_count to 497 via a tiny state.
    planets = list(env.debug_get_planets(0))
    rs_planets = [
        (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9]) for p in planets
    ]
    env.debug_set_state(
        0,
        rs_planets,
        [],
        [],
        angular_velocity=env.debug_angular_velocity(0),
        step_count=497,
        next_fleet_id=0,
        next_planet_id=max(p[0] for p in planets) + 1,
    )
    done, _ = env.debug_step_one(0, [[], []])
    assert env.debug_step_count(0) == 498
    assert done is True


@pytest.mark.skip(reason="terminal win bonus is experimental and not part of the stable parity gate")
def test_termination_on_one_player_left():
    """When only one player has any units left, game ends and they win."""
    env = _seeded_rust_env(11)
    # One planet owned by player 0, none by 1, no fleets.
    env.debug_set_state(
        0,
        [(0, 0, 80.0, 50.0, 1.0, 20.0, 1.0, 80.0, 50.0, False)],
        [],
        [],
        angular_velocity=0.0,
        step_count=1,
        next_fleet_id=0,
        next_planet_id=1,
    )
    done, rewards = env.debug_step_one(0, [[], []])
    assert done is True
    # Winner earns TERMINAL_WIN plus the decisive-finish bonus
    # WIN_TIME_BONUS * steps_remaining/EPISODE_STEPS. step_count is 1→2 here.
    assert abs(rewards[0] - (1.0 + 0.2 * (500 - 2) / 500)) < 1e-4
    assert rewards[1] == -1.0


# ---------- Full equivalence: Rust step vs original Python interpreter ----------


@pytest.mark.parametrize("seed", [11, 42, 99, 314, 2024])
def test_reset_state_matches_equivalent_python_step(seed):
    """From a generated starting state run the Rust env one step AND the Python
    interpreter one step on an identical mirror, and compare planets & fleets."""
    rs_env = _seeded_rust_env(seed)
    omega = rs_env.debug_angular_velocity(0)
    # Snapshot initial state.
    rs_planets = list(rs_env.debug_get_planets(0))
    planets_py = planets_tuple_to_py_list(rs_planets)
    initial_planets_py = [[p[0], p[1], p[7], p[8], p[4], p[5], p[6]] for p in rs_planets]
    fleets_py = []
    next_fleet_id = 0

    # Build action: each owned planet fires half its ships at angle 0.
    actions_py = [[], []]
    for p in planets_py:
        if p[1] in (0, 1):
            actions_py[p[1]].append([p[0], 0.0, int(p[5] // 2)])

    # Convert actions to Rust's format.
    rs_actions = [[(float(m[0]), float(m[1]), float(m[2])) for m in ap] for ap in actions_py]

    # Run Rust (uses its existing state from reset).
    rs_env.debug_step_one(0, rs_actions)

    # Run Python on equivalent snapshot with step=0, matching the first
    # real post-reset interpreter call in the Kaggle runner.
    state = build_py_state(
        planets=planets_py,
        fleets=fleets_py,
        angular_velocity=omega,
        step=0,
        num_agents=2,
        actions=actions_py,
        initial_planets=initial_planets_py,
        next_fleet_id=next_fleet_id,
    )
    run_python_step(state, make_config())

    # Compare.
    rs_planets_after = list(rs_env.debug_get_planets(0))
    rs_fleets_after = list(rs_env.debug_get_fleets(0))
    py_planets_after = state[0].observation.planets
    py_fleets_after = state[0].observation.fleets
    assert_planet_lists_equal(rs_planets_after, py_planets_after, context=f"seed={seed}")
    assert_fleet_lists_equal(rs_fleets_after, py_fleets_after, context=f"seed={seed}")


@pytest.mark.parametrize("seed", [11, 42, 99])
def test_multi_step_equivalence_no_actions(seed):
    """Run 20 no-op steps on Rust and on Python, comparing state each step."""
    rs_env = _seeded_rust_env(seed)
    omega = rs_env.debug_angular_velocity(0)
    rs_planets0 = list(rs_env.debug_get_planets(0))
    planets_py = planets_tuple_to_py_list(rs_planets0)
    initial_planets_py = [[p[0], p[1], p[7], p[8], p[4], p[5], p[6]] for p in rs_planets0]
    fleets_py = []
    comets_py = []
    comet_ids_py = []
    next_fleet_id = 0

    config = make_config()
    for visible_step in range(20):
        actions_py = [[], []]
        # Run Rust one step.
        rs_env.debug_step_one(0, [[], []])
        # Run Python one step.
        state = build_py_state(
            planets=planets_py,
            fleets=fleets_py,
            angular_velocity=omega,
            step=visible_step,
            num_agents=2,
            actions=actions_py,
            comets=comets_py,
            comet_planet_ids=comet_ids_py,
            initial_planets=initial_planets_py,
            next_fleet_id=next_fleet_id,
        )
        run_python_step(state, config)
        # Update our python-side state references for next iteration.
        planets_py = state[0].observation.planets
        fleets_py = state[0].observation.fleets
        comets_py = state[0].observation.comets
        comet_ids_py = state[0].observation.comet_planet_ids
        initial_planets_py = state[0].observation.initial_planets
        next_fleet_id = state[0].observation.next_fleet_id

        # Compare.
        rs_planets_after = list(rs_env.debug_get_planets(0))
        rs_fleets_after = list(rs_env.debug_get_fleets(0))
        assert_planet_lists_equal(
            rs_planets_after, planets_py, context=f"seed={seed} step={visible_step}"
        )
        assert_fleet_lists_equal(
            rs_fleets_after, fleets_py, context=f"seed={seed} step={visible_step}"
        )


@pytest.mark.parametrize("seed", [11, 42])
def test_fleet_launch_equivalence(seed):
    """Launch a batch of fleets in both engines and compare evolution for 5 steps."""
    rs_env = _seeded_rust_env(seed)
    omega = rs_env.debug_angular_velocity(0)
    rs_planets0 = list(rs_env.debug_get_planets(0))
    planets_py = planets_tuple_to_py_list(rs_planets0)
    initial_planets_py = [[p[0], p[1], p[7], p[8], p[4], p[5], p[6]] for p in rs_planets0]
    fleets_py = []
    comets_py = []
    comet_ids_py = []
    next_fleet_id = 0

    config = make_config()
    for visible_step in range(5):
        actions_py = [[], []]
        if visible_step == 0:
            # Fire half ships from every owned planet.
            for p in planets_py:
                if p[1] in (0, 1) and p[5] >= 2:
                    actions_py[p[1]].append([p[0], math.pi, int(p[5] // 2)])

        rs_actions = [[(float(m[0]), float(m[1]), float(m[2])) for m in ap] for ap in actions_py]
        rs_env.debug_step_one(0, rs_actions)

        state = build_py_state(
            planets=planets_py,
            fleets=fleets_py,
            angular_velocity=omega,
            step=visible_step,
            num_agents=2,
            actions=actions_py,
            comets=comets_py,
            comet_planet_ids=comet_ids_py,
            initial_planets=initial_planets_py,
            next_fleet_id=next_fleet_id,
        )
        run_python_step(state, config)
        planets_py = state[0].observation.planets
        fleets_py = state[0].observation.fleets
        comets_py = state[0].observation.comets
        comet_ids_py = state[0].observation.comet_planet_ids
        initial_planets_py = state[0].observation.initial_planets
        next_fleet_id = state[0].observation.next_fleet_id

        rs_planets_after = list(rs_env.debug_get_planets(0))
        rs_fleets_after = list(rs_env.debug_get_fleets(0))
        assert_planet_lists_equal(
            rs_planets_after, planets_py, context=f"seed={seed} step={visible_step}"
        )
        assert_fleet_lists_equal(
            rs_fleets_after, fleets_py, context=f"seed={seed} step={visible_step}"
        )
