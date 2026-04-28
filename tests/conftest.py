"""Shared test fixtures.

These tests compare the Rust port (`orbit_wars_rs`) against the original
`python_version/orbit_wars.py`. The strategy:

  1. Reset a Rust env and read its planets via `debug_get_planets`.
  2. Seed an equivalent Python `state` with the same planets/fleets/comets.
  3. Run the Python `interpreter` on that state with fixed actions.
  4. Run the Rust `debug_step_one` on the same seeded env with the same actions.
  5. Compare planets/fleets/rewards/done between the two.

This verifies functional equivalence without requiring RNG-identical setup.
"""
from __future__ import annotations

import math
import os
import sys
from types import SimpleNamespace

import pytest

# Make python_version/ importable.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PY_DIR = os.path.abspath(os.path.join(_HERE, "..", "python_version"))
if _PY_DIR not in sys.path:
    sys.path.insert(0, _PY_DIR)

import orbit_wars as py_orbit  # noqa: E402
from orbit_wars_rs_bootstrap import ensure_orbit_wars_rs  # noqa: E402

orbit_wars_rs = ensure_orbit_wars_rs()  # noqa: E402


@pytest.fixture
def py_module():
    return py_orbit


@pytest.fixture
def rs_module():
    return orbit_wars_rs


def make_config(episode_steps: int = 500, ship_speed: float = 6.0, comet_speed: float = 4.0):
    return SimpleNamespace(
        episodeSteps=episode_steps,
        shipSpeed=ship_speed,
        cometSpeed=comet_speed,
    )


def planets_tuple_to_py_list(planets):
    """Convert the Rust debug_get_planets output (10-tuples) to the Python
    interpreter's internal format: [id, owner, x, y, radius, ships, production]."""
    return [[p[0], p[1], p[2], p[3], p[4], p[5], p[6]] for p in planets]


def fleets_tuple_to_py_list(fleets):
    """Rust fleet (id, owner, x, y, angle, from_planet_id, ships) → Python list."""
    return [[f[0], f[1], f[2], f[3], f[4], f[5], f[6]] for f in fleets]


def comets_tuple_to_py_list(comets):
    """Rust comet (planet_ids, paths, path_index) → Python dict."""
    return [
        {
            "planet_ids": list(pids),
            "paths": [[[x, y] for (x, y) in path] for path in paths],
            "path_index": int(pidx),
        }
        for (pids, paths, pidx) in comets
    ]


def build_py_state(
    planets,
    fleets,
    angular_velocity: float,
    step: int,
    num_agents: int,
    actions,
    comets=None,
    comet_planet_ids=None,
    initial_planets=None,
    next_fleet_id: int = 0,
):
    """Build a kaggle-environments-style state for orbit_wars.interpreter."""
    if initial_planets is None:
        initial_planets = [list(p) for p in planets]
    if comets is None:
        comets = []
    if comet_planet_ids is None:
        comet_planet_ids = []

    obs0 = SimpleNamespace(
        planets=planets,
        fleets=fleets,
        initial_planets=initial_planets,
        angular_velocity=angular_velocity,
        step=step,
        next_fleet_id=next_fleet_id,
        comets=comets,
        comet_planet_ids=list(comet_planet_ids),
        player=0,
    )
    state = [SimpleNamespace(observation=obs0, action=actions[0], status="ACTIVE", reward=0)]
    for i in range(1, num_agents):
        obs_i = SimpleNamespace(
            planets=planets,
            fleets=fleets,
            initial_planets=initial_planets,
            angular_velocity=angular_velocity,
            step=step,
            next_fleet_id=next_fleet_id,
            comets=comets,
            comet_planet_ids=comet_planet_ids,
            player=i,
        )
        state.append(SimpleNamespace(observation=obs_i, action=actions[i], status="ACTIVE", reward=0))
    return state


def run_python_step(
    state,
    config,
    done: bool = False,
):
    env_obj = SimpleNamespace(configuration=config, done=done)
    return py_orbit.interpreter(state, env_obj)


def snapshot_rs_env(rs_env, idx: int):
    return {
        "planets": list(rs_env.debug_get_planets(idx)),
        "fleets": list(rs_env.debug_get_fleets(idx)),
        "comets": list(rs_env.debug_get_comets(idx)),
        "step": rs_env.debug_step_count(idx),
        "omega": rs_env.debug_angular_velocity(idx),
        "done": rs_env.debug_done(idx),
        "rewards": list(rs_env.debug_rewards(idx)),
        "next_fleet_id": rs_env.debug_next_fleet_id(idx),
    }


def assert_planet_lists_equal(a, b, tol: float = 1e-6, context: str = ""):
    """Compare Rust planets (10-tuple) with Python planets (7-list)."""
    assert len(a) == len(b), f"{context}: planet count {len(a)} vs {len(b)}"
    # Sort by id for stable comparison.
    a_by_id = {p[0]: p for p in a}
    b_by_id = {p[0]: p for p in b}
    assert set(a_by_id) == set(b_by_id), (
        f"{context}: planet ids differ: rs={sorted(a_by_id)} py={sorted(b_by_id)}"
    )
    for pid in a_by_id:
        rp, pp = a_by_id[pid], b_by_id[pid]
        assert rp[1] == pp[1], f"{context}: planet {pid} owner rs={rp[1]} py={pp[1]}"
        assert abs(rp[2] - pp[2]) < tol, f"{context}: planet {pid} x rs={rp[2]} py={pp[2]}"
        assert abs(rp[3] - pp[3]) < tol, f"{context}: planet {pid} y rs={rp[3]} py={pp[3]}"
        assert abs(rp[4] - pp[4]) < tol, f"{context}: planet {pid} r rs={rp[4]} py={pp[4]}"
        assert abs(rp[5] - pp[5]) < tol, f"{context}: planet {pid} ships rs={rp[5]} py={pp[5]}"
        assert abs(rp[6] - pp[6]) < tol, f"{context}: planet {pid} prod rs={rp[6]} py={pp[6]}"


def assert_fleet_lists_equal(a, b, tol: float = 1e-6, context: str = ""):
    assert len(a) == len(b), f"{context}: fleet count rs={len(a)} py={len(b)}"
    a_by_id = {f[0]: f for f in a}
    b_by_id = {f[0]: f for f in b}
    assert set(a_by_id) == set(b_by_id), (
        f"{context}: fleet ids differ rs={sorted(a_by_id)} py={sorted(b_by_id)}"
    )
    for fid in a_by_id:
        rf, pf = a_by_id[fid], b_by_id[fid]
        assert rf[1] == pf[1], f"{context}: fleet {fid} owner"
        assert abs(rf[2] - pf[2]) < tol, f"{context}: fleet {fid} x rs={rf[2]} py={pf[2]}"
        assert abs(rf[3] - pf[3]) < tol, f"{context}: fleet {fid} y rs={rf[3]} py={pf[3]}"
        assert abs(rf[4] - pf[4]) < tol, f"{context}: fleet {fid} angle rs={rf[4]} py={pf[4]}"
        assert rf[5] == pf[5], f"{context}: fleet {fid} from_planet_id"
        assert abs(rf[6] - pf[6]) < tol, f"{context}: fleet {fid} ships rs={rf[6]} py={pf[6]}"
