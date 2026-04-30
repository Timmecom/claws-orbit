from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

import orbit_wars_rs
from conftest import (
    build_py_state,
    make_config,
    planets_tuple_to_py_list,
)
import orbit_wars as py_orbit


def _assert_comets_equal(rs_comets: list[tuple], py_comets: list[dict]) -> None:
    assert len(rs_comets) == len(py_comets)
    for (rs_ids, rs_paths, rs_index), py_group in zip(rs_comets, py_comets, strict=True):
        assert list(rs_ids) == list(py_group["planet_ids"])
        assert int(rs_index) == int(py_group["path_index"])
        assert len(rs_paths) == len(py_group["paths"])
        for rs_path, py_path in zip(rs_paths, py_group["paths"], strict=True):
            assert len(rs_path) == len(py_path)
            for (rx, ry), (px, py) in zip(rs_path, py_path, strict=True):
                assert math.isclose(rx, px, abs_tol=1e-9)
                assert math.isclose(ry, py, abs_tol=1e-9)


def test_first_comet_spawn_matches_python_reference() -> None:
    for seed in (11, 42, 99):
        rs_env = orbit_wars_rs.VectorizedOrbitWars(
            num_envs=1, num_agents=2, seed=seed, auto_reset=False
        )
        angular_velocity = rs_env.debug_angular_velocity(0)
        episode_seed = rs_env.debug_episode_seed(0)
        rs_planets0 = list(rs_env.debug_get_planets(0))
        py_env = SimpleNamespace(configuration=make_config(), done=False, info={"seed": episode_seed})

        planets_py = planets_tuple_to_py_list(rs_planets0)
        initial_planets_py = [[p[0], p[1], p[7], p[8], p[4], p[5], p[6]] for p in rs_planets0]
        fleets_py: list[list[float]] = []
        comets_py: list[dict] = []
        comet_ids_py: list[int] = []
        next_fleet_id = 0

        for step in range(1, 50):
            rs_env.debug_step_one(0, [[], []])
            state = build_py_state(
                planets=planets_py,
                fleets=fleets_py,
                angular_velocity=angular_velocity,
                step=step,
                num_agents=2,
                actions=[[], []],
                comets=comets_py,
                comet_planet_ids=comet_ids_py,
                initial_planets=initial_planets_py,
                next_fleet_id=next_fleet_id,
            )
            py_orbit.interpreter(state, py_env)
            planets_py = state[0].observation.planets
            fleets_py = state[0].observation.fleets
            comets_py = state[0].observation.comets
            comet_ids_py = state[0].observation.comet_planet_ids
            initial_planets_py = state[0].observation.initial_planets
            next_fleet_id = state[0].observation.next_fleet_id

        rs_comets = list(rs_env.debug_get_comets(0))
        assert rs_comets, f"seed={seed} did not spawn a comet group in Rust"
        assert comets_py, f"seed={seed} did not spawn a comet group in Python"
        _assert_comets_equal(rs_comets, comets_py)

        rs_planets = list(rs_env.debug_get_planets(0))
        rs_by_id = {int(p[0]): p for p in rs_planets}
        py_by_id = {int(p[0]): p for p in planets_py}
        assert set(rs_by_id) == set(py_by_id)
        for pid in rs_by_id:
            rp = rs_by_id[pid]
            pp = py_by_id[pid]
            assert int(rp[1]) == int(pp[1])
            assert np.allclose([rp[2], rp[3], rp[4], rp[5], rp[6]], pp[2:7], atol=1e-9)
