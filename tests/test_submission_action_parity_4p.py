from __future__ import annotations

import importlib.util
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

import orbit_wars_rs
from submissions.package import _render_main, capture_constants
from test_agents_v1.kaggle_script_adapter import _build_kaggle_obs


def _load_rendered_main():
    consts = capture_constants()
    source = _render_main(consts, deterministic=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="submission_main_action_4p_"))
    try:
        main_path = tmpdir / "main.py"
        main_path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("submission_main_action_4p_test", main_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(tmpdir))
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path.pop(0)
        return module, tmpdir
    except Exception:
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise


def _make_env_for_seat(
    planets: list[tuple],
    angular_velocity: float = 0.0,
    comets: list[tuple] | None = None,
) -> orbit_wars_rs.VectorizedOrbitWars:
    env = orbit_wars_rs.VectorizedOrbitWars(num_envs=1, num_agents=4, seed=1, auto_reset=False)
    env.debug_set_state(
        0,
        planets=planets,
        fleets=[],
        comets=comets or [],
        angular_velocity=angular_velocity,
        step_count=0,
        next_fleet_id=0,
        next_planet_id=len(planets),
    )
    return env


def _package_decode_for_target_id(
    env: orbit_wars_rs.VectorizedOrbitWars,
    seat: int,
    target_planet_id: int,
) -> tuple[list[list[float]], float]:
    obs = _build_kaggle_obs(env, 0, seat)
    module, tmpdir = _load_rendered_main()
    try:
        features, mine, enemy = module._build_obs(obs, player_id=seat, num_agents=4)
        assert features.shape == (orbit_wars_rs.OBS_DIM,)
        planets = list(env.debug_get_planets(0))
        enemy_slot = None
        for idx, planet_idx in enumerate(enemy):
            if int(planets[planet_idx][0]) == target_planet_id:
                enemy_slot = idx
                break
        assert enemy_slot is not None
        target_slot = float(orbit_wars_rs.MAX_PLANETS + enemy_slot)
        action_matrix = np.zeros((orbit_wars_rs.MAX_PLANETS, 3), dtype=np.float32)
        action_matrix[0] = (1.0, target_slot, 3.0)
        return module._decode_actions(action_matrix, obs, seat, mine, enemy), target_slot
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _rust_fleets_for_target_slot(
    env: orbit_wars_rs.VectorizedOrbitWars,
    seat: int,
    target_slot: float,
) -> list[tuple]:
    actions = np.zeros((1, 4, orbit_wars_rs.MAX_PLANETS, 3), dtype=np.float32)
    actions[0, seat, 0] = (1.0, target_slot, 3.0)
    env.step_compile(actions, learner_idx=seat)
    return list(env.debug_get_fleets(0))


def _assert_package_matches_rust(
    pkg_moves: list[list[float]],
    rust_fleets: list[tuple],
    *,
    angle_tol: float,
) -> None:
    if pkg_moves:
        assert len(pkg_moves) == 1
        assert len(rust_fleets) == 1
        assert int(pkg_moves[0][0]) == int(rust_fleets[0][5])
        assert math.isclose(float(pkg_moves[0][1]), float(rust_fleets[0][4]), abs_tol=angle_tol)
        assert int(pkg_moves[0][2]) == int(rust_fleets[0][6])
    else:
        assert rust_fleets == []


def test_four_player_static_non_crossing_decode_matches_rust_all_seats() -> None:
    cases = {
        0: [
            (0, 0, 10.0, 10.0, 3.0, 100.0, 1.0, 10.0, 10.0, False),
            (1, 1, 10.0, 90.0, 3.0, 100.0, 1.0, 10.0, 90.0, False),
            (2, 2, 90.0, 10.0, 3.0, 100.0, 1.0, 90.0, 10.0, False),
            (3, 3, 90.0, 90.0, 3.0, 100.0, 1.0, 90.0, 90.0, False),
            (4, -1, 80.0, 10.0, 3.0, 10.0, 1.0, 80.0, 10.0, False),
        ],
        1: [
            (0, 0, 10.0, 10.0, 3.0, 100.0, 1.0, 10.0, 10.0, False),
            (1, 1, 10.0, 90.0, 3.0, 100.0, 1.0, 10.0, 90.0, False),
            (2, 2, 90.0, 10.0, 3.0, 100.0, 1.0, 90.0, 10.0, False),
            (3, 3, 90.0, 90.0, 3.0, 100.0, 1.0, 90.0, 90.0, False),
            (4, -1, 20.0, 10.0, 3.0, 10.0, 1.0, 20.0, 10.0, False),
        ],
        2: [
            (0, 0, 10.0, 10.0, 3.0, 100.0, 1.0, 10.0, 10.0, False),
            (1, 1, 10.0, 90.0, 3.0, 100.0, 1.0, 10.0, 90.0, False),
            (2, 2, 90.0, 10.0, 3.0, 100.0, 1.0, 90.0, 10.0, False),
            (3, 3, 90.0, 90.0, 3.0, 100.0, 1.0, 90.0, 90.0, False),
            (4, -1, 10.0, 80.0, 3.0, 10.0, 1.0, 10.0, 80.0, False),
        ],
        3: [
            (0, 0, 10.0, 10.0, 3.0, 100.0, 1.0, 10.0, 10.0, False),
            (1, 1, 10.0, 90.0, 3.0, 100.0, 1.0, 10.0, 90.0, False),
            (2, 2, 90.0, 10.0, 3.0, 100.0, 1.0, 90.0, 10.0, False),
            (3, 3, 90.0, 90.0, 3.0, 100.0, 1.0, 90.0, 90.0, False),
            (4, -1, 90.0, 20.0, 3.0, 10.0, 1.0, 90.0, 20.0, False),
        ],
    }
    for seat, planets in cases.items():
        pkg_env = _make_env_for_seat(planets)
        rust_env = _make_env_for_seat(planets)

        pkg_moves, target_slot = _package_decode_for_target_id(pkg_env, seat, target_planet_id=4)
        rust_fleets = _rust_fleets_for_target_slot(rust_env, seat, target_slot)

        _assert_package_matches_rust(pkg_moves, rust_fleets, angle_tol=1e-6)


def test_four_player_static_sun_crossing_decode_matches_rust_all_seats() -> None:
    cases = {
        0: [
            (0, 0, 10.0, 50.0, 3.0, 100.0, 1.0, 10.0, 50.0, False),
            (1, 1, 10.0, 90.0, 3.0, 100.0, 1.0, 10.0, 90.0, False),
            (2, 2, 90.0, 10.0, 3.0, 100.0, 1.0, 90.0, 10.0, False),
            (3, 3, 90.0, 90.0, 3.0, 100.0, 1.0, 90.0, 90.0, False),
            (4, -1, 90.0, 50.0, 3.0, 10.0, 1.0, 90.0, 50.0, False),
        ],
        1: [
            (0, 0, 10.0, 10.0, 3.0, 100.0, 1.0, 10.0, 10.0, False),
            (1, 1, 10.0, 90.0, 3.0, 100.0, 1.0, 10.0, 90.0, False),
            (2, 2, 90.0, 10.0, 3.0, 100.0, 1.0, 90.0, 10.0, False),
            (3, 3, 90.0, 90.0, 3.0, 100.0, 1.0, 90.0, 90.0, False),
            (4, -1, 10.0, 10.0, 3.0, 10.0, 1.0, 10.0, 10.0, False),
        ],
        2: [
            (0, 0, 10.0, 10.0, 3.0, 100.0, 1.0, 10.0, 10.0, False),
            (1, 1, 10.0, 90.0, 3.0, 100.0, 1.0, 10.0, 90.0, False),
            (2, 2, 90.0, 10.0, 3.0, 100.0, 1.0, 90.0, 10.0, False),
            (3, 3, 90.0, 90.0, 3.0, 100.0, 1.0, 90.0, 90.0, False),
            (4, -1, 10.0, 90.0, 3.0, 10.0, 1.0, 10.0, 90.0, False),
        ],
        3: [
            (0, 0, 10.0, 10.0, 3.0, 100.0, 1.0, 10.0, 10.0, False),
            (1, 1, 10.0, 90.0, 3.0, 100.0, 1.0, 10.0, 90.0, False),
            (2, 2, 90.0, 10.0, 3.0, 100.0, 1.0, 90.0, 10.0, False),
            (3, 3, 90.0, 90.0, 3.0, 100.0, 1.0, 90.0, 90.0, False),
            (4, -1, 90.0, 10.0, 3.0, 10.0, 1.0, 90.0, 10.0, False),
        ],
    }
    for seat, planets in cases.items():
        pkg_env = _make_env_for_seat(planets)
        rust_env = _make_env_for_seat(planets)

        pkg_moves, target_slot = _package_decode_for_target_id(pkg_env, seat, target_planet_id=4)
        rust_fleets = _rust_fleets_for_target_slot(rust_env, seat, target_slot)

        _assert_package_matches_rust(pkg_moves, rust_fleets, angle_tol=1e-6)


def test_four_player_rotating_target_decode_matches_rust_all_seats() -> None:
    cases = {
        0: [
            (0, 0, 65.0, 50.0, 3.0, 100.0, 1.0, 65.0, 50.0, False),
            (1, 1, 50.0, 65.0, 3.0, 100.0, 1.0, 50.0, 65.0, False),
            (2, 2, 35.0, 50.0, 3.0, 100.0, 1.0, 35.0, 50.0, False),
            (3, 3, 50.0, 35.0, 3.0, 100.0, 1.0, 50.0, 35.0, False),
            (4, -1, 60.0, 60.0, 3.0, 10.0, 1.0, 60.0, 60.0, False),
        ],
        1: [
            (0, 0, 65.0, 50.0, 3.0, 100.0, 1.0, 65.0, 50.0, False),
            (1, 1, 50.0, 65.0, 3.0, 100.0, 1.0, 50.0, 65.0, False),
            (2, 2, 35.0, 50.0, 3.0, 100.0, 1.0, 35.0, 50.0, False),
            (3, 3, 50.0, 35.0, 3.0, 100.0, 1.0, 50.0, 35.0, False),
            (4, -1, 40.0, 60.0, 3.0, 10.0, 1.0, 40.0, 60.0, False),
        ],
        2: [
            (0, 0, 65.0, 50.0, 3.0, 100.0, 1.0, 65.0, 50.0, False),
            (1, 1, 50.0, 65.0, 3.0, 100.0, 1.0, 50.0, 65.0, False),
            (2, 2, 35.0, 50.0, 3.0, 100.0, 1.0, 35.0, 50.0, False),
            (3, 3, 50.0, 35.0, 3.0, 100.0, 1.0, 50.0, 35.0, False),
            (4, -1, 40.0, 40.0, 3.0, 10.0, 1.0, 40.0, 40.0, False),
        ],
        3: [
            (0, 0, 65.0, 50.0, 3.0, 100.0, 1.0, 65.0, 50.0, False),
            (1, 1, 50.0, 65.0, 3.0, 100.0, 1.0, 50.0, 65.0, False),
            (2, 2, 35.0, 50.0, 3.0, 100.0, 1.0, 35.0, 50.0, False),
            (3, 3, 50.0, 35.0, 3.0, 100.0, 1.0, 50.0, 35.0, False),
            (4, -1, 60.0, 40.0, 3.0, 10.0, 1.0, 60.0, 40.0, False),
        ],
    }
    for seat, planets in cases.items():
        pkg_env = _make_env_for_seat(planets, angular_velocity=0.04)
        rust_env = _make_env_for_seat(planets, angular_velocity=0.04)

        pkg_moves, target_slot = _package_decode_for_target_id(pkg_env, seat, target_planet_id=4)
        rust_fleets = _rust_fleets_for_target_slot(rust_env, seat, target_slot)

        _assert_package_matches_rust(pkg_moves, rust_fleets, angle_tol=2e-2)


def test_four_player_comet_target_decode_matches_rust_all_seats() -> None:
    comets = [([4], [[(80.0, 20.0), (76.0, 24.0), (72.0, 28.0)]], 0)]
    cases = {
        0: [
            (0, 0, 10.0, 10.0, 3.0, 100.0, 1.0, 10.0, 10.0, False),
            (1, 1, 10.0, 90.0, 3.0, 100.0, 1.0, 10.0, 90.0, False),
            (2, 2, 90.0, 10.0, 3.0, 100.0, 1.0, 90.0, 10.0, False),
            (3, 3, 90.0, 90.0, 3.0, 100.0, 1.0, 90.0, 90.0, False),
            (4, -1, 80.0, 20.0, 1.0, 40.0, 1.0, -99.0, -99.0, True),
        ],
        1: [
            (0, 0, 10.0, 10.0, 3.0, 100.0, 1.0, 10.0, 10.0, False),
            (1, 1, 10.0, 90.0, 3.0, 100.0, 1.0, 10.0, 90.0, False),
            (2, 2, 90.0, 10.0, 3.0, 100.0, 1.0, 90.0, 10.0, False),
            (3, 3, 90.0, 90.0, 3.0, 100.0, 1.0, 90.0, 90.0, False),
            (4, -1, 20.0, 20.0, 1.0, 40.0, 1.0, -99.0, -99.0, True),
        ],
        2: [
            (0, 0, 10.0, 10.0, 3.0, 100.0, 1.0, 10.0, 10.0, False),
            (1, 1, 10.0, 90.0, 3.0, 100.0, 1.0, 10.0, 90.0, False),
            (2, 2, 90.0, 10.0, 3.0, 100.0, 1.0, 90.0, 10.0, False),
            (3, 3, 90.0, 90.0, 3.0, 100.0, 1.0, 90.0, 90.0, False),
            (4, -1, 20.0, 80.0, 1.0, 40.0, 1.0, -99.0, -99.0, True),
        ],
        3: [
            (0, 0, 10.0, 10.0, 3.0, 100.0, 1.0, 10.0, 10.0, False),
            (1, 1, 10.0, 90.0, 3.0, 100.0, 1.0, 10.0, 90.0, False),
            (2, 2, 90.0, 10.0, 3.0, 100.0, 1.0, 90.0, 10.0, False),
            (3, 3, 90.0, 90.0, 3.0, 100.0, 1.0, 90.0, 90.0, False),
            (4, -1, 80.0, 80.0, 1.0, 40.0, 1.0, -99.0, -99.0, True),
        ],
    }
    for seat, planets in cases.items():
        pkg_env = _make_env_for_seat(planets, comets=comets)
        rust_env = _make_env_for_seat(planets, comets=comets)

        pkg_moves, target_slot = _package_decode_for_target_id(pkg_env, seat, target_planet_id=4)
        rust_fleets = _rust_fleets_for_target_slot(rust_env, seat, target_slot)

        _assert_package_matches_rust(pkg_moves, rust_fleets, angle_tol=1e-6)
