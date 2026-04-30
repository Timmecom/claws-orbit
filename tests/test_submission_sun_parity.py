from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

import orbit_wars_rs
from submissions.package import _render_main, capture_constants
from test_agents_v1.kaggle_script_adapter import _build_kaggle_obs


def _make_env(src_xy: tuple[float, float], tgt_xy: tuple[float, float]) -> orbit_wars_rs.VectorizedOrbitWars:
    env = orbit_wars_rs.VectorizedOrbitWars(num_envs=1, num_agents=2, seed=1, auto_reset=False)
    env.debug_set_state(
        0,
        planets=[
            (0, 0, src_xy[0], src_xy[1], 3.0, 100.0, 0.0, src_xy[0], src_xy[1], False),
            (1, -1, tgt_xy[0], tgt_xy[1], 3.0, 5.0, 0.0, tgt_xy[0], tgt_xy[1], False),
        ],
        fleets=[],
        comets=[],
        angular_velocity=0.0,
        step_count=0,
        next_fleet_id=0,
        next_planet_id=2,
    )
    return env


def _rust_launches(env: orbit_wars_rs.VectorizedOrbitWars) -> bool:
    actions = np.zeros((1, 2, orbit_wars_rs.MAX_PLANETS, 3), dtype=np.float32)
    actions[0, 0, 0] = (1.0, float(orbit_wars_rs.MAX_PLANETS), 3.0)
    env.step_compile(actions, learner_idx=0)
    return len(env.debug_get_fleets(0)) > 0


def _load_rendered_main():
    consts = capture_constants()
    source = _render_main(consts, deterministic=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="submission_main_"))
    try:
        main_path = tmpdir / "main.py"
        main_path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("submission_main_test", main_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(tmpdir))
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path.pop(0)
        return module, source, tmpdir
    except Exception:
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise


def _packaged_moves(src_xy: tuple[float, float], tgt_xy: tuple[float, float]) -> list[list[float]]:
    env = _make_env(src_xy, tgt_xy)
    obs = _build_kaggle_obs(env, 0, 0)
    module, _, tmpdir = _load_rendered_main()
    try:
        features, mine, enemy = module._build_obs(obs, player_id=0, num_agents=2)
        assert features.shape == (orbit_wars_rs.OBS_DIM,)
        action_matrix = np.zeros((orbit_wars_rs.MAX_PLANETS, 3), dtype=np.float32)
        action_matrix[0] = (1.0, float(orbit_wars_rs.MAX_PLANETS), 3.0)
        return module._decode_actions(action_matrix, obs, 0, mine, enemy)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_packaged_agent_blocks_static_sun_crossing_launch() -> None:
    moves = _packaged_moves((10.0, 50.0), (90.0, 50.0))
    assert moves == []


def test_packaged_agent_matches_rust_for_static_crossing_and_control() -> None:
    crossing_env = _make_env((10.0, 50.0), (90.0, 50.0))
    assert _rust_launches(crossing_env) is False
    assert _packaged_moves((10.0, 50.0), (90.0, 50.0)) == []

    control_env = _make_env((10.0, 10.0), (90.0, 10.0))
    assert _rust_launches(control_env) is True
    control_moves = _packaged_moves((10.0, 10.0), (90.0, 10.0))
    assert len(control_moves) == 1
    assert int(control_moves[0][0]) == 0


def test_rendered_main_sun_filter_uses_full_static_reach_segment() -> None:
    module, _, tmpdir = _load_rendered_main()
    try:
        crossing_obs = _build_kaggle_obs(_make_env((10.0, 50.0), (90.0, 50.0)), 0, 0)
        control_obs = _build_kaggle_obs(_make_env((10.0, 10.0), (90.0, 10.0)), 0, 0)

        crossing_features, crossing_mine, crossing_enemy = module._build_obs(crossing_obs, player_id=0, num_agents=2)
        control_features, control_mine, control_enemy = module._build_obs(control_obs, player_id=0, num_agents=2)
        assert crossing_features.shape == (orbit_wars_rs.OBS_DIM,)
        assert control_features.shape == (orbit_wars_rs.OBS_DIM,)

        action_matrix = np.zeros((orbit_wars_rs.MAX_PLANETS, 3), dtype=np.float32)
        action_matrix[0] = (1.0, float(orbit_wars_rs.MAX_PLANETS), 3.0)

        crossing_moves = module._decode_actions(action_matrix, crossing_obs, 0, crossing_mine, crossing_enemy)
        control_moves = module._decode_actions(action_matrix, control_obs, 0, control_mine, control_enemy)

        assert crossing_moves == []
        assert len(control_moves) == 1
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
