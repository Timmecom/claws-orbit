from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

import orbit_wars_rs
from submissions.package_v3 import _render_main_v3


def _load_rendered_v3_main():
    source = _render_main_v3(deterministic=True, require_rust_obs=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="submission_v3_action_"))
    try:
        main_path = tmpdir / "main.py"
        main_path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("submission_v3_action_test", main_path)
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


def _seed_env() -> orbit_wars_rs.VectorizedOrbitWarsV3:
    env = orbit_wars_rs.VectorizedOrbitWarsV3(1, 4, 1, False)
    env.debug_set_state(
        0,
        planets=[
            (0, 0, 10.0, 10.0, 3.0, 100.0, 1.0, 10.0, 10.0, False),
            (1, 1, 30.0, 10.0, 3.0, 20.0, 1.0, 30.0, 10.0, False),
            (2, 2, 10.0, 30.0, 3.0, 20.0, 1.0, 10.0, 30.0, False),
            (3, 3, 30.0, 30.0, 3.0, 20.0, 1.0, 30.0, 30.0, False),
        ],
        fleets=[],
        comets=[],
        angular_velocity=0.0,
        step_count=0,
        next_fleet_id=0,
        next_planet_id=4,
    )
    return env


def _kaggle_obs() -> dict:
    planets = [
        (0, 0, 10.0, 10.0, 3.0, 100.0, 1.0),
        (1, 1, 30.0, 10.0, 3.0, 20.0, 1.0),
        (2, 2, 10.0, 30.0, 3.0, 20.0, 1.0),
        (3, 3, 30.0, 30.0, 3.0, 20.0, 1.0),
    ]
    return {
        "player": 0,
        "step": 0,
        "planets": planets,
        "fleets": [],
        "initial_planets": planets,
        "next_fleet_id": 0,
        "next_planet_id": 4,
        "comet_planet_ids": [],
        "comets": [],
        "angular_velocity": 0.0,
        "remainingOverageTime": 60.0,
    }


@pytest.mark.parametrize("launch_mode,bucket", [(1, 2), (2, 4)])
def test_packaged_v3_decoder_uses_exact_rust_action_compiler(launch_mode: int, bucket: int) -> None:
    env = _seed_env()
    module, tmpdir = _load_rendered_v3_main()
    try:
        kaggle_obs = _kaggle_obs()
        _features, mine, enemy = module._build_obs_rust(kaggle_obs, 0, 4)
        action_row = np.zeros((orbit_wars_rs.V3_MAX_NORMAL_PLANETS, 3), dtype=np.float32)
        action_row[0] = (float(launch_mode), float(orbit_wars_rs.V3_MAX_NORMAL_PLANETS), float(bucket))

        native_moves = [
            [int(src), float(angle), int(ships)]
            for src, angle, ships in env.debug_compile_v3_action_row(0, 0, action_row)
        ]
        packaged_moves = [
            [int(src), float(angle), int(ships)]
            for src, angle, ships in module._decode_actions(action_row, kaggle_obs, 0, mine, enemy)
        ]
        assert len(packaged_moves) == len(native_moves)
        for packaged, native in zip(packaged_moves, native_moves, strict=True):
            assert packaged[0] == native[0]
            assert packaged[1] == pytest.approx(native[1], abs=1e-12)
            assert packaged[2] == native[2]
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
