from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

import orbit_wars_rs
from submissions.package import _render_main, capture_constants
from test_agents_v1.arena_core import resolve_competitor
from test_agents_v1.kaggle_script_adapter import _build_kaggle_obs


def _load_rendered_main():
    consts = capture_constants()
    source = _render_main(consts, deterministic=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="submission_main_rollout_"))
    try:
        main_path = tmpdir / "main.py"
        main_path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("submission_main_rollout_test", main_path)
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


def _require_checkpoint() -> str:
    checkpoint = Path("rl/checkpoints/training_stage_1/smoke5__20.zip")
    if not checkpoint.exists():
        pytest.skip(f"checkpoint not found: {checkpoint}")
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch not installed in this interpreter")
    return str(checkpoint)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_packaged_obs_policy_and_compiled_moves_match_rust_through_live_rollout(seed: int) -> None:
    checkpoint = _require_checkpoint()
    competitor = resolve_competitor(checkpoint, deterministic=True)
    module, tmpdir = _load_rendered_main()
    try:
        env = orbit_wars_rs.VectorizedOrbitWars(
            num_envs=1,
            num_agents=2,
            seed=seed,
            auto_reset=False,
        )

        for step in range(60):
            per_seat_actions = []
            for seat in (0, 1):
                rust_obs = np.asarray(env.debug_observation(0, seat), dtype=np.float32)
                kaggle_obs = _build_kaggle_obs(env, 0, seat)
                pkg_obs, mine, enemy = module._build_obs(kaggle_obs, seat, 2)
                np.testing.assert_allclose(
                    np.asarray(pkg_obs, dtype=np.float32),
                    rust_obs,
                    atol=1e-6,
                    err_msg=f"obs mismatch at step {step} seat {seat} seed {seed}",
                )

                rust_actions = competitor.act(rust_obs[None, :])
                pkg_actions = competitor.act(np.asarray(pkg_obs, dtype=np.float32)[None, :])
                np.testing.assert_array_equal(
                    rust_actions,
                    pkg_actions,
                    err_msg=f"policy action mismatch at step {step} seat {seat} seed {seed}",
                )
                native_moves = [
                    [int(move[0]), float(move[1]), int(move[2])]
                    for move in env.debug_compile_nn_action_row(0, seat, rust_actions[0])
                ]
                pkg_moves = [
                    [int(move[0]), float(move[1]), int(move[2])]
                    for move in module._decode_actions(pkg_actions[0], kaggle_obs, seat, mine, enemy)
                ]
                assert len(native_moves) == len(pkg_moves), (
                    f"compiled move count mismatch at step {step} seat {seat} seed {seed}: "
                    f"native={native_moves} packaged={pkg_moves}"
                )
                for native_move, pkg_move in zip(native_moves, pkg_moves, strict=True):
                    assert native_move[0] == pkg_move[0]
                    assert native_move[2] == pkg_move[2]
                    assert native_move[1] == pytest.approx(pkg_move[1], abs=1e-9)
                per_seat_actions.append(rust_actions[0])

            actions = np.zeros((1, 2, orbit_wars_rs.MAX_PLANETS, 3), dtype=np.float32)
            actions[0, 0] = per_seat_actions[0]
            actions[0, 1] = per_seat_actions[1]
            env.step_compile(actions, learner_idx=0)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
