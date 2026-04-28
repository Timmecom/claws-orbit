from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import orbit_wars_rs
import pytest
import torch
from gymnasium import spaces

from orbit_env import OrbitWarsTransformerPolicy
from submissions.package import _extract_policy, _render_main, capture_constants
from test_agents_v1.kaggle_script_adapter import _build_kaggle_obs


def _load_rendered_main():
    consts = capture_constants()
    source = _render_main(consts, deterministic=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="submission_main_obs_"))
    try:
        main_path = tmpdir / "main.py"
        main_path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("submission_main_obs_test", main_path)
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


def _zero_actions(num_agents: int) -> np.ndarray:
    return np.zeros((1, num_agents, orbit_wars_rs.MAX_PLANETS, 3), dtype=np.float32)


def _seat_range(num_agents: int) -> range:
    return range(num_agents)


def _canonical_transform(num_agents: int, seat: int) -> tuple[float, float, float, float, float, float]:
    if num_agents == 2:
        if seat == 0:
            return 1.0, 0.0, 0.0, 1.0, 0.0, 0.0
        return -1.0, 0.0, 0.0, -1.0, orbit_wars_rs.BOARD_SIZE, orbit_wars_rs.BOARD_SIZE
    table = {
        0: (1.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        1: (0.0, 1.0, -1.0, 0.0, 0.0, orbit_wars_rs.BOARD_SIZE),
        2: (0.0, -1.0, 1.0, 0.0, orbit_wars_rs.BOARD_SIZE, 0.0),
        3: (-1.0, 0.0, 0.0, -1.0, orbit_wars_rs.BOARD_SIZE, orbit_wars_rs.BOARD_SIZE),
    }
    return table[seat]


def _expected_slot_ids(env: orbit_wars_rs.VectorizedOrbitWars, seat: int) -> tuple[list[int], list[int]]:
    planets = list(env.debug_get_planets(0))
    num_agents = max((int(p[1]) for p in planets if int(p[1]) >= 0), default=-1) + 1
    xx, xy, yx, yy, ox, oy = _canonical_transform(num_agents, seat)

    def _key(p: tuple) -> tuple[float, float, int]:
        return (
            ox + xx * float(p[7]) + xy * float(p[8]),
            oy + yx * float(p[7]) + yy * float(p[8]),
            int(p[0]),
        )

    mine = [p for p in planets if int(p[1]) == seat]
    enemy = [p for p in planets if int(p[1]) != seat]
    mine.sort(key=_key)
    enemy.sort(key=_key)
    return [int(p[0]) for p in mine], [int(p[0]) for p in enemy]


def _package_obs(env: orbit_wars_rs.VectorizedOrbitWars, seat: int) -> tuple[np.ndarray, list[int], list[int]]:
    module, tmpdir = _load_rendered_main()
    try:
        obs = _build_kaggle_obs(env, 0, seat)
        num_agents = max((int(p[1]) for p in obs["initial_planets"] if int(p[1]) >= 0), default=-1) + 1
        flat, mine, enemy = module._build_obs(obs, seat, num_agents)
        return np.asarray(flat, dtype=np.float32).copy(), list(mine), list(enemy)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _find_stage1_checkpoint() -> Path | None:
    preferred = Path("rl/checkpoints/training_stage_1/smoke2_11.zip")
    meta = preferred.with_suffix(preferred.suffix + ".meta.json")
    if preferred.exists() and meta.exists():
        return preferred
    return None


def _load_checkpoint_policy(zip_path: Path) -> OrbitWarsTransformerPolicy:
    tmpdir = Path(tempfile.mkdtemp(prefix="submission_policy_"))
    try:
        policy_path = tmpdir / "policy.pth"
        _extract_policy(zip_path, policy_path)
        obs_space = spaces.Box(low=-1.0, high=1.0, shape=(orbit_wars_rs.OBS_DIM,), dtype=np.float32)
        act_space = spaces.MultiDiscrete(
            [2, 2 * orbit_wars_rs.MAX_PLANETS, 4] * orbit_wars_rs.MAX_PLANETS
        )
        policy = OrbitWarsTransformerPolicy(obs_space, act_space, lr_schedule=lambda _: 0.0)
        state_dict = torch.load(policy_path, map_location="cpu", weights_only=True)
        policy.load_state_dict(state_dict, strict=True)
        policy.eval()
        return policy
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.mark.parametrize("num_agents", [2, 4])
def test_packaged_obs_matches_rust_reset_all_seats(num_agents: int) -> None:
    for seat in _seat_range(num_agents):
        env = orbit_wars_rs.VectorizedOrbitWars(num_envs=1, num_agents=num_agents, seed=7, auto_reset=False)
        rust_obs = np.asarray(env.reset_learner(seat)["obs"], dtype=np.float32)[0]
        pkg_obs, _, _ = _package_obs(env, seat)
        np.testing.assert_allclose(pkg_obs, rust_obs, atol=1e-6)


@pytest.mark.parametrize("num_agents", [2, 4])
def test_packaged_obs_matches_rust_after_noop_step_all_seats(num_agents: int) -> None:
    for seat in _seat_range(num_agents):
        env = orbit_wars_rs.VectorizedOrbitWars(num_envs=1, num_agents=num_agents, seed=7, auto_reset=False)
        env.reset_learner(seat)
        result = env.step_compile(_zero_actions(num_agents), learner_idx=seat)
        rust_obs = np.asarray(result["obs"], dtype=np.float32)[0]
        pkg_obs, _, _ = _package_obs(env, seat)
        np.testing.assert_allclose(pkg_obs, rust_obs, atol=1e-6)


@pytest.mark.parametrize("num_agents", [2, 4])
def test_packaged_slot_order_matches_rust_canonical_order(num_agents: int) -> None:
    for seat in _seat_range(num_agents):
        env = orbit_wars_rs.VectorizedOrbitWars(num_envs=1, num_agents=num_agents, seed=7, auto_reset=False)
        env.reset_learner(seat)
        _, mine_idx, enemy_idx = _package_obs(env, seat)
        planets = list(env.debug_get_planets(0))
        actual_mine_ids = [int(planets[i][0]) for i in mine_idx]
        actual_enemy_ids = [int(planets[i][0]) for i in enemy_idx]
        expected_mine_ids, expected_enemy_ids = _expected_slot_ids(env, seat)
        assert actual_mine_ids == expected_mine_ids
        assert actual_enemy_ids == expected_enemy_ids


def test_packaged_seat_regressions_match_rust_for_positions_and_omega() -> None:
    g = orbit_wars_rs.MY_PLANET_BLOCK + orbit_wars_rs.ENEMY_PLANET_BLOCK
    for seat in (1, 2):
        env = orbit_wars_rs.VectorizedOrbitWars(num_envs=1, num_agents=4, seed=7, auto_reset=False)
        rust_obs = np.asarray(env.reset_learner(seat)["obs"], dtype=np.float32)[0]
        pkg_obs, _, _ = _package_obs(env, seat)
        assert pkg_obs[7] == pytest.approx(rust_obs[7], abs=1e-6)
        assert pkg_obs[8] == pytest.approx(rust_obs[8], abs=1e-6)
        assert pkg_obs[g + 1] == pytest.approx(rust_obs[g + 1], abs=1e-6)


@pytest.mark.parametrize("num_agents", [2, 4])
def test_checkpoint_actions_match_on_rust_and_packaged_obs_if_present(num_agents: int) -> None:
    ckpt = _find_stage1_checkpoint()
    if ckpt is None:
        pytest.skip("No preferred local checkpoint found")

    policy = _load_checkpoint_policy(ckpt)
    with torch.no_grad():
        for seat in _seat_range(num_agents):
            env = orbit_wars_rs.VectorizedOrbitWars(num_envs=1, num_agents=num_agents, seed=7, auto_reset=False)
            rust_obs = np.asarray(env.reset_learner(seat)["obs"], dtype=np.float32)[0]
            pkg_obs, _, _ = _package_obs(env, seat)

            rust_actions, _, _ = policy(torch.from_numpy(rust_obs[None, :]), deterministic=True)
            pkg_actions, _, _ = policy(torch.from_numpy(pkg_obs[None, :]), deterministic=True)

            np.testing.assert_array_equal(
                rust_actions.detach().cpu().numpy(),
                pkg_actions.detach().cpu().numpy(),
            )
