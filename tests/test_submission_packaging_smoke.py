from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")
if importlib.util.find_spec("kaggle_environments") is None:
    pytest.skip("kaggle_environments not installed", allow_module_level=True)

from gymnasium import spaces

import orbit_wars_rs
from orbit_env import OrbitWarsTransformerPolicy
from submissions.package import resolve_policy_mode


def _make_checkpoint(tmp_path: Path, *, recommended_policy_mode: str | None) -> Path:
    ckpt = tmp_path / "synthetic.zip"
    policy_path = tmp_path / "policy.pth"
    obs_space = spaces.Box(low=-1.0, high=1.0, shape=(orbit_wars_rs.OBS_DIM,), dtype=np.float32)
    act_space = spaces.MultiDiscrete([2, 2 * orbit_wars_rs.MAX_PLANETS, 4] * orbit_wars_rs.MAX_PLANETS)
    policy = OrbitWarsTransformerPolicy(obs_space, act_space, lr_schedule=lambda _: 0.0)

    with torch.no_grad():
        for param in policy.parameters():
            param.zero_()
        policy.action_net.launch_net[2].bias[1] = 10.0
        policy.action_net.ship_pct_net[2].bias[3] = 10.0
        policy.features_extractor.embedding.side_embed.weight[0, 0] = 1.0
        policy.features_extractor.embedding.side_embed.weight[1, 0] = 2.0
        policy.action_net.q_proj.weight[0, 0] = 1.0
        policy.action_net.k_proj.weight[0, 0] = 1.0

    torch.save(policy.state_dict(), policy_path)
    with zipfile.ZipFile(ckpt, "w") as zf:
        zf.write(policy_path, arcname="policy.pth")

    meta = {"num_players": 2}
    if recommended_policy_mode is not None:
        meta["recommended_policy_mode"] = recommended_policy_mode
    ckpt.with_suffix(ckpt.suffix + ".meta.json").write_text(
        __import__("json").dumps(meta),
        encoding="utf-8",
    )
    return ckpt


def _load_packaged_module(tarball: Path):
    stage = Path(tempfile.mkdtemp(prefix="submission_packaged_"))
    try:
        with tarfile.open(tarball, "r:gz") as tf:
            tf.extractall(stage, filter="data")
        main_path = stage / "main.py"
        spec = importlib.util.spec_from_file_location("submission_packaged_test", main_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(stage))
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path.pop(0)
        return module, stage
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def _simple_obs(num_players: int) -> dict:
    if num_players == 2:
        planets = [
            [0, 0, 10.0, 10.0, 3.0, 100.0, 1.0],
            [1, 1, 90.0, 90.0, 3.0, 100.0, 1.0],
        ]
    else:
        planets = [
            [0, 0, 10.0, 10.0, 3.0, 100.0, 1.0],
            [1, 1, 10.0, 90.0, 3.0, 100.0, 1.0],
            [2, 2, 90.0, 10.0, 3.0, 100.0, 1.0],
            [3, 3, 90.0, 90.0, 3.0, 100.0, 1.0],
        ]
    return {
        "player": 0,
        "step": 0,
        "angular_velocity": 0.0,
        "remainingOverageTime": 60.0,
        "planets": planets,
        "fleets": [],
        "initial_planets": [list(p) for p in planets],
        "comets": [],
        "comet_planet_ids": [],
    }


def test_resolve_policy_mode_requires_sidecar_without_override() -> None:
    with pytest.raises(SystemExit, match="recommended_policy_mode"):
        resolve_policy_mode(None, {})


def test_resolve_policy_mode_accepts_explicit_override() -> None:
    deterministic, source = resolve_policy_mode("deterministic", {})
    assert deterministic is True
    assert source == "--policy-mode=deterministic"


@pytest.mark.parametrize("policy_mode", ["deterministic", "stochastic"])
def test_packaged_tarball_passes_cold_start_smoke(policy_mode: str, tmp_path: Path) -> None:
    checkpoint = _make_checkpoint(tmp_path, recommended_policy_mode=policy_mode)
    tarball = tmp_path / f"synthetic_{policy_mode}.tar.gz"

    package_cmd = [
        sys.executable,
        "submissions/package.py",
        str(checkpoint),
        "--output",
        str(tarball),
    ]
    package = __import__("subprocess").run(
        package_cmd,
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
    assert package.returncode == 0, package.stderr or package.stdout
    assert tarball.exists()
    module, stage = _load_packaged_module(tarball)
    try:
        moves = module.agent(_simple_obs(2))
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    assert isinstance(moves, list)


def test_packaged_tarball_agent_returns_kaggle_move_format(tmp_path: Path) -> None:
    checkpoint = _make_checkpoint(tmp_path, recommended_policy_mode="deterministic")
    tarball = tmp_path / "synthetic_det.tar.gz"
    package = __import__("subprocess").run(
        [sys.executable, "submissions/package.py", str(checkpoint), "--output", str(tarball)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
    assert package.returncode == 0, package.stderr or package.stdout

    module, stage = _load_packaged_module(tarball)
    try:
        moves = module.agent(_simple_obs(2))
    finally:
        shutil.rmtree(stage, ignore_errors=True)

    assert isinstance(moves, list)
    for move in moves:
        assert isinstance(move, list)
        assert len(move) == 3
        assert isinstance(int(move[0]), int)
        assert isinstance(float(move[1]), float)
        assert isinstance(int(move[2]), int)
