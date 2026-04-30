from __future__ import annotations

import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

import importlib.util
import numpy as np
import pytest
import torch
from gymnasium import spaces

import orbit_wars_rs
from orbit_env import OrbitWarsTransformerPolicy


if importlib.util.find_spec("kaggle_environments") is None:
    pytest.skip("kaggle_environments not installed", allow_module_level=True)


def _make_checkpoint(tmp_path: Path) -> Path:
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
    ckpt.with_suffix(ckpt.suffix + ".meta.json").write_text(
        '{"num_players": 2, "recommended_policy_mode": "deterministic"}',
        encoding="utf-8",
    )
    return ckpt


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


def _load_packaged_module(tarball: Path):
    stage = Path(tempfile.mkdtemp(prefix="submission_players_"))
    try:
        with tarfile.open(tarball, "r:gz") as tf:
            tf.extractall(stage, filter="data")
        main_path = stage / "main.py"
        spec = importlib.util.spec_from_file_location("submission_players_test", main_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(stage))
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path.pop(0)
        return module, stage
    except Exception:
        __import__("shutil").rmtree(stage, ignore_errors=True)
        raise


@pytest.mark.parametrize("num_players", [2, 4])
def test_packaged_submission_smokes_in_both_player_counts(tmp_path: Path, num_players: int) -> None:
    checkpoint = _make_checkpoint(tmp_path)
    tarball = tmp_path / "synthetic_det.tar.gz"
    repo = Path(__file__).resolve().parents[1]

    package = __import__("subprocess").run(
        [sys.executable, "submissions/package.py", str(checkpoint), "--output", str(tarball)],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    assert package.returncode == 0, package.stderr or package.stdout
    module, stage = _load_packaged_module(tarball)
    try:
        moves = module.agent(_simple_obs(num_players))
    finally:
        __import__("shutil").rmtree(stage, ignore_errors=True)
    assert isinstance(moves, list)
