from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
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


def _make_checkpoint(
    tmp_path: Path,
    *,
    stem: str,
    recommended_policy_mode: str,
    marker: float,
) -> Path:
    ckpt = tmp_path / f"{stem}.zip"
    policy_path = tmp_path / f"{stem}_policy.pth"
    obs_space = spaces.Box(low=-1.0, high=1.0, shape=(orbit_wars_rs.OBS_DIM,), dtype=np.float32)
    act_space = spaces.MultiDiscrete([2, 2 * orbit_wars_rs.MAX_PLANETS, 4] * orbit_wars_rs.MAX_PLANETS)
    policy = OrbitWarsTransformerPolicy(obs_space, act_space, lr_schedule=lambda _: 0.0)

    with torch.no_grad():
        for param in policy.parameters():
            param.zero_()
        policy.action_net.launch_net[2].bias[1] = 10.0
        policy.action_net.ship_pct_net[2].bias[3] = 10.0
        policy.features_extractor.embedding.side_embed.weight[0, 0] = marker
        policy.features_extractor.embedding.side_embed.weight[1, 0] = marker * 10.0
        policy.action_net.q_proj.weight[0, 0] = marker
        policy.action_net.k_proj.weight[0, 0] = marker

    torch.save(policy.state_dict(), policy_path)
    with zipfile.ZipFile(ckpt, "w") as zf:
        zf.write(policy_path, arcname="policy.pth")

    ckpt.with_suffix(ckpt.suffix + ".meta.json").write_text(
        json.dumps({
            "num_players": 2,
            "recommended_policy_mode": recommended_policy_mode,
        }),
        encoding="utf-8",
    )
    return ckpt


def _load_packaged_module(tarball: Path):
    stage = Path(tempfile.mkdtemp(prefix="submission_packaged_2m_"))
    try:
        with tarfile.open(tarball, "r:gz") as tf:
            tf.extractall(stage, filter="data")
        main_path = stage / "main.py"
        spec = importlib.util.spec_from_file_location("submission_packaged_2m_test", main_path)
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


def test_packaged_tarball_two_modes_lazy_loads_the_matching_policy(tmp_path: Path) -> None:
    checkpoint_2p = _make_checkpoint(
        tmp_path,
        stem="solution_2p",
        recommended_policy_mode="deterministic",
        marker=1.0,
    )
    checkpoint_4p = _make_checkpoint(
        tmp_path,
        stem="solution_4p",
        recommended_policy_mode="deterministic",
        marker=7.0,
    )
    tarball = tmp_path / "synthetic_2modes_det.tar.gz"

    package = subprocess.run(
        [
            sys.executable,
            "submissions/package_2modes.py",
            str(checkpoint_2p),
            str(checkpoint_4p),
            "--output",
            str(tarball),
            "--policy-mode",
            "deterministic",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
    assert package.returncode == 0, package.stderr or package.stdout
    assert tarball.exists()

    with tarfile.open(tarball, "r:gz") as tf:
        names = {m.name.lstrip("./") for m in tf.getmembers()}
    assert "main.py" in names
    assert "policy_2p.pth" in names
    assert "policy_4p.pth" in names

    module, stage = _load_packaged_module(tarball)
    try:
        assert module._models == {2: None, 4: None}
        assert module._load_attempted == {2: False, 4: False}

        moves_2 = module.agent(_simple_obs(2))
        assert isinstance(moves_2, list)
        assert module._load_attempted == {2: True, 4: False}
        assert module._models[2] is not None
        assert module._models[4] is None
        marker_2 = float(module._models[2].features_extractor.embedding.side_embed.weight[0, 0].item())
        assert marker_2 == pytest.approx(1.0)
        first_model_2 = id(module._models[2])

        module.agent(_simple_obs(2))
        assert id(module._models[2]) == first_model_2

        moves_4 = module.agent(_simple_obs(4))
        assert isinstance(moves_4, list)
        assert module._load_attempted == {2: True, 4: True}
        assert module._models[4] is not None
        marker_4 = float(module._models[4].features_extractor.embedding.side_embed.weight[0, 0].item())
        assert marker_4 == pytest.approx(7.0)
        first_model_4 = id(module._models[4])

        module.agent(_simple_obs(4))
        assert id(module._models[4]) == first_model_4
    finally:
        shutil.rmtree(stage, ignore_errors=True)
