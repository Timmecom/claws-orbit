from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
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
    package = subprocess.run(package_cmd, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert package.returncode == 0, package.stderr or package.stdout
    assert tarball.exists()

    smoke_cmd = [
        sys.executable,
        "submissions/smoke_test.py",
        str(tarball),
        "--opponent",
        "random",
        "--num-players",
        "2",
        "--num-runs",
        "1",
    ]
    env = os.environ.copy()
    env["KAGGLE_ADAPTER_WORKERS"] = "0"
    smoke = subprocess.run(
        smoke_cmd,
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        env=env,
    )
    assert smoke.returncode == 0, smoke.stderr or smoke.stdout
