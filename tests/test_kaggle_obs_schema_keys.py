from __future__ import annotations

import json
from pathlib import Path

import orbit_wars_rs

from test_agents_v1.kaggle_script_adapter import _build_kaggle_obs


def test_kaggle_obs_schema_keys_match_reference_json() -> None:
    schema_path = Path(__file__).resolve().parents[1] / "python_version" / "orbit_wars.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    expected = set(schema["observation"].keys())

    env = orbit_wars_rs.VectorizedOrbitWars(num_envs=1, num_agents=2, seed=7, auto_reset=False)
    obs = _build_kaggle_obs(env, 0, 0)

    assert expected.issubset(obs.keys())
    assert set(obs.keys()) == expected | {"step"}
    assert "vx" not in obs
    assert "vy" not in obs
    assert "episode_seed" not in obs
    assert "turn" not in obs
