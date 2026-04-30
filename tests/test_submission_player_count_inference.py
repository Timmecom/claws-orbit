from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

from submissions.package import _render_main, capture_constants


if importlib.util.find_spec("kaggle_environments") is None:
    pytest.skip("kaggle_environments not installed", allow_module_level=True)

from kaggle_environments import make


def _load_rendered_main():
    consts = capture_constants()
    source = _render_main(consts, deterministic=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="submission_player_count_"))
    try:
        main_path = tmpdir / "main.py"
        main_path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("submission_player_count_test", main_path)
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


def test_rendered_main_infers_two_player_from_live_kaggle_obs() -> None:
    module, tmpdir = _load_rendered_main()
    try:
        env = make(
            "orbit_wars",
            configuration={"seed": 0, "actTimeout": 1.0, "agentTimeout": 60.0},
            debug=True,
        )
        env.reset(2)
        for player in (0, 1):
            obs = env.state[player].observation
            assert all(int(p[1]) == -1 for p in obs["initial_planets"])
            assert module._infer_num_agents(obs) == 2
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
