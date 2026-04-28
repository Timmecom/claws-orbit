from __future__ import annotations

import json
from pathlib import Path

import pytest

from test_agents_v1.arena_core import resolve_policy_mode


def _write_meta(spec: Path, meta: dict) -> None:
    spec.with_suffix(spec.suffix + ".meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_resolve_policy_mode_requires_metadata_for_learned_specs(tmp_path: Path) -> None:
    spec = tmp_path / "agent.zip"
    spec.write_bytes(b"placeholder")
    with pytest.raises(ValueError, match="recommended_policy_mode"):
        resolve_policy_mode([str(spec)], None)


def test_resolve_policy_mode_accepts_explicit_override_without_metadata(tmp_path: Path) -> None:
    spec = tmp_path / "agent.zip"
    spec.write_bytes(b"placeholder")
    assert resolve_policy_mode([str(spec)], "deterministic") == "deterministic"


def test_resolve_policy_mode_rejects_conflicting_checkpoint_metadata(tmp_path: Path) -> None:
    first = tmp_path / "first.zip"
    second = tmp_path / "second.zip"
    first.write_bytes(b"placeholder")
    second.write_bytes(b"placeholder")
    _write_meta(first, {"num_players": 2, "recommended_policy_mode": "deterministic"})
    _write_meta(second, {"num_players": 2, "recommended_policy_mode": "stochastic"})

    with pytest.raises(ValueError, match="disagree on recommended_policy_mode"):
        resolve_policy_mode([str(first), str(second)], None)
