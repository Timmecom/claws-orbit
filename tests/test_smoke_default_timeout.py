from __future__ import annotations

import re
from pathlib import Path


def test_smoke_default_agent_timeout_matches_kaggle() -> None:
    source = (Path(__file__).resolve().parents[1] / "submissions" / "smoke_test.py").read_text(
        encoding="utf-8"
    )
    matches = re.findall(r'--agent-timeout".*?default=60\.0', source, flags=re.DOTALL)
    assert len(matches) >= 2
