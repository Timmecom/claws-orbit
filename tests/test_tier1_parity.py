"""Tier 1 hot-path optimization regression gate.

The CHECKLIST.md Tier 1 work optimizes the V3 step-cache kernels (broad-phase,
INBOUND_HORIZON cut, compute-once/bucket-by-owner). None of it may change any
observable output. This test loads the frozen golden states + baseline
observations recorded by `tools/tier1_harness.py record` and asserts that the
current build still produces bit-identical observations and clean threat-cache
parity.

If the fixtures are missing, the test skips (regenerate with:
    python tools/tier1_harness.py gen
    python tools/tier1_harness.py record
).
"""
from __future__ import annotations

import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_TOOLS = os.path.join(_ROOT, "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import tier1_harness as h  # noqa: E402


_FIXTURES_PRESENT = (
    os.path.exists(h.STATES_PATH)
    and os.path.exists(h.BASELINE_OBS_PATH)
    and os.path.exists(h.BASELINE_META_PATH)
)


@pytest.mark.skipif(
    not _FIXTURES_PRESENT,
    reason="tier1 golden fixtures missing; run tools/tier1_harness.py gen && record",
)
def test_tier1_obs_and_threat_parity():
    ok, lines = h.check_baseline(atol=0.0, threat_tol=1e-6)
    report = "\n".join(lines)
    assert ok, f"Tier 1 parity regression:\n{report}"
