"""Regression tests for the step-0 rotation offset in rule-agent targeting.

The engine (python_version/orbit_wars.py) rotates planets by
`init_angle + angular_velocity * step`, which is a no-op at step 0 — the planet
is frozen during the very first launch tick. `compile_v3_action_row_with_caches`
already compensates with `predict_offset = -1` at step_count == 0; the rule-agent
intercept helpers (`lead_target_angle`, `safe_intercept_angle`, penguin's `aim`)
used to omit it, so producer/penguin aimed one rotation tick ahead on the opening
move. These tests lock the rule agents to the (ground-truth-correct) compiler at
step 0.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from orbit_wars_rs_bootstrap import ensure_orbit_wars_rs
import conftest as C

orbit_wars_rs = ensure_orbit_wars_rs()
MP = orbit_wars_rs.V3_MAX_NORMAL_PLANETS
AV = 0.05

# Source: static corner planet (player 0). Target: radius-1 rotating enemy.
_SRC = (0, 0, 50.0, 96.0, 4.0, 100.0, 1.0, 50.0, 96.0, False)
_TGT = (1, 1, 65.0, 50.0, 1.0, 5.0, 1.0, 65.0, 50.0, False)
_INIT_PY = [[0, 0, 50.0, 96.0, 4.0, 100.0, 1.0], [1, 1, 65.0, 50.0, 1.0, 5.0, 1.0]]


def _env(step_count):
    env = orbit_wars_rs.VectorizedOrbitWarsV3(1, 2, 1, False)
    env.debug_set_state(
        0,
        planets=[_SRC, _TGT],
        fleets=[],
        comets=[],
        angular_velocity=AV,
        step_count=step_count,
        next_fleet_id=0,
        next_planet_id=2,
    )
    return env


def _compiler_angle(step_count):
    """Offset-aware compiler angle for src 0 -> enemy slot 0 at full ships."""
    env = _env(step_count)
    row = np.zeros((MP, 3), dtype=np.float32)
    row[0] = (2.0, float(MP), 4.0)  # full launch, target = first enemy, 100% ships
    moves = list(env.debug_compile_v3_action_row(0, 0, row))
    assert moves, "compiler produced no move"
    return float(moves[0][1])


def _producer_move(step_count):
    env = _env(step_count)
    arr = np.asarray(env.rule_agent_actions("producer", [0], 0)).reshape(MP, 3)
    moves = [[int(s), float(a), int(n)] for s, a, n in arr if n > 0]
    assert moves, "producer produced no move"
    return moves[0]


def _ground_truth_captures(step_count, move, horizon=25):
    """Run the move through the real python interpreter; return True if the
    radius-1 enemy (id 1) is captured by player 0 within `horizon` ticks."""
    cfg = C.make_config()
    planets = [list(p) for p in _INIT_PY]
    fleets, nfid, step = [], 0, step_count
    for t in range(horizon):
        acts = [[move], []] if t == 0 else [[], []]
        state = C.build_py_state(
            planets, fleets, AV, step, 2, acts,
            initial_planets=[list(p) for p in _INIT_PY], next_fleet_id=nfid,
        )
        C.run_python_step(state, cfg)
        o = state[0].observation
        planets, fleets, nfid = o.planets, o.fleets, o.next_fleet_id
        step += 1
        by_id = {p[0]: p for p in planets}
        if 1 not in by_id:
            return True  # destroyed/absorbed
        if by_id[1][1] == 0:
            return True
    return False


def test_producer_step0_angle_matches_offset_aware_compiler():
    """At step 0 the producer's firing angle must equal the compiler's
    offset-aware angle (the reference proven correct against ground truth)."""
    assert _producer_move(0)[1] == pytest.approx(_compiler_angle(0), abs=1e-3)


def test_producer_step0_angle_differs_from_unoffset():
    """The step-0 offset must actually fire: the step-0 angle differs from the
    step>0 angle. (Before the fix they were identical — the bug.)"""
    a0 = _producer_move(0)[1]
    a1 = _producer_move(1)[1]
    assert abs(a0 - a1) > 1e-4, f"step0 angle {a0} == step1 angle {a1}: offset not applied"


@pytest.mark.parametrize("step_count", [0, 1, 5])
def test_rule_agent_shot_captures_size1_planet_in_ground_truth(step_count):
    """End-to-end: producer's move against a radius-1 rotating planet captures
    it in the python ground truth at step 0 and beyond."""
    assert _ground_truth_captures(step_count, _producer_move(step_count))
