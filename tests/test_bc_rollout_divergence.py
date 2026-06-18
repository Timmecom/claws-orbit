from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON_VERSION = ROOT / "python_version"
if str(PYTHON_VERSION) not in sys.path:
    sys.path.insert(0, str(PYTHON_VERSION))

from evaluate_bc_rollout_divergence import (  # noqa: E402
    SemanticMove,
    classify_action_difference,
    compiled_actions_equal,
    compare_states,
)
from offline.replay_codec import StepState  # noqa: E402


def _state(*, fleet_id: int = 0, planet_ships: float = 10.0) -> StepState:
    planets = [(0, 0, 10.0, 20.0, 3.0, planet_ships, 1.0, 10.0, 20.0, False)]
    initial = [(0, -1, 10.0, 20.0, 3.0, 10.0, 1.0, 10.0, 20.0, False)]
    fleets = [(fleet_id, 0, 11.0, 20.0, 0.0, 0, 5.0)]
    return StepState(
        planets=planets,
        initial_planets=initial,
        fleets=fleets,
        comets=[],
        angular_velocity=0.0,
        step_count=4,
        next_fleet_id=fleet_id + 1,
        next_planet_id=1,
        num_agents=2,
        comet_ids=set(),
        planet_rows=[[float(x) for x in planets[0][:7]]],
        initial_planet_rows=[[float(x) for x in initial[0][:7]]],
    )


def test_action_difference_classification() -> None:
    expected = [
        SemanticMove(1, 10, 20),
        SemanticMove(2, 11, 30),
        SemanticMove(3, 12, 40),
    ]
    actual = [
        SemanticMove(1, 99, 20),
        SemanticMove(2, 11, 25),
        SemanticMove(4, 12, 40),
    ]
    result = classify_action_difference(expected, actual)
    assert result["wrong_target"] == 1
    assert result["amount_mismatch"] == 1
    assert result["launch_omission"] == 1
    assert result["extra_launch"] == 1


def test_fleet_ids_are_ignored_only_in_canonical_comparison() -> None:
    expected = _state(fleet_id=3)
    actual = _state(fleet_id=9)
    strict = compare_states(actual, expected, atol=1e-6, fleet_id_aware=True)
    canonical = compare_states(actual, expected, atol=1e-6, fleet_id_aware=False)
    assert not strict.equal
    assert canonical.equal
    assert canonical.next_fleet_id_mismatch


def test_planet_ship_difference_is_detected() -> None:
    expected = _state(planet_ships=10.0)
    actual = _state(planet_ships=9.0)
    diff = compare_states(actual, expected, atol=1e-6, fleet_id_aware=False)
    assert not diff.equal
    assert diff.planet_numeric_l1 == 1.0
    assert diff.planet_numeric_max == 1.0


def test_compiled_action_agreement_includes_raw_angle() -> None:
    expected = [[1, 0.25, 10], [2, -3.0, 5]]
    assert compiled_actions_equal(expected, [[2, -3.0, 5], [1, 0.25, 10]])
    assert not compiled_actions_equal(expected, [[1, 0.26, 10], [2, -3.0, 5]])
