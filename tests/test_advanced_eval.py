from __future__ import annotations

import math

import orbit_wars_rs
import pytest


def test_advanced_eval_logging_surface_and_equal_start_prior_2p() -> None:
    env = orbit_wars_rs.VectorizedOrbitWarsV3(1, 2, 7, False)
    env.reset()

    rows = env.debug_advanced_eval_all(0)

    assert len(rows) == 2
    values = [row["value_01"] for row in rows]
    assert values[0] == values[1]
    assert values[0] == pytest.approx(0.5, abs=0.01)
    for row in rows:
        assert 0.0 <= row["value_01"] <= 1.0
        assert math.isfinite(row["raw_score"])
        assert row["confidence"] > 0.0
        assert len(row["quiet"]) == 4
        assert len(row["terms"]) >= 40
        assert "learned_weights_not_tuned_yet" in row["omitted"]
        names = {term["name"] for term in row["terms"]}
        assert "calibration.untuned_runtime_intercept" in names
        assert "quiet.slope" in names
        assert "initiative.best_attack" in names
        assert "fleets.confirmed_attack" in names


def test_advanced_eval_equal_start_prior_4p_is_win_probability_not_rank_reward() -> None:
    env = orbit_wars_rs.VectorizedOrbitWarsV3(1, 4, 7, False)
    env.reset()

    rows = env.debug_advanced_eval_all(0)

    assert len(rows) == 4
    values = [row["value_01"] for row in rows]
    assert len(set(values)) == 1
    assert values[0] == pytest.approx(0.25, abs=0.02)
