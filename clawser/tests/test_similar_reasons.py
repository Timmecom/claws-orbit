from clawser.clawser.board.similar_seeds import _reason_strings


def test_reason_strings_describe_largest_deltas():
    reasons = _reason_strings([0.0, 0.2, 0.4], [0.3, 0.1, 0.45])

    assert reasons[0].startswith("+0.30 planet count")
    assert any("rotating planets" in reason for reason in reasons)
