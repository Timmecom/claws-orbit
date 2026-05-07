from clawser.clawser.board.quadrants import quadrant_quotient


def test_quadrant_quotient_weights_rotating_share():
    assert quadrant_quotient(0.25, 0.0) == 0.25
    assert quadrant_quotient(0.25, 1.0) == 0.375
    assert quadrant_quotient(0.4, 0.5) == 0.5
