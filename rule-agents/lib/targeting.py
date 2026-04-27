"""
Target selection heuristics.

The core function is `target_value`, which scores a (source, target)
pair by expected return on investment. Higher is better.
"""

import math

from lib.geometry import crosses_sun
from lib.physics import fleet_speed, minimum_ships_for_capture


def target_value(
    source,
    target,
    turn,
    total_turns=500,
    angular_velocity=0.0,
    comet_ids=None,
):
    """Score a (source, target) capture.

    Factors:
      - target production (more = better, compounds over remaining game)
      - ships needed (fewer = better)
      - travel time (faster = better — ships in flight are exposed)
      - comet penalty: comets leave the board, their production cap is limited

    Returns a float score; -inf if the capture is impossible or the sun blocks.
    """
    if crosses_sun(source.x, source.y, target.x, target.y, buffer=1.0):
        return float("-inf")

    # Rough travel time using a mid-sized fleet estimate
    ships_guess = max(10, target.ships + 1)
    t_flight = math.hypot(source.x - target.x, source.y - target.y) / fleet_speed(ships_guess)
    ships = minimum_ships_for_capture(target, t_flight)

    if source.ships < ships:
        return float("-inf")

    remaining_turns = max(1, total_turns - turn)

    # Comets have a limited lifespan on the board
    is_comet = comet_ids is not None and target.id in comet_ids
    effective_turns = min(remaining_turns, 100) if is_comet else remaining_turns

    # Production value = what this planet will generate over its expected life
    production_value = target.production * effective_turns

    # Cost = ships spent + opportunity cost of tied-up ships in flight
    cost = ships + t_flight * 0.5

    return production_value / cost


def best_target(source, candidates, turn, total_turns=500, angular_velocity=0.0, comet_ids=None):
    """Return (target, score) for the best candidate target, or (None, -inf)."""
    best = None
    best_score = float("-inf")
    for t in candidates:
        score = target_value(
            source, t, turn, total_turns, angular_velocity, comet_ids
        )
        if score > best_score:
            best_score = score
            best = t
    return best, best_score


def ships_to_launch(source, target, min_launch=5, keep_in_reserve=0):
    """How many ships to actually send, respecting source garrison + reserve.

    Returns an integer in [0, source.ships - keep_in_reserve].
    Returns 0 if we can't afford the capture or the launch is too small.
    """
    available = max(0, source.ships - keep_in_reserve)

    # Compute ships needed including flight-time production
    import math
    t_flight = math.hypot(source.x - target.x, source.y - target.y) / fleet_speed(
        max(10, target.ships + 1)
    )
    needed = minimum_ships_for_capture(target, t_flight)

    if available < needed or needed < min_launch:
        return 0
    return needed
