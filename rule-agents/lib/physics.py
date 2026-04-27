"""
Game physics for Orbit Wars.

Fleet speed, travel time estimation, orbit detection, and
target leading for rotating planets.
"""

import math

from lib.geometry import distance, rotate_point, SUN_CENTER, SUN_RADIUS

ROTATION_RADIUS_LIMIT = 50.0
DEFAULT_MAX_SHIP_SPEED = 6.0


def fleet_speed(ships, max_speed=DEFAULT_MAX_SHIP_SPEED):
    """Fleet speed in board-units per turn.

    Follows the game formula:
        speed = 1.0 + (max_speed - 1.0) * (log(ships) / log(1000)) ^ 1.5

    - 1 ship: 1.0
    - ~100 ships: ~3.7
    - 1000+ ships: max_speed
    """
    if ships <= 1:
        return 1.0
    log_ratio = math.log(ships) / math.log(1000.0)
    return 1.0 + (max_speed - 1.0) * (log_ratio ** 1.5)


def travel_turns(x1, y1, x2, y2, ships):
    """Estimated turns for a fleet of `ships` ships to fly (x1,y1) -> (x2,y2).

    Returns a float; ceil it if you need an integer-turn arrival.
    """
    return math.hypot(x2 - x1, y2 - y1) / fleet_speed(ships)


def is_orbiting(planet):
    """Whether a planet rotates around the sun.

    Per the game rules: a planet orbits iff
        orbital_radius + planet.radius < 50
    where orbital_radius is its distance from the sun center.
    """
    orbital_radius = math.hypot(planet.x - SUN_CENTER[0], planet.y - SUN_CENTER[1])
    return orbital_radius + planet.radius < ROTATION_RADIUS_LIMIT


def predict_planet_position(planet, angular_velocity, turns_ahead):
    """Predict the position of a planet after `turns_ahead` turns.

    Static planets return their current position. Orbiting planets
    rotate by `angular_velocity * turns_ahead` around the sun.
    """
    if not is_orbiting(planet) or angular_velocity == 0.0:
        return planet.x, planet.y
    return rotate_point(planet.x, planet.y, angular_velocity * turns_ahead)


def lead_target(source, target, ships, angular_velocity, max_iterations=8, tolerance=0.05):
    """Backend-correct leading. Two fixes:
      (1) Fleet collision at turn k checks planet position at turn k-1
          (planets rotate AFTER fleet collision each step).
      (2) Fleet hits planet edge (at distance target.radius from center),
          not the center. Account for this in flight-time.
      (3) Spawn offset: fleets spawn at source.radius + 0.1 from source center.

    For static targets, returns analytic solution.
    Returns (angle_radians, integer_turn_arrival).
    """
    speed = fleet_speed(ships)
    spawn_offset = source.radius + 0.1  # matches backend line 564-565

    # Effective travel distance = center-to-center distance minus spawn
    # offset minus target radius (we hit the edge, not the center).
    def flight_time(dist_center):
        return max(0.0, dist_center - spawn_offset - target.radius) / speed

    # Static target: one-shot analytic solution
    if not is_orbiting(target) or angular_velocity == 0.0:
        dx, dy = target.x - source.x, target.y - source.y
        dist = math.hypot(dx, dy)
        return math.atan2(dy, dx), flight_time(dist)

    # Stage 1: continuous fixed-point iteration on real-valued flight time
    tx, ty = target.x, target.y
    dist = math.hypot(tx - source.x, ty - source.y)
    t = flight_time(dist)

    for _ in range(max_iterations):
        tx, ty = predict_planet_position(target, angular_velocity, t)
        dist = math.hypot(tx - source.x, ty - source.y)
        t_new = flight_time(dist)
        if abs(t_new - t) < tolerance:
            t = t_new
            break
        t = t_new

    # Stage 2: snap to integer turn. CRITICAL: fleet arrives during step k's
    # collision phase, which uses planet position at step k-1 (before this
    # step's rotation happens). So aim at predict_planet_position(..., k-1).
    best_k = max(1, int(round(t)))
    best_residual = float("inf")
    best_tx, best_ty = tx, ty
    for k in (max(1, int(math.floor(t))), max(1, int(round(t))), max(1, int(math.ceil(t)))):
        px, py = predict_planet_position(target, angular_velocity, k - 1)
        d = math.hypot(px - source.x, py - source.y)
        expected_k = flight_time(d)
        residual = abs(k - expected_k)
        if residual < best_residual:
            best_residual = residual
            best_k = k
            best_tx, best_ty = px, py

    angle = math.atan2(best_ty - source.y, best_tx - source.x)
    return angle, float(best_k)


def minimum_ships_for_capture(target, travel_turns_estimate=0.0):
    """How many ships to send to guarantee capture of `target`.

    Accounts for enemy-produced ships during flight. For neutrals,
    production is included in the planet field but they don't produce
    until captured, so we use 0.
    """
    if target.owner == -1:
        return int(target.ships) + 1
    # Enemy planet: they produce while our fleet is en route.
    reinforcements = int(math.ceil(target.production * travel_turns_estimate))
    return int(target.ships) + reinforcements + 1