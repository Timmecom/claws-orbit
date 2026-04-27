"""
Threat analysis.

Given the current observation, figure out:
  - Where each enemy fleet is headed (project its ray onto planets)
  - When it will arrive
  - Per-owned-planet net threat over future turns
"""

import math
from collections import defaultdict

from lib.geometry import crosses_sun, SUN_RADIUS, BOARD_SIZE
from lib.physics import fleet_speed, predict_planet_position, is_orbiting


def project_fleet_destination(fleet, planets, angular_velocity, max_turns=150, cache=None):
    """Figure out which planet a fleet will hit, and when.

    Walks the fleet's ray forward turn-by-turn, checking collision with
    each planet (accounting for orbit). Returns (planet_id, arrival_turns)
    or (None, None) if the fleet leaves the board or dies in the sun first.

    This is an approximation — it uses integer turn steps and does not
    do continuous collision within a turn. Good enough for threat scoring.

    If `cache` (GameCache) is provided, uses it for fast orbit prediction.
    max_turns dropped to 150 (from 200) — fleets taking longer are rarely
    relevant for threat assessment, and we save 25% of the inner loop.
    """
    speed = fleet_speed(fleet.ships)
    dx = math.cos(fleet.angle) * speed
    dy = math.sin(fleet.angle) * speed

    x, y = fleet.x, fleet.y

    # Early termination: if the fleet's initial heading points immediately
    # off-board (near-zero speed components with wrong sign), skip projection
    # Note: this can't help a lot because most fleets are launched toward
    # valid targets, but it's free.

    for t in range(1, max_turns + 1):
        prev_x, prev_y = x, y
        x += dx
        y += dy

        # Out of bounds?
        if x < 0 or x > BOARD_SIZE or y < 0 or y > BOARD_SIZE:
            return None, None

        # Died in the sun?
        if crosses_sun(prev_x, prev_y, x, y, buffer=0.0):
            return None, None

        # Hit a planet?
        for p in planets:
            # Where will this planet be at time t?
            if cache is not None:
                px, py = cache.predict_position(p, t)
            else:
                px, py = predict_planet_position(p, angular_velocity, t)

            # Continuous check: does the segment prev->current pass within
            # p.radius of (px,py)?
            seg_dx = x - prev_x
            seg_dy = y - prev_y
            seg_len_sq = seg_dx * seg_dx + seg_dy * seg_dy
            if seg_len_sq == 0:
                continue
            u = ((px - prev_x) * seg_dx + (py - prev_y) * seg_dy) / seg_len_sq
            if u < 0.0:
                u = 0.0
            elif u > 1.0:
                u = 1.0
            closest_x = prev_x + u * seg_dx
            closest_y = prev_y + u * seg_dy
            d_x = closest_x - px
            d_y = closest_y - py
            if d_x * d_x + d_y * d_y <= p.radius * p.radius:
                # Skip source planet on turn 1 (fleet just launched)
                if t == 1 and p.id == fleet.from_planet_id:
                    continue
                return p.id, t

    return None, None


def incoming_fleets_by_planet(view):
    """Returns {planet_id: [(arrival_turn, owner, ships), ...]} for all fleets.

    Arrival turn is relative to now (1 means "arrives next turn").
    Use this to compute per-planet threat over a horizon.
    """
    result = defaultdict(list)
    for fleet in view.fleets:
        planet_id, arrival = project_fleet_destination(
            fleet, view.planets, view.angular_velocity
        )
        if planet_id is not None:
            result[planet_id].append((arrival, fleet.owner, fleet.ships))
    return result


def net_threat(planet, incoming_list, player, horizon=50):
    """Positive => planet is in danger, and when.

    Simulates the garrison over `horizon` turns considering:
      - Current ownership and ships
      - Production (if still owned by same player)
      - Incoming friendly and hostile fleets

    Returns (earliest_loss_turn, worst_deficit) or (None, 0) if safe.
    """
    garrison = planet.ships
    owner = planet.owner

    # Group incoming by arrival turn
    by_turn = defaultdict(list)
    for arrival, fleet_owner, ships in incoming_list:
        by_turn[arrival].append((fleet_owner, ships))

    earliest_loss = None
    worst_deficit = 0

    for t in range(1, horizon + 1):
        # Production happens each turn if owned
        if owner != -1:
            garrison += planet.production

        if t in by_turn:
            # Group arriving fleets by owner
            by_owner = defaultdict(int)
            for fo, ships in by_turn[t]:
                by_owner[fo] += ships

            # Separate friendlies (same owner as planet) from attackers
            friend_ships = by_owner.pop(owner, 0) if owner != -1 else 0
            garrison += friend_ships

            if by_owner:
                # Resolve combat: top attacker vs rest.
                sorted_attackers = sorted(by_owner.items(), key=lambda kv: -kv[1])
                top_attacker_owner, top_ships = sorted_attackers[0]
                second_ships = sorted_attackers[1][1] if len(sorted_attackers) > 1 else 0

                if top_ships == second_ships:
                    # Tie — all attackers die, garrison unchanged
                    pass
                else:
                    surviving = top_ships - second_ships
                    if top_attacker_owner == owner:
                        garrison += surviving
                    else:
                        # Attacker fights garrison
                        if surviving > garrison:
                            # Planet flips
                            if owner == player:
                                if earliest_loss is None:
                                    earliest_loss = t
                                worst_deficit = max(worst_deficit, surviving - garrison)
                            owner = top_attacker_owner
                            garrison = surviving - garrison
                        else:
                            garrison -= surviving

    return earliest_loss, worst_deficit