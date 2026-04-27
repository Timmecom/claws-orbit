"""
Per-turn computation cache.

Expensive per-planet computations (is_orbiting, initial position lookup,
orbital parameters) get computed once per agent call and reused across
all the nested loops. Build once at the top of agent(), pass it around.

Typical speedup:
  - 30 planets × 20 fleets × 150 turns of projection = 90k inner-loop iterations
  - Without cache: 90k * (hypot + atan2 + is_orbiting) per fleet projection
  - With cache: 90k * (scalar math) — 3-5x faster overall

This matters most for:
  - project_fleet_destination (called once per fleet)
  - planet_quadrant / _initial_position (called for every target eval)
  - predict_planet_position (called inside projection loops)
"""

import math

from lib.geometry import SUN_CENTER

ROTATION_RADIUS_LIMIT = 50.0


class GameCache:
    """Precomputed per-planet data for one agent turn.

    Fields:
      is_orbiting[planet_id] -> bool
      orbital_radius[planet_id] -> float (distance from sun, from INITIAL pos)
      current_angle[planet_id] -> float (angle from sun to CURRENT position)
      current_radius[planet_id] -> float (distance from sun to CURRENT position)
      init_angle[planet_id] -> float (angle from sun to INITIAL pos)
      init_position[planet_id] -> (x, y) tuple from initial_planets
      initial_quadrant[planet_id] -> (qx, qy)
    """

    __slots__ = (
        "is_orbiting",
        "orbital_radius",
        "current_angle",
        "current_radius",
        "init_angle",
        "init_position",
        "initial_quadrant",
        "angular_velocity",
    )

    def __init__(self, view):
        self.is_orbiting = {}
        self.orbital_radius = {}
        self.current_angle = {}
        self.current_radius = {}
        self.init_angle = {}
        self.init_position = {}
        self.initial_quadrant = {}
        self.angular_velocity = view.angular_velocity

        init_by_id = {ip.id: ip for ip in view.initial_planets}

        cx, cy = SUN_CENTER
        for p in view.planets:
            ip = init_by_id.get(p.id)
            if ip is not None:
                ix, iy = ip.x, ip.y
            else:
                ix, iy = p.x, p.y
            self.init_position[p.id] = (ix, iy)

            qx = -1 if ix < cx else 1
            qy = -1 if iy < cy else 1
            self.initial_quadrant[p.id] = (qx, qy)

            # Orbital parameters from INITIAL position
            dx = ix - cx
            dy = iy - cy
            r = math.hypot(dx, dy)
            self.orbital_radius[p.id] = r
            orbiting = (r + p.radius) < ROTATION_RADIUS_LIMIT
            self.is_orbiting[p.id] = orbiting

            if orbiting:
                self.init_angle[p.id] = math.atan2(dy, dx)
                # Also cache CURRENT angle (avoids atan2 in predict_position)
                cur_dx = p.x - cx
                cur_dy = p.y - cy
                self.current_radius[p.id] = math.hypot(cur_dx, cur_dy)
                self.current_angle[p.id] = math.atan2(cur_dy, cur_dx)
            else:
                self.init_angle[p.id] = 0.0
                self.current_radius[p.id] = 0.0
                self.current_angle[p.id] = 0.0

    def predict_position(self, planet, turns_ahead):
        """Predict where a planet will be after `turns_ahead` turns.

        Static: return current. Orbiting: use cached current_angle + delta.
        """
        if not self.is_orbiting.get(planet.id, False) or self.angular_velocity == 0.0:
            return planet.x, planet.y
        r = self.current_radius[planet.id]
        new_angle = self.current_angle[planet.id] + self.angular_velocity * turns_ahead
        return (
            SUN_CENTER[0] + r * math.cos(new_angle),
            SUN_CENTER[1] + r * math.sin(new_angle),
        )

    def initial_position_of(self, planet_id):
        return self.init_position.get(planet_id)

    def quadrant_of(self, planet_id):
        return self.initial_quadrant.get(planet_id)