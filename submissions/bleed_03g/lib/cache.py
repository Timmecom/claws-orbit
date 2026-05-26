"""Unified per-turn world cache.

`GameCache` is kept as the historical import name, but it now uses the same
`WorldModel` object as physics, targeting, and threat helpers. This avoids the
old split where route simulation ignored comet and initial-planet data when a
cache object was passed instead of a physics context.
"""

from lib.physics import WorldModel


class GameCache(WorldModel):
    """Backward-compatible alias for the unified world/cache model."""

    def initial_position_of(self, planet_id):
        pos = self.current_position.get(planet_id)
        init = self.initial_by_id.get(planet_id)
        return (init.x, init.y) if init is not None else pos

    def quadrant_of(self, planet_id):
        init = self.initial_by_id.get(planet_id)
        pos = (init.x, init.y) if init is not None else self.current_position.get(planet_id)
        if pos is None:
            return None
        return (-1 if pos[0] < 50.0 else 1, -1 if pos[1] < 50.0 else 1)
