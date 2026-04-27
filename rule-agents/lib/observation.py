"""
Observation parsing helpers.

The raw `obs` passed to an agent can be either a dict or an object with
attribute access, depending on how the environment invokes the agent.
These helpers normalize access and give you ready-to-use named tuples.

Turn tracking: kaggle_environments does not always include a `step` field
in the observation for orbit_wars. We fall back to a module-level counter
so `parse_observation(obs).turn` is always available.
"""

from collections import namedtuple
from kaggle_environments.envs.orbit_wars.orbit_wars import Planet, Fleet


# A normalized view over a single turn's observation.
View = namedtuple(
    "View",
    [
        "player",             # int: our player ID (0-3)
        "turn",               # int: current turn (0-indexed)
        "total_turns",        # int: episode length (default 500)
        "planets",            # list[Planet]
        "fleets",             # list[Fleet]
        "my_planets",         # list[Planet] owned by us
        "enemy_planets",      # list[Planet] owned by anyone else, not neutral
        "neutral_planets",    # list[Planet] with owner == -1
        "my_fleets",          # list[Fleet] owned by us
        "enemy_fleets",       # list[Fleet] not owned by us
        "angular_velocity",   # float: planet rotation rate
        "initial_planets",    # list[Planet]: positions at t=0
        "comet_ids",          # set[int]: which planet IDs are comets
        "comets",             # list[dict]: full comet trajectory data
        "overage_time",       # float: remaining overage budget (seconds)
    ],
)


# Global turn counter, used when obs does not expose `step`.
# Resets automatically when we see turn 0 signals.
_TURN_COUNTER = {"last_planets_signature": None, "turn": 0}


def _get(obs, key, default=None):
    """Access obs[key] whether obs is a dict or an attribute-carrying object."""
    if isinstance(obs, dict):
        return obs.get(key, default)
    return getattr(obs, key, default)


def _infer_turn(obs, planets):
    """Infer the current turn when not provided.

    We track a module-level counter that increments each call. Also supports
    explicit 'step' or 'turn' fields if the environment provides them.
    """
    # Prefer explicit fields if present
    for key in ("step", "turn"):
        val = _get(obs, key, None)
        if isinstance(val, int):
            _TURN_COUNTER["turn"] = val
            return val

    # Heuristic: at turn 0, home planets have 10 ships and we own exactly one.
    # If we detect that signature AND haven't seen it before, reset to 0.
    my_count = sum(1 for p in planets if p.owner == _get(obs, "player", 0))
    ships_sum = sum(p.ships for p in planets if p.owner == _get(obs, "player", 0))
    signature = (my_count, ships_sum)

    if (
        my_count == 1
        and ships_sum == 10
        and _TURN_COUNTER["last_planets_signature"] != signature
    ):
        _TURN_COUNTER["turn"] = 0
    else:
        _TURN_COUNTER["turn"] += 1

    _TURN_COUNTER["last_planets_signature"] = signature
    return _TURN_COUNTER["turn"]


def parse_observation(obs, total_turns=500):
    """Parse a raw obs into a convenient View namedtuple."""
    player = _get(obs, "player", 0)

    raw_planets = _get(obs, "planets", []) or []
    raw_fleets = _get(obs, "fleets", []) or []
    raw_initial = _get(obs, "initial_planets", []) or []

    planets = [Planet(*p) for p in raw_planets]
    fleets = [Fleet(*f) for f in raw_fleets]
    initial_planets = [Planet(*p) for p in raw_initial]

    my_planets = [p for p in planets if p.owner == player]
    enemy_planets = [p for p in planets if p.owner != player and p.owner != -1]
    neutral_planets = [p for p in planets if p.owner == -1]

    my_fleets = [f for f in fleets if f.owner == player]
    enemy_fleets = [f for f in fleets if f.owner != player]

    turn = _infer_turn(obs, planets)

    comet_ids = set(_get(obs, "comet_planet_ids", []) or [])
    comets = _get(obs, "comets", []) or []

    angular_velocity = float(_get(obs, "angular_velocity", 0.0) or 0.0)
    overage_time = float(_get(obs, "remainingOverageTime", 0.0) or 0.0)

    return View(
        player=player,
        turn=turn,
        total_turns=total_turns,
        planets=planets,
        fleets=fleets,
        my_planets=my_planets,
        enemy_planets=enemy_planets,
        neutral_planets=neutral_planets,
        my_fleets=my_fleets,
        enemy_fleets=enemy_fleets,
        angular_velocity=angular_velocity,
        initial_planets=initial_planets,
        comet_ids=comet_ids,
        comets=comets,
        overage_time=overage_time,
    )


def reset_turn_counter():
    """Call between episodes in local testing to reset the fallback counter."""
    _TURN_COUNTER["last_planets_signature"] = None
    _TURN_COUNTER["turn"] = 0
