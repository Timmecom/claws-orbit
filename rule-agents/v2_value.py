"""
v2 — Value-Based Targeting + Sun Avoidance + Production-aware combat

Improvements over v1:
  - Picks targets by (production * remaining_turns) / cost, not just distance
  - Skips targets blocked by the sun
  - Sends enough ships to account for enemy production during flight
  - Leads orbiting targets so fleets actually connect
  - Keeps a small reserve on each planet (defensive minimum)

This file demonstrates the pattern for using the shared `lib/` helpers:
at import time we locate the workspace root and add it to sys.path, so
`from lib.xxx import yyy` works both in local testing AND when bundled
alongside `lib/` for Kaggle submission.
"""

# --- Path setup: make `lib` importable in any execution context ------------
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
# Try candidates in order: same dir, parent, grandparent.
# Local:  agents/v2_value/main.py -> grandparent is orbit-wars/
# Bundle: main.py at tar.gz root with lib/ sibling -> _HERE contains lib
for _candidate in (_HERE, os.path.dirname(_HERE), os.path.dirname(os.path.dirname(_HERE))):
    if os.path.isdir(os.path.join(_candidate, "lib")):
        if _candidate not in sys.path:
            sys.path.insert(0, _candidate)
        break
# ---------------------------------------------------------------------------

from lib.observation import parse_observation
from lib.geometry import crosses_sun
from lib.physics import lead_target, minimum_ships_for_capture
from lib.targeting import target_value

MIN_LAUNCH = 5           # don't bother with tiny fleets
HOME_RESERVE = 3          # always keep this many ships at home planets


def agent(obs):
    view = parse_observation(obs)
    if not view.my_planets:
        return []

    candidates = view.enemy_planets + view.neutral_planets
    if not candidates:
        return []

    moves = []
    for source in view.my_planets:
        # Find the highest-value target reachable from this source
        best = None
        best_score = float("-inf")
        for target in candidates:
            score = target_value(
                source,
                target,
                turn=view.turn,
                total_turns=view.total_turns,
                angular_velocity=view.angular_velocity,
                comet_ids=view.comet_ids,
            )
            if score > best_score:
                best_score = score
                best = target

        if best is None or best_score == float("-inf"):
            continue

        # Lead orbiting targets (no-op for static ones)
        angle, t_flight = lead_target(
            source, best, max(MIN_LAUNCH, best.ships + 1), view.angular_velocity
        )

        # Double-check sun-crossing with the leading angle applied
        # (the predicted position might now be blocked)
        import math
        predicted_x = source.x + math.cos(angle) * 50
        predicted_y = source.y + math.sin(angle) * 50
        if crosses_sun(source.x, source.y, predicted_x, predicted_y, buffer=1.0):
            continue

        needed = minimum_ships_for_capture(best, t_flight)
        available = max(0, source.ships - HOME_RESERVE)

        if needed < MIN_LAUNCH or available < needed:
            continue

        moves.append([source.id, angle, needed])

    return moves
