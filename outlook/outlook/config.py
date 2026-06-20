"""Central configuration for the Orbit Wars time-series outlook model.

Everything tunable lives here so A/B experiments only touch one file. Values
that were *agreed and frozen* with the project owner are marked FROZEN; do not
change those without an explicit decision.

The task (recap):
    At decision step ``i`` we look back over a window of WINDOW steps
    (``i-9 .. i`` inclusive) and predict, for the state HORIZON steps ahead
    (``i+15``), each player's *net gain* in three quantities:
        - ships      (planet ships + in-flight fleet ships)
        - planets    (count of owned planets)
        - production (sum of owned-planet production)
    Targets are rescaled to roughly [-1, 1] by fixed divisors.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Window / horizon  (FROZEN -- do not A/B these for now)
# ---------------------------------------------------------------------------
WINDOW = 10          # number of past steps used, inclusive of the decision step
HORIZON = 15         # predict the state this many steps ahead of step i

# ---------------------------------------------------------------------------
# Game constants (mirrored from python_version/orbit_wars.py)
# ---------------------------------------------------------------------------
BOARD_SIZE = 100.0
CENTER = BOARD_SIZE / 2.0          # sun at (50, 50)
SUN_RADIUS = 10.0                  # fleets crossing within this of the sun are destroyed
ROTATION_RADIUS_LIMIT = 50.0       # planet rotates iff orbital_radius + radius < this
# Max fleet speed (configuration.shipSpeed default). Actual per-turn speed uses
# the engine formula: 1 + (SHIP_SPEED-1)*(log(ships)/log(1000))**1.5, clamped.
SHIP_SPEED = 6.0
# Upper bound on the fleet forward-simulation (slow 1-ship fleet crossing the
# board diagonal ~141 units at speed 1 needs ~141 ticks).
MAX_SIM_TURNS = 200
# Group H proximity: a planet is "within striking reach" of another if their
# straight-line distance is below this (~12-15 turns at a typical attack speed).
REACH_DIST = 45.0
NEUTRAL_OWNER = -1

# ---------------------------------------------------------------------------
# Seat ordering (FROZEN). Absolute 12-output model. Players are ordered by the
# quadrant their home base sits in, detected from initial_planets centroids:
#   index 0 = bottom-right (BR), 1 = top-right (TR),
#   index 2 = bottom-left (BL),  3 = top-left (TL)
# Quadrant convention: board y grows downward in array terms, but we define
# quadrants purely by (x<CENTER / x>=CENTER, y<CENTER / y>=CENTER) and map them
# to this order in features/geometry.py.
# ---------------------------------------------------------------------------
SEAT_ORDER = ("BR", "TR", "BL", "TL")  # index -> quadrant label

# ---------------------------------------------------------------------------
# Fleet ETA buckets (group B). ETA = dist_to_target / min(ships, SHIP_SPEED).
# Buckets are [lo, hi) in turns; last bucket is open-ended.  (Tunable later.)
# ---------------------------------------------------------------------------
ETA_BUCKETS = ((0, 3), (3, 8), (8, 16), (16, float("inf")))  # 0-2,3-7,8-15,16+

# Target-type labels for an inferred fleet/action destination.
TARGET_OWN = "own"
TARGET_NEUTRAL = "neutral"
TARGET_ENEMY = "enemy"
TARGET_TYPES = (TARGET_OWN, TARGET_NEUTRAL, TARGET_ENEMY)

# ---------------------------------------------------------------------------
# Target scaling divisors (owner-provided; verified against data distribution).
# net_gain / divisor  ->  roughly [-1, 1]
# ---------------------------------------------------------------------------
SCALE_SHIPS = 200.0
SCALE_PLANETS = 5.0
SCALE_PRODUCTION = 15.0

# ---------------------------------------------------------------------------
# Windowing rules (FROZEN per owner):
#   - skip warm-up: only emit a sample when a full WINDOW of history exists
#     (decision step i >= WINDOW - 1)
#   - drop samples whose horizon i+HORIZON exceeds the last available step
#   - an eliminated seat "bleeds" to its final value (its gain reflects the
#     final state it reached, not a masked NaN)
# ---------------------------------------------------------------------------
MIN_DECISION_STEP = WINDOW - 1     # earliest i with a full look-back window

# ---------------------------------------------------------------------------
# Data sampling
# ---------------------------------------------------------------------------
DATASET_SLUG = "kaggle/orbit-wars-episodes-2026-06-19"
SAMPLE_REPLAYS = 25                # local subset; scale up on the owner's server

# Split is BY GAME (never by step) to avoid leakage between correlated windows.
VAL_FRACTION = 0.2
RANDOM_SEED = 42
