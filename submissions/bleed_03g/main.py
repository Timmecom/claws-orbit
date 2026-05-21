"""
bleed_03g - 03d tempo core with selective possession discipline.

The agent builds a per-turn world view, projects safety, creates comparable
candidate plans, scores every non-emergency launch through one value model, and
selects non-conflicting actions while preserving locked defense.
"""

import os
import sys
import math
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
for _candidate in (_HERE, os.path.dirname(_HERE), os.path.dirname(os.path.dirname(_HERE))):
    if os.path.isdir(os.path.join(_candidate, "lib")):
        if _candidate not in sys.path:
            sys.path.insert(0, _candidate)
        break

from lib.observation import parse_observation
from lib.physics import WorldModel, plan_send, fleet_speed
from lib.threat import incoming_fleets_by_planet, net_threat, resolve_arrivals
from lib.targeting import plan_capture


# ---------------------------------------------------------------------------
# Active tuning values
# ---------------------------------------------------------------------------
COMET_EVAC_THRESHOLD = 8
IMMEDIATE_DEFENSE_HORIZON = 8
SAFETY_HORIZON = 60
MIN_ATTACK_LAUNCH = 4
MIN_DEFENSE_LAUNCH = 1
MIN_STAGING_LAUNCH = 4
OPENING_WINDOW = 30
ENDGAME_WINDOW = 60
DEFENSE_ROI_THRESHOLD = 3.5
STAGING_SURPLUS_THRESHOLD = 6
HAMMER_CLUSTER_FRACTION = 0.35
HAMMER_ABSOLUTE_FLOOR = 35
OPENING_ANCHOR_PROD = 2
OPENING_ANCHOR_LOOKAHEAD = 4

# Normal anchor: short wait only.
ANCHOR_MAX_WAIT = 4
ANCHOR_MARGIN = 1.15

# Special case: close high-production neutral in opening.
# This prevents the bot from taking a weak prod-1 planet while ignoring
# a nearby prod-3 anchor that needs several turns of saving.
HIGH_PROD_ANCHOR_MIN_PROD = 3
HIGH_PROD_ANCHOR_MAX_WAIT = 14
HIGH_PROD_ANCHOR_MAX_DIST = 30.0

PUNISH_MARGIN = 1.25
VALUE_HORIZON_OPENING = 100
VALUE_HORIZON_MID = 90
VALUE_HORIZON_LATE = 70
MAX_NEUTRAL_TARGETS_PER_SOURCE_OPENING = 10
MAX_NEUTRAL_TARGETS_PER_SOURCE_MID = 6
MAX_ENEMY_TARGETS_PER_SOURCE = 6

STAGING_SHIP_OPPORTUNITY_COST = 0.03
STAGING_ENABLED_ATTACK_MULT = 0.65
DEFENSE_PROD_MULT = 1.0
DEFENSE_IMPORTANCE_MULT = 0.25
DEFENSE_TEMPO_MULT = 0.35
GROUP_ATTACK_MAX_ETA = 45
GROUP_ATTACK_MAX_SOURCES = 3

# Recovery switches: keep ambitious midgame features off until source-safety
# and telemetry prove they are useful. Staging transfers caused own-planet
# ping-pong in the supplied replay; group attacks need synchronized arrivals.
ENABLE_STAGING_TRANSFERS = False
ENABLE_GROUP_ATTACK = False

# ETA-based latent reserves. Distance-only reserve missed long-reach fleets.
LATENT_THREAT_CLOSE_ETA = 12
LATENT_THREAT_FAR_ETA = 18
SOURCE_SAFETY_HORIZON = 35

# Rich-compact / compact-contested opening override. This is deliberately
# narrow: only cheap prod-4+ neutrals can spend into locked reserve, and
# post-launch source safety still has final veto power.
OPENING_PRIORITY_PROD = 4
OPENING_PRIORITY_MAX_NEUTRAL_SHIPS = 12
OPENING_PRIORITY_MAX_ETA = 16
OPENING_PRIORITY_MAX_TURN = 30
OPENING_PRIORITY_BONUS = 85.0
OPENING_PRIORITY_MAX_ENEMY_ADVANTAGE = 3.0
COMPACT_CONTESTED_HOME_ENEMY_DIST = 55.0
COMPACT_PRIORITY_HOME_DIST = 38.0
CORE_DEFENSE_MAX_ABSOLUTE = 45
CORE_DEFENSE_MAX_FRACTION = 0.45

# Recapture pressure. These are deliberately scoped: enemy_recapture may
# touch locked reserve, but every source still must pass post-launch source
# survival. This addresses candidate starvation after the enemy steals
# high-production planets without reopening unsafe source drain.
ENEMY_RECAPTURE_MAX_TURN = 180
ENEMY_RECAPTURE_RECENT_LOSS_AGE = 18
ENEMY_RECAPTURE_MIN_PROD = 3
ENEMY_RECAPTURE_MAX_GARRISON = 70
ENEMY_RECAPTURE_MAX_ETA = 24
ENEMY_RECAPTURE_BONUS = 140.0
ENEMY_RECAPTURE_LOCKED_FRACTION = 1.0

# Narrow two-source recapture bundle. This is not broad group attack; it only
# targets recently lost / original home / high-production low-garrison planets.
RECAPTURE_BUNDLE_MAX_SOURCES = 2
RECAPTURE_BUNDLE_MAX_ETA = 22
RECAPTURE_BUNDLE_MAX_ARRIVAL_SPREAD = 3
RECAPTURE_BUNDLE_MAX_AGE = 18
RECAPTURE_BUNDLE_NEED_MARGIN = 3


# 03g: board/phase policy. These are intentionally simple classifiers, not a
# full ML board model. The goal is to keep 03d tempo on rich boards while
# switching to possession discipline on fortified contested boards.
BOARD_MODE_TEMPO_RICH = "tempo_rich"
BOARD_MODE_FORTIFIED_CONTESTED = "fortified_contested"
BOARD_MODE_DEFAULT = "default"

# Foundation anchors are the opening prod-5 equivalents on fortified boards.
# They are allowed to be thin early, but must pass source safety.
FOUNDATION_ANCHOR_MAX_TURN = 12
FOUNDATION_ANCHOR_MIN_PROD = 5
FOUNDATION_ANCHOR_MAX_SHIPS = 18
FOUNDATION_ANCHOR_MAX_ETA = 16
FOUNDATION_ANCHOR_BONUS = 180.0

# Target saturation and possession discipline. These should stop duplicate
# launch spam without suppressing necessary reinforcement of thin anchors.
SATURATION_HORIZON_EXTRA = 5
SATURATION_MIN_BUFFER = 2
ANCHOR_CONSOLIDATION_MAX_AGE = 12
ANCHOR_CONSOLIDATION_MIN_PROD = 4
ANCHOR_CONSOLIDATION_MAX_ETA = 16
ANCHOR_CONSOLIDATION_BONUS = 55.0

# Hammer anticipation. A hammer source is an enemy planet with enough ships to
# threaten a high-value planet soon, before ownership has already flipped.
HAMMER_STACK_MIN = 55
HAMMER_ETA_TO_HIGH_VALUE = 18
HAMMER_RATIO_TO_TARGET = 1.25
COUNTER_HAMMER_BONUS = 120.0
COUNTER_HAMMER_MAX_ETA = 24

# Soft hold quality. Only source death and impossible routes are hard rejects.
# Weak holds are mostly penalties so 03g keeps 03d's candidate throughput.
HOLD_TURNS_TEMPO = 8
HOLD_TURNS_FORTIFIED = 10
MIN_HOLD_BUFFER_TEMPO = 6
MIN_HOLD_BUFFER_FORTIFIED = 10
HOLD_MISSING_SHIP_PENALTY = 5.5
HOLD_FLIP_BACK_PENALTY = 80.0
HOLD_HARD_REJECT_LOW_PROD = 2

# Split enemy attack classes. Locked reserve access is now class/mode-specific
# rather than broad enemy_recapture access.
ENEMY_FRESH_GAIN_AGE = 12
ENEMY_FRESH_GAIN_MIN_PROD = 3
ENEMY_FRESH_GAIN_MAX_GARRISON = 55
ENEMY_FRESH_GAIN_BONUS = 90.0
LOCKED_FRACTION_RECAPTURE_HARD_TEMPO = 1.0
LOCKED_FRACTION_FRESH_GAIN_TEMPO = 0.6
LOCKED_FRACTION_OPPORTUNISTIC_TEMPO = 0.2
LOCKED_FRACTION_RECAPTURE_HARD_FORTIFIED = 0.8
LOCKED_FRACTION_FRESH_GAIN_FORTIFIED = 0.35
LOCKED_FRACTION_OPPORTUNISTIC_FORTIFIED = 0.0
LOCKED_FRACTION_COUNTER_HAMMER = 0.8

# Fortified boards should avoid thin, simultaneous frontier commitments and
# low-production detours while high-production anchors are contested.
MAX_PARALLEL_FRONTIER_CAPTURES_FORTIFIED = 2
LOW_PROD_CAPTURE_PENALTY_FORTIFIED = 60.0
FORTIFIED_OPPORTUNISTIC_MAX_GARRISON = 45

DEBUG = False

WEIGHTS = {
    "production_gain": 0.90,
    "enemy_denial": 0.95,
    "ship_swing": 1.00,
    "position_value": 0.65,
    "tempo_bonus": 1.35,
    "comet_mobility_bonus": 0.85,
    "ships_cost": 1.20,
    "travel_penalty": 0.85,
    "source_exposure_penalty": 1.75,
    "failure_risk_penalty": 1.4,
    "overkill_penalty": 0.70,
}


_EPISODE = {"sig": None, "last_owner": {}, "lost_turn": {}, "enemy_gain_turn": {}, "my_capture_turn": {}}


def _episode_signature(view):
    return tuple(
        sorted(
            (p.id, round(p.x, 2), round(p.y, 2), round(p.radius, 2), p.production)
            for p in (view.initial_planets or view.planets)
        )
    )


class Safety:
    __slots__ = (
        "loss_turn",
        "deficit",
        "defense_need",
        "importance",
        "defend_roi",
        "abandon_ok",
        "owner_by_turn",
        "ships_by_turn",
        "labels",
    )

    def __init__(
        self,
        loss_turn=None,
        deficit=0,
        defense_need=0,
        importance=0.0,
        defend_roi=0.0,
        abandon_ok=True,
        owner_by_turn=None,
        ships_by_turn=None,
        labels=None,
    ):
        self.loss_turn = loss_turn
        self.deficit = int(max(0, deficit))
        self.defense_need = int(max(0, defense_need))
        self.importance = float(importance)
        self.defend_roi = float(defend_roi)
        self.abandon_ok = bool(abandon_ok)
        self.owner_by_turn = owner_by_turn or {}
        self.ships_by_turn = ships_by_turn or {}
        self.labels = labels or []


class Surplus:
    __slots__ = ("locked", "elastic", "free")

    def __init__(self, locked, elastic, free):
        self.locked = int(max(0, locked))
        self.elastic = int(max(0, elastic))
        self.free = int(max(0, free))

    @property
    def available(self):
        return self.elastic + self.free


class TurnTables:
    __slots__ = (
        "incoming_map",
        "threat_table",
        "safety_map",
        "dist_table",
        "surplus_map",
        "enemy_outgoing",
        "cluster_available",
        "best_direct_by_source",
        "capture_cache",
        "send_cache",
        "future_pos_cache",
        "position_value_cache",
        "source_exposure_cache",
        "contest_risk_cache",
        "rough_route_cache",
        "timeline_cache",
        "target_prior",
        "source_order_by_target",
        "source_rank_by_target",
        "stats",
    )

    def __init__(self):
        self.incoming_map = {}
        self.threat_table = {}
        self.safety_map = {}
        self.dist_table = {}
        self.surplus_map = {}
        self.enemy_outgoing = {}
        self.cluster_available = 0
        self.best_direct_by_source = {}
        self.capture_cache = {}
        self.send_cache = {}
        self.future_pos_cache = {}
        self.position_value_cache = {}
        self.source_exposure_cache = {}
        self.contest_risk_cache = {}
        self.rough_route_cache = {}
        self.timeline_cache = {}
        self.target_prior = {}
        self.source_order_by_target = {}
        self.source_rank_by_target = {}
        self.stats = defaultdict(int)


class Candidate:
    __slots__ = (
        "kind",
        "source_id",
        "target_id",
        "ships",
        "angle",
        "eta",
        "score",
        "uses_elastic",
        "production_gain",
        "enemy_denial",
        "ship_swing",
        "position_value",
        "tempo_bonus",
        "comet_mobility_bonus",
        "ships_cost",
        "travel_penalty",
        "source_exposure_penalty",
        "failure_risk_penalty",
        "overkill_penalty",
        "actions",
    )

    def __init__(
        self,
        kind,
        source_id,
        target_id,
        ships,
        angle,
        eta,
        *,
        uses_elastic=False,
        production_gain=0.0,
        enemy_denial=0.0,
        ship_swing=0.0,
        position_value=0.0,
        tempo_bonus=0.0,
        comet_mobility_bonus=0.0,
        ships_cost=0.0,
        travel_penalty=0.0,
        source_exposure_penalty=0.0,
        failure_risk_penalty=0.0,
        overkill_penalty=0.0,
        actions=None,
    ):
        self.kind = kind
        self.source_id = source_id
        self.target_id = target_id
        self.ships = int(ships)
        self.angle = float(angle)
        self.eta = float(eta)
        self.uses_elastic = bool(uses_elastic)
        self.production_gain = float(production_gain)
        self.enemy_denial = float(enemy_denial)
        self.ship_swing = float(ship_swing)
        self.position_value = float(position_value)
        self.tempo_bonus = float(tempo_bonus)
        self.comet_mobility_bonus = float(comet_mobility_bonus)
        self.ships_cost = float(ships_cost)
        self.travel_penalty = float(travel_penalty)
        self.source_exposure_penalty = float(source_exposure_penalty)
        self.failure_risk_penalty = float(failure_risk_penalty)
        self.overkill_penalty = float(overkill_penalty)
        self.actions = actions or [(self.source_id, self.angle, self.ships)]
        self.score = _score_candidate(self)

    @property
    def value_per_ship_time(self):
        total_ships = sum(int(a[2]) for a in self.actions)
        return self.score / max(1.0, total_ships + self.eta * 0.5)


def _score_candidate(c):
    gain = (
        WEIGHTS["production_gain"] * c.production_gain
        + WEIGHTS["enemy_denial"] * c.enemy_denial
        + WEIGHTS["ship_swing"] * c.ship_swing
        + WEIGHTS["position_value"] * c.position_value
        + WEIGHTS["tempo_bonus"] * c.tempo_bonus
        + WEIGHTS["comet_mobility_bonus"] * c.comet_mobility_bonus
    )
    cost = (
        WEIGHTS["ships_cost"] * c.ships_cost
        + WEIGHTS["travel_penalty"] * c.travel_penalty
        + WEIGHTS["source_exposure_penalty"] * c.source_exposure_penalty
        + WEIGHTS["failure_risk_penalty"] * c.failure_risk_penalty
        + WEIGHTS["overkill_penalty"] * c.overkill_penalty
    )
    return gain - cost



def _value_horizon(view):
    """Legacy cap used by a few bounded heuristics."""
    remaining = max(0, view.total_turns - view.turn)
    if view.turn < OPENING_WINDOW:
        return min(remaining, VALUE_HORIZON_OPENING)
    if remaining <= ENDGAME_WINDOW:
        return min(remaining, VALUE_HORIZON_LATE)
    return min(remaining, VALUE_HORIZON_MID)


def _active_value_turns(view, eta):
    """Use the safer bleed_02-style bounded value horizon.

    Smooth discounting made early production captures too attractive before
    post-launch source safety was guaranteed.
    """
    return max(0.0, _value_horizon(view) - float(eta))

def _dist(tables, a, b, default=999.0):
    return tables.dist_table.get((a.id, b.id), default)


def _incoming_signature(tables, target_id):
    return tuple(
        sorted((int(math.ceil(a)), int(o), int(s)) for a, o, s in tables.incoming_map.get(target_id, []))
    )


def _cached_plan_send(source, target, ships, world, view, tables):
    key = (source.id, target.id, int(ships), int(source.ships), int(target.owner), int(target.ships))
    cached = tables.send_cache.get(key)
    if cached is not None:
        tables.stats["send_cache_hits"] += 1
        return cached
    tables.stats["send_calls"] += 1
    plan = plan_send(source, target, ships, world, planets=view.planets)
    tables.send_cache[key] = plan
    return plan


def _cached_plan_capture(source, target, world, tables, min_launch=MIN_ATTACK_LAUNCH):
    key = (
        source.id,
        target.id,
        int(min_launch),
        int(source.ships),
        int(target.owner),
        int(target.ships),
        int(target.production),
        _incoming_signature(tables, target.id),
    )
    cached = tables.capture_cache.get(key)
    if cached is not None:
        tables.stats["capture_cache_hits"] += 1
        return cached
    tables.stats["capture_calls"] += 1
    result = plan_capture(source, target, view=world, min_launch=min_launch)
    tables.capture_cache[key] = result
    return result


def _future_position(world, tables, planet, dt):
    key = (planet.id, int(dt))
    if key in tables.future_pos_cache:
        return tables.future_pos_cache[key]
    if planet.id in world.comet_ids:
        pos = world.comet_position(planet.id, dt)
    else:
        pos = world.predict_position(planet, dt)
    tables.future_pos_cache[key] = pos
    return pos


def _ship_bucket(ships):
    ships = max(1, int(ships))
    if ships <= 10:
        return ships
    if ships <= 40:
        return int(math.ceil(ships / 5.0) * 5)
    if ships <= 120:
        return int(math.ceil(ships / 10.0) * 10)
    return int(math.ceil(ships / 25.0) * 25)


def _rough_eta(source, target, ships, tables):
    bucket = _ship_bucket(ships)
    key = (source.id, target.id, bucket)
    cached = tables.rough_route_cache.get(key)
    if cached is not None:
        return cached
    eta = _dist(tables, source, target) / max(1.0, fleet_speed(bucket))
    tables.rough_route_cache[key] = eta
    return eta


def _static_capture_lower_bound(target, eta=0):
    if target.owner == -1:
        return int(target.ships) + 1
    return int(target.ships + target.production * max(0, math.floor(eta))) + 1


def _must_exact_evaluate(kind, view, tables, source, target):
    if kind == "neutral":
        return target.production >= 3 or view.turn < OPENING_WINDOW
    if kind == "enemy_recapture":
        return True
    if kind == "enemy":
        return target.production >= 3 or tables.enemy_outgoing.get(target.id, 0) > target.ships * 0.25
    if kind == "enemy_recapture":
        return True
    if kind.startswith("comet") or kind in ("defense", "hammer"):
        return True
    return False


def _cheap_capture_gate(kind, view, tables, source, target, available):
    rough_eta = _rough_eta(source, target, max(MIN_ATTACK_LAUNCH, available), tables)
    static_need = _static_capture_lower_bound(target, rough_eta)
    if static_need > available:
        tables.stats[f"{kind}_skip_unaffordable"] += 1
        return False
    if _must_exact_evaluate(kind, view, tables, source, target):
        return True

    active_turns = _active_value_turns(view, rough_eta)
    position = _position_value(view, tables, target)
    source_cost = _source_exposure(view, tables, source, static_need, rough_eta) * 0.35
    contest = _contest_risk_for_plan(view, tables, source, target, static_need, rough_eta) if kind == "neutral" else 0.0
    if kind == "neutral":
        upper = target.production * active_turns + position + target.production * 2.0 - static_need - rough_eta * 0.5 - contest - source_cost
    else:
        drained = tables.enemy_outgoing.get(target.id, 0) > target.ships * 0.4
        upper = (
            target.production * active_turns * 2.0
            + target.ships * 0.35
            + position
            + (target.production * 8.0 if drained else 0.0)
            - static_need
            - rough_eta * 0.5
            - source_cost
        )
    if upper <= 0:
        tables.stats[f"{kind}_skip_cheap_bound"] += 1
        return False
    return True


def _planet_importance(view, planet, tables=None):
    remaining = max(0, view.total_turns - view.turn)
    base = planet.production * min(remaining, SAFETY_HORIZON)
    comet_penalty = -10 if planet.id in view.comet_ids else 0
    center_bonus = max(0.0, 18.0 - math.hypot(float(planet.x) - 50.0, float(planet.y) - 50.0) * 0.25)
    enemy_reach_bonus = 0.0
    if tables is not None:
        close_enemies = sum(1 for ep in view.enemy_planets if _dist(tables, ep, planet) < 35)
        enemy_reach_bonus = close_enemies * 4.0
    return max(0.0, base + center_bonus + enemy_reach_bonus + comet_penalty)


def _threat_labels(planet, incoming, view):
    labels = set()
    for arrival, owner, ships in incoming:
        if owner == view.player:
            continue
        if ships >= max(25, planet.ships * 1.5):
            labels.add("hammer")
        if planet.production >= 3 or planet.ships <= 8:
            labels.add("snipe")
        fleet_sources = [
            f for f in view.enemy_fleets
            if int(getattr(f, "ships", 0)) == int(ships)
        ]
        if any(getattr(f, "from_planet_id", -1) in view.comet_ids for f in fleet_sources):
            labels.add("comet_drop")
    if math.hypot(float(planet.x) - 50.0, float(planet.y) - 50.0) < 18:
        labels.add("centerline")
    return sorted(labels)


def _simulate_planet_timeline(planet, incoming, player, horizon):
    owner = planet.owner
    garrison = int(planet.ships)
    by_turn = defaultdict(lambda: defaultdict(int))
    for arrival, fleet_owner, ships in incoming:
        by_turn[int(math.ceil(arrival))][fleet_owner] += int(ships)

    owner_by_turn = {}
    ships_by_turn = {}
    earliest_loss = None
    loss_deficit = 0

    for turn in range(1, horizon + 1):
        if owner != -1:
            garrison += planet.production
        if turn in by_turn:
            previous_owner = owner
            owner, garrison = resolve_arrivals(owner, garrison, by_turn[turn])
            if previous_owner == player and owner != player and earliest_loss is None:
                earliest_loss = turn
                loss_deficit = int(garrison) + 1
        owner_by_turn[turn] = owner
        ships_by_turn[turn] = int(garrison)

    return earliest_loss, loss_deficit, owner_by_turn, ships_by_turn


def _source_loss_after_total_spend(source, total_spent, view, tables, horizon=SOURCE_SAFETY_HORIZON):
    """Return the turn this source would be lost after total_spent ships leave.

    This is the key invariant from the replay analysis: a source that is safe
    with its current garrison may become unsafe after a candidate launch. Non-
    defense moves must not create that flip under already-visible incoming
    pressure.
    """
    incoming = tables.incoming_map.get(source.id, [])
    owner = source.owner
    garrison = max(0, int(source.ships) - int(total_spent))

    by_turn = defaultdict(lambda: defaultdict(int))
    for arrival, fleet_owner, ships in incoming:
        t = int(math.ceil(arrival))
        if 1 <= t <= horizon:
            by_turn[t][fleet_owner] += int(ships)

    for turn in range(1, horizon + 1):
        if owner != -1:
            garrison += source.production
        if turn in by_turn:
            previous_owner = owner
            owner, garrison = resolve_arrivals(owner, garrison, by_turn[turn])
            if previous_owner == view.player and owner != view.player:
                return turn

    return None


def _home_planet(view):
    """Return this player's original home planet if it is known."""
    for p0 in view.initial_planets or []:
        if p0.owner == view.player:
            for cur in view.planets:
                if cur.id == p0.id:
                    return cur
            return p0
    return view.my_planets[0] if view.my_planets else None


def _is_original_home(view, planet):
    for p0 in view.initial_planets or []:
        if p0.id == planet.id and p0.owner == view.player:
            return True
    return False


def _is_core_planet(view, planet):
    return _is_original_home(view, planet) or planet.production >= 3


def _has_cheap_high_prod_near_home(view, tables, max_dist=COMPACT_PRIORITY_HOME_DIST):
    home = _home_planet(view)
    if home is None:
        return False
    return any(
        p.owner == -1
        and p.id not in view.comet_ids
        and p.production >= OPENING_PRIORITY_PROD
        and int(p.ships) <= OPENING_PRIORITY_MAX_NEUTRAL_SHIPS
        and _dist(tables, home, p) <= max_dist
        for p in view.neutral_planets
    )


def _is_compact_contested_opening(view, tables):
    """Minimal detector for the rich-compact/compact-contested opening case."""
    if view.turn >= OPENING_WINDOW:
        return False
    home = _home_planet(view)
    if home is None:
        return False
    enemy_home_dist = min(
        (_dist(tables, home, ep) for ep in view.enemy_planets),
        default=999.0,
    )
    return enemy_home_dist <= COMPACT_CONTESTED_HOME_ENEMY_DIST and _has_cheap_high_prod_near_home(view, tables)



def _board_mode(view, tables):
    """Small board-mode classifier used only for policy modifiers.

    - fortified_contested: low-production home plus cheap prod-5 anchors.
    - tempo_rich: cheap prod-4 local target near home.
    """
    home = _home_planet(view)
    if home is None:
        return BOARD_MODE_DEFAULT
    cheap_prod5 = any(
        p.owner == -1
        and p.id not in view.comet_ids
        and p.production >= FOUNDATION_ANCHOR_MIN_PROD
        and int(p.ships) <= max(FOUNDATION_ANCHOR_MAX_SHIPS, 20)
        and _dist(tables, home, p) <= 45
        for p in view.neutral_planets
    )
    if home.production <= 1 and cheap_prod5:
        return BOARD_MODE_FORTIFIED_CONTESTED
    if _has_cheap_high_prod_near_home(view, tables):
        return BOARD_MODE_TEMPO_RICH
    return BOARD_MODE_DEFAULT


def _is_fortified_contested(view, tables):
    return _board_mode(view, tables) == BOARD_MODE_FORTIFIED_CONTESTED


def _is_tempo_rich(view, tables):
    return _board_mode(view, tables) == BOARD_MODE_TEMPO_RICH


def _hold_turns(view, tables):
    return HOLD_TURNS_FORTIFIED if _is_fortified_contested(view, tables) else HOLD_TURNS_TEMPO


def _required_hold_buffer(view, tables, target, eta=0):
    base = MIN_HOLD_BUFFER_FORTIFIED if _is_fortified_contested(view, tables) else MIN_HOLD_BUFFER_TEMPO
    base = max(base, int(target.production * (2 if _is_fortified_contested(view, tables) else 1.5)))
    if target.production >= 5 and _is_fortified_contested(view, tables) and view.turn > FOUNDATION_ANCHOR_MAX_TURN:
        base = max(base, 10)
    # Hammer-stockpile opponents and nearby hammer sources require a larger hold.
    if _opponent_style(view) == "hammer_stockpile":
        base += 3
    for ep, threatened, h_eta in _enemy_hammer_sources(view, tables):
        if threatened.id == target.id or _dist(tables, ep, target) <= 35:
            base += 3
            break
    return min(28, int(base))


def _is_foundation_anchor(view, tables, source, target, plan, ships_needed):
    if view.turn > FOUNDATION_ANCHOR_MAX_TURN:
        return False
    if target.owner != -1 or target.id in view.comet_ids:
        return False
    if target.production < FOUNDATION_ANCHOR_MIN_PROD:
        return False
    if int(target.ships) > FOUNDATION_ANCHOR_MAX_SHIPS:
        return False
    if plan is None or not plan.ok or ships_needed is None:
        return False
    if plan.eta_turns > FOUNDATION_ANCHOR_MAX_ETA:
        return False
    return _is_fortified_contested(view, tables)


def _fresh_enemy_gain(view, planet, max_age=ENEMY_FRESH_GAIN_AGE):
    turn = _EPISODE.get("enemy_gain_turn", {}).get(planet.id)
    return turn is not None and 0 <= int(view.turn) - int(turn) <= int(max_age)


def _recently_captured_by_me(view, planet, max_age=ANCHOR_CONSOLIDATION_MAX_AGE):
    turn = _EPISODE.get("my_capture_turn", {}).get(planet.id)
    return turn is not None and 0 <= int(view.turn) - int(turn) <= int(max_age)


def _opponent_style(view):
    fleets = list(view.enemy_fleets)
    enemy_planets = list(view.enemy_planets)
    if not fleets and not enemy_planets:
        return "active_skirmisher"
    avg_fleet = sum(int(getattr(f, "ships", 0)) for f in fleets[-12:]) / max(1, min(len(fleets), 12)) if fleets else 0
    max_stack = max((int(p.ships) for p in enemy_planets), default=0)
    if avg_fleet >= 60 or max_stack >= 100:
        return "hammer_stockpile"
    return "active_skirmisher"


def _enemy_hammer_sources(view, tables):
    out = []
    for ep in view.enemy_planets:
        if int(ep.ships) < HAMMER_STACK_MIN:
            continue
        for mp in view.my_planets:
            if mp.production < 3:
                continue
            eta = _rough_eta(ep, mp, max(MIN_ATTACK_LAUNCH, int(ep.ships)), tables)
            if eta <= HAMMER_ETA_TO_HIGH_VALUE:
                projected_garrison = int(mp.ships + mp.production * max(0, math.floor(eta)))
                if int(ep.ships) >= max(HAMMER_STACK_MIN, projected_garrison * HAMMER_RATIO_TO_TARGET):
                    out.append((ep, mp, eta))
                    break
    return out


def _is_counter_hammer_target(view, tables, target):
    return any(ep.id == target.id for ep, _mp, _eta in _enemy_hammer_sources(view, tables))


def _enemy_attack_class(view, tables, source, target):
    if target.owner in (-1, view.player):
        return "enemy"
    recent_loss = _recently_lost(view, target, ENEMY_RECAPTURE_RECENT_LOSS_AGE)
    original_home = _is_original_home(view, target)
    fresh_gain = _fresh_enemy_gain(view, target, ENEMY_FRESH_GAIN_AGE)
    counter_hammer = _is_counter_hammer_target(view, tables, target)
    nearby = _dist(tables, source, target) <= 48
    lowish = int(target.ships) <= ENEMY_RECAPTURE_MAX_GARRISON
    if counter_hammer and nearby and target.production >= 2:
        return "counter_hammer"
    if (recent_loss or original_home) and target.production >= ENEMY_RECAPTURE_MIN_PROD and nearby:
        return "hard_recapture"
    if fresh_gain and target.production >= ENEMY_FRESH_GAIN_MIN_PROD and nearby and int(target.ships) <= ENEMY_FRESH_GAIN_MAX_GARRISON:
        return "fresh_enemy_gain"
    if target.production >= ENEMY_RECAPTURE_MIN_PROD and lowish and nearby:
        return "enemy_opportunistic"
    return "enemy"


def _locked_fraction_for_enemy_class(view, tables, attack_class):
    if attack_class == "counter_hammer":
        return LOCKED_FRACTION_COUNTER_HAMMER
    fortified = _is_fortified_contested(view, tables)
    if attack_class == "hard_recapture":
        return LOCKED_FRACTION_RECAPTURE_HARD_FORTIFIED if fortified else LOCKED_FRACTION_RECAPTURE_HARD_TEMPO
    if attack_class == "fresh_enemy_gain":
        return LOCKED_FRACTION_FRESH_GAIN_FORTIFIED if fortified else LOCKED_FRACTION_FRESH_GAIN_TEMPO
    if attack_class == "enemy_opportunistic":
        return LOCKED_FRACTION_OPPORTUNISTIC_FORTIFIED if fortified else LOCKED_FRACTION_OPPORTUNISTIC_TEMPO
    return 0.0


def _enemy_candidate_kind(attack_class, urgent_punish=False):
    if attack_class in ("hard_recapture", "fresh_enemy_gain", "counter_hammer", "enemy_opportunistic"):
        return attack_class
    return "enemy_punish" if urgent_punish else "enemy"


def _existing_friendly_flip_info(target, view, tables, max_eta):
    horizon = max(1, int(math.ceil(max_eta)) + SATURATION_HORIZON_EXTRA)
    incoming = tables.incoming_map.get(target.id, [])
    _loss, _deficit, owner_by_turn, ships_by_turn = _simulate_planet_timeline(
        target, incoming, view.player, horizon
    )
    first_owned = None
    survivors = 0
    for t in sorted(owner_by_turn):
        if owner_by_turn[t] == view.player:
            first_owned = t
            survivors = int(ships_by_turn.get(t, 0))
            break
    return first_owned, survivors


def _friendly_incoming_already_saturates(target, view, tables, max_eta, required_buffer=None):
    if required_buffer is None:
        required_buffer = max(SATURATION_MIN_BUFFER, int(target.production))
    flip_turn, survivors = _existing_friendly_flip_info(target, view, tables, max_eta)
    return flip_turn is not None and survivors >= required_buffer


def _capture_hold_quality(view, tables, target, planned_arrivals, hold_turns=None, required_buffer=None):
    """Return hold-quality dict for a planned capture.

    planned_arrivals is [(eta, owner, ships), ...]. Existing incoming is included.
    Likely enemy reply pressure is approximated as partial launches from nearby
    enemy planets. This is intentionally soft: callers should usually penalize,
    not reject.
    """
    if not planned_arrivals:
        return {"ok": False, "flips_back": True, "first_owned": None, "min_survivors": 0, "required": required_buffer or 0}
    max_eta = max(float(eta) for eta, _owner, _ships in planned_arrivals)
    if hold_turns is None:
        hold_turns = _hold_turns(view, tables)
    if required_buffer is None:
        required_buffer = _required_hold_buffer(view, tables, target, max_eta)
    horizon = max(1, int(math.ceil(max_eta + hold_turns)))
    incoming = list(tables.incoming_map.get(target.id, []))
    for eta, owner, ships in planned_arrivals:
        incoming.append((eta, owner, int(ships)))
    # Add conservative likely replies from nearby enemy planets.
    for ep in view.enemy_planets:
        if ep.id == target.id:
            continue
        e_eta = _rough_eta(ep, target, max(MIN_ATTACK_LAUNCH, int(ep.ships)), tables)
        if e_eta <= max_eta + hold_turns and int(ep.ships) >= max(15, target.production * 5):
            incoming.append((e_eta, ep.owner, int(max(0, ep.ships * 0.25))))
    owner = target.owner
    garrison = int(target.ships)
    by_turn = defaultdict(lambda: defaultdict(int))
    for arrival, owner_id, ships in incoming:
        t = int(math.ceil(arrival))
        if 1 <= t <= horizon:
            by_turn[t][owner_id] += int(ships)
    first_owned = None
    min_survivors = 10**9
    flips_back = False
    for t in range(1, horizon + 1):
        if owner != -1:
            garrison += target.production
        if t in by_turn:
            owner, garrison = resolve_arrivals(owner, garrison, by_turn[t])
        if owner == view.player:
            if first_owned is None:
                first_owned = t
            min_survivors = min(min_survivors, int(garrison))
        elif first_owned is not None:
            flips_back = True
            break
    if first_owned is None:
        min_survivors = 0
    return {
        "ok": first_owned is not None,
        "flips_back": flips_back,
        "first_owned": first_owned,
        "min_survivors": int(min_survivors if min_survivors != 10**9 else 0),
        "required": int(required_buffer),
    }


def _hold_quality_penalty(view, tables, candidate_kind, target, planned_arrivals):
    quality = _capture_hold_quality(view, tables, target, planned_arrivals)
    if not quality["ok"]:
        tables.stats["hold_penalty_no_flip"] += 1
        return HOLD_FLIP_BACK_PENALTY
    missing = max(0, int(quality["required"]) - int(quality["min_survivors"]))
    penalty = missing * HOLD_MISSING_SHIP_PENALTY
    if quality["flips_back"]:
        # Do not globally reject forced/urgent moves; penalize them heavily.
        if candidate_kind in ("foundation_anchor", "hard_recapture", "counter_hammer"):
            penalty += HOLD_FLIP_BACK_PENALTY
            tables.stats["hold_dangerous_but_forced"] += 1
        elif target.production <= HOLD_HARD_REJECT_LOW_PROD:
            penalty += HOLD_FLIP_BACK_PENALTY * 2.0
        else:
            penalty += HOLD_FLIP_BACK_PENALTY
        tables.stats["hold_penalty_flips_back"] += 1
    if missing > 0:
        tables.stats["hold_penalty_missing_survivors"] += 1
    return penalty

def _is_opening_priority_neutral(view, tables, source, target, plan, ships_needed):
    """Narrow override for cheap prod-4+ local neutrals in contested openings."""
    if view.turn >= OPENING_PRIORITY_MAX_TURN:
        return False
    if target.owner != -1 or target.id in view.comet_ids:
        return False
    if target.production < OPENING_PRIORITY_PROD:
        return False
    if int(target.ships) > OPENING_PRIORITY_MAX_NEUTRAL_SHIPS:
        return False
    if plan is None or not plan.ok or ships_needed is None:
        return False
    if plan.eta_turns > OPENING_PRIORITY_MAX_ETA:
        return False

    enemy_eta = min(
        (
            _rough_eta(ep, target, max(MIN_ATTACK_LAUNCH, int(ep.ships)), tables)
            for ep in view.enemy_planets
        ),
        default=999.0,
    )
    if enemy_eta + OPENING_PRIORITY_MAX_ENEMY_ADVANTAGE < plan.eta_turns:
        return False

    return True


def _update_owner_memory(view):
    """Track planets recently lost, freshly gained by enemy, and captured by us."""
    last = _EPISODE.setdefault("last_owner", {})
    lost = _EPISODE.setdefault("lost_turn", {})
    enemy_gain = _EPISODE.setdefault("enemy_gain_turn", {})
    my_capture = _EPISODE.setdefault("my_capture_turn", {})

    for planet in view.planets:
        previous_owner = last.get(planet.id)
        if previous_owner is None:
            continue
        if previous_owner == view.player and planet.owner not in (-1, view.player):
            lost[planet.id] = int(view.turn)
            enemy_gain[planet.id] = int(view.turn)
        elif previous_owner == -1 and planet.owner not in (-1, view.player):
            enemy_gain[planet.id] = int(view.turn)
        elif previous_owner != view.player and planet.owner == view.player:
            my_capture[planet.id] = int(view.turn)

    for store, age in ((lost, 45), (enemy_gain, 35), (my_capture, 35)):
        for pid, turn in list(store.items()):
            if int(view.turn) - int(turn) > age:
                del store[pid]

    _EPISODE["last_owner"] = {planet.id: planet.owner for planet in view.planets}

def _recently_lost(view, planet, max_age=ENEMY_RECAPTURE_RECENT_LOSS_AGE):
    turn = _EPISODE.get("lost_turn", {}).get(planet.id)
    return turn is not None and 0 <= int(view.turn) - int(turn) <= int(max_age)


def _is_enemy_recapture_suspect(view, tables, source, target):
    """Backward-compatible suspect test used by older call sites."""
    return _enemy_attack_class(view, tables, source, target) in (
        "hard_recapture", "fresh_enemy_gain", "counter_hammer", "enemy_opportunistic"
    )

def _enemy_targets_for_source(view, tables, source):
    """Recall high-value enemy targets without starving recapture windows."""
    enemies = list(view.enemy_planets)
    if not enemies:
        return []

    by_recent_loss = sorted(
        [p for p in enemies if _recently_lost(view, p, 25)],
        key=lambda p: (
            int(view.turn) - int(_EPISODE.get("lost_turn", {}).get(p.id, view.turn)),
            -p.production,
            int(p.ships),
            _dist(tables, source, p),
        ),
    )[:6]

    by_fresh_gain = sorted(
        [p for p in enemies if _fresh_enemy_gain(view, p, ENEMY_FRESH_GAIN_AGE)],
        key=lambda p: (
            int(view.turn) - int(_EPISODE.get("enemy_gain_turn", {}).get(p.id, view.turn)),
            -p.production,
            int(p.ships),
            _dist(tables, source, p),
        ),
    )[:6]

    hammer_ids = {ep.id for ep, _mp, _eta in _enemy_hammer_sources(view, tables)}
    by_hammer = sorted(
        [p for p in enemies if p.id in hammer_ids],
        key=lambda p: (-int(p.ships), _dist(tables, source, p)),
    )[:4]

    by_low_garrison = sorted(
        enemies,
        key=lambda p: (
            int(p.ships),
            -p.production,
            _dist(tables, source, p),
        ),
    )[:6]

    by_recapture_value = sorted(
        enemies,
        key=lambda p: (
            -(p.production * 35.0 - int(p.ships) * 0.7 - _dist(tables, source, p)),
            _dist(tables, source, p),
        ),
    )[:6]

    by_enemy_drain = sorted(
        enemies,
        key=lambda p: (
            -tables.enemy_outgoing.get(p.id, 0),
            int(p.ships),
            _dist(tables, source, p),
        ),
    )[:4]

    by_prior = sorted(
        enemies,
        key=lambda p: (
            -(tables.target_prior.get(p.id, 0.0) - _dist(tables, source, p) * 0.2),
            _dist(tables, source, p),
        ),
    )[:MAX_ENEMY_TARGETS_PER_SOURCE]

    return _unique_planets_by_id(
        by_hammer + by_recent_loss + by_fresh_gain + by_low_garrison + by_recapture_value + by_enemy_drain + by_prior
    )

def _project_safety(world, view, tables):
    result = {}
    for planet in view.my_planets:
        inc = tables.incoming_map.get(planet.id, [])
        loss_turn, deficit, owner_by_turn, ships_by_turn = _simulate_planet_timeline(
            planet, inc, view.player, SAFETY_HORIZON
        )
        defense_need = int(deficit) if loss_turn is not None else 0
        importance = _planet_importance(view, planet, tables)
        defend_roi = importance / max(1, defense_need)

        # Compact/core defense override: do not abandon cheap-to-save home or
        # high-production core planets while the empire is still small. This
        # is scoped so it does not undo the anti-bait defense tuning globally.
        core_planet = _is_core_planet(view, planet)
        early_small_empire = len(view.my_planets) <= 4
        my_total_ships = sum(int(p.ships) for p in view.my_planets)
        too_expensive_core_save = defense_need > max(
            CORE_DEFENSE_MAX_ABSOLUTE,
            int(my_total_ships * CORE_DEFENSE_MAX_FRACTION),
        )
        if loss_turn is not None and core_planet and early_small_empire:
            if too_expensive_core_save:
                abandon_ok = True
                tables.stats["core_defense_too_expensive"] += 1
            else:
                abandon_ok = False
                tables.stats["core_defense_forced"] += 1
        else:
            abandon_ok = loss_turn is not None and defend_roi < DEFENSE_ROI_THRESHOLD

        labels = _threat_labels(planet, inc, view)
        safety = Safety(
            loss_turn,
            deficit,
            defense_need,
            importance,
            defend_roi,
            abandon_ok,
            owner_by_turn,
            ships_by_turn,
            labels,
        )
        result[planet.id] = safety
        tables.timeline_cache[planet.id] = safety
        tables.threat_table[planet.id] = (loss_turn, deficit)
    return result



def _latent_threat_reserve(view, tables, planet):
    """Reserve against enemy reach, not just raw distance.

    The regression replay showed a source could be reachable by a large fleet
    even when it was outside the old distance-only reserve bands.
    """
    reserve = 1

    if planet.production >= 3:
        reserve += 4

    for ep in view.enemy_planets:
        enemy_ships = max(MIN_ATTACK_LAUNCH, int(ep.ships))
        eta = _rough_eta(ep, planet, enemy_ships, tables)

        if eta <= LATENT_THREAT_CLOSE_ETA:
            reserve += int(8 + planet.production * 2 + enemy_ships * 0.15)
        elif eta <= LATENT_THREAT_FAR_ETA:
            reserve += int(4 + planet.production + enemy_ships * 0.08)

    return min(int(planet.ships), int(reserve))

def _build_tables(world, view):
    tables = TurnTables()
    all_planets = view.planets

    tables.incoming_map = incoming_fleets_by_planet(view, context=world)
    world._incoming_cache = tables.incoming_map
    world.incoming_cache = tables.incoming_map

    for i in range(len(all_planets)):
        a = all_planets[i]
        ax, ay = float(a.x), float(a.y)
        for j in range(i + 1, len(all_planets)):
            b = all_planets[j]
            d = math.hypot(ax - float(b.x), ay - float(b.y))
            tables.dist_table[(a.id, b.id)] = d
            tables.dist_table[(b.id, a.id)] = d

    for f in view.enemy_fleets:
        from_pid = getattr(f, "from_planet_id", -1)
        if from_pid >= 0:
            tables.enemy_outgoing[from_pid] = tables.enemy_outgoing.get(from_pid, 0) + int(f.ships)

    tables.safety_map = _project_safety(world, view, tables)

    for target in all_planets:
        owner_bonus = 8.0 if target.owner == -1 else (14.0 if target.owner != view.player else 4.0)
        comet_bonus = 4.0 if target.id in view.comet_ids else 0.0
        center_bonus = max(0.0, 16.0 - math.hypot(float(target.x) - 50.0, float(target.y) - 50.0) * 0.2)
        tables.target_prior[target.id] = target.production * owner_bonus + target.ships * 0.05 + comet_bonus + center_bonus
        tables.source_order_by_target[target.id] = sorted(
            (p.id for p in view.my_planets if p.id != target.id),
            key=lambda pid: tables.dist_table.get((pid, target.id), 999.0),
        )
        tables.source_rank_by_target[target.id] = {
            pid: rank for rank, pid in enumerate(tables.source_order_by_target[target.id])
        }

    for p in view.my_planets:
        ships = int(p.ships)
        safety = tables.safety_map[p.id]
        nearby_enemy = any(_dist(tables, p, ep) < 30 for ep in view.enemy_planets)
        hammer_reserve = 0
        for ep, threatened, eta in _enemy_hammer_sources(view, tables):
            if threatened.id == p.id:
                hammer_reserve = max(hammer_reserve, int(6 + p.production * 2 + int(ep.ships) * 0.10))
        reserve = max(
            1,
            p.production if nearby_enemy else 1,
            _latent_threat_reserve(view, tables, p),
            hammer_reserve,
        )
        # if safety.loss_turn is not None and not safety.abandon_ok:
        #     locked = min(ships, safety.defense_need + reserve)
        # else:
        #     locked = min(ships, reserve)
        # elastic = min(max(0, ships - locked), max(0, p.production * 3))
        # free = max(0, ships - locked - elastic)
        if safety.loss_turn is None:
            # No threat -> no need for elastic buffer
            locked = reserve
            elastic = 0
            free = max(0, ships - locked)
        else:
            # Threat exists -> reserve a buffer proportional to production
            locked = min(ships, safety.defense_need + reserve)
            elastic = min(max(0, ships - locked), p.production * 3)
            free = max(0, ships - locked - elastic)
        tables.surplus_map[p.id] = Surplus(locked, elastic, free)

    tables.cluster_available = sum(s.available for s in tables.surplus_map.values())
    return tables


def _source_exposure(view, tables, source, ships_sent, eta=0):
    key = (source.id, int(ships_sent), int(math.ceil(eta)))
    cached = tables.source_exposure_cache.get(key)
    if cached is not None:
        return cached
    ships_left = max(0, int(source.ships) - int(ships_sent))
    pressure = 0.0
    for ep in view.enemy_planets:
        d = _dist(tables, source, ep)
        if d < 20:
            pressure += 10.0
        elif d < 35:
            pressure += 5.0
    safety = tables.safety_map.get(source.id)
    if safety and safety.loss_turn is not None:
        pressure += max(0.0, 20.0 - safety.loss_turn) * 0.7
    reserve_shortfall = max(0, tables.surplus_map[source.id].locked - ships_left)
    value = pressure + reserve_shortfall * 2.0 + max(0.0, eta - 30.0) * 0.1
    tables.source_exposure_cache[key] = value
    return value


def _position_value(view, tables, target):
    cached = tables.position_value_cache.get(target.id)
    if cached is not None:
        return cached
    center = max(0.0, 20.0 - math.hypot(float(target.x) - 50.0, float(target.y) - 50.0) * 0.25)
    enemy_access = sum(max(0.0, 35.0 - _dist(tables, target, ep)) * 0.08 for ep in view.enemy_planets)
    production_anchor = target.production * 2.0
    comet_adj = 4.0 if target.id in view.comet_ids else 0.0
    value = center + enemy_access + production_anchor + comet_adj
    tables.position_value_cache[target.id] = value
    return value



def _contest_risk_for_plan(view, tables, source, target, ships_sent, my_eta):
    """ETA-and-force contest risk using the actual candidate ships/ETA.

    Using the source's full ship count made larger/faster phantom fleets and
    under-penalized races where the candidate sent fewer ships.
    """
    key = (
        source.id,
        target.id,
        _ship_bucket(ships_sent),
        int(math.ceil(my_eta)),
        int(target.ships),
        int(target.production),
    )
    cached = tables.contest_risk_cache.get(key)
    if cached is not None:
        return cached

    my_need = _static_capture_lower_bound(target, my_eta)
    worst = 0.0

    for ep in view.enemy_planets:
        if ep.id == target.id:
            continue
        enemy_eta = _rough_eta(ep, target, max(MIN_ATTACK_LAUNCH, int(ep.ships)), tables)
        eta_gap = float(my_eta) - float(enemy_eta)

        if eta_gap > 2:
            risk = target.production * min(50.0, _active_value_turns(view, my_eta)) + my_need * 0.8
        elif eta_gap > -2:
            risk = target.production * 20.0 + my_need * 0.4
        else:
            risk = 0.0

        if int(ep.ships) < my_need * 0.5:
            risk *= 0.35
        worst = max(worst, risk)

    tables.contest_risk_cache[key] = worst
    return worst


def _contest_risk(view, tables, source, target):
    eta = _rough_eta(source, target, max(MIN_ATTACK_LAUNCH, int(source.ships)), tables)
    return _contest_risk_for_plan(view, tables, source, target, int(source.ships), eta)

def _future_comet_geometry(world, view, tables, comet, source=None):
    if comet.id not in view.comet_ids:
        return 0.0
    life = world.comet_remaining_life(comet.id)
    if life <= 0:
        return 0.0
    best = 0.0
    checkpoints = sorted({min(life - 1, t) for t in (3, 6, 10, 15, 25) if t < life})
    valuable = sorted(
        view.enemy_planets + [p for p in view.neutral_planets if p.id not in view.comet_ids],
        key=lambda p: (-(p.production * 10 - _dist(tables, comet, p) * 0.2), _dist(tables, comet, p)),
    )[:4]
    current_sources = view.my_planets if source is None else [source]
    for target in valuable:
        best_current = min((_dist(tables, s, target) for s in current_sources), default=_dist(tables, comet, target))
        for dt in checkpoints:
            comet_pos = _future_position(world, tables, comet, dt)
            target_pos = _future_position(world, tables, target, dt)
            if comet_pos is None or target_pos is None:
                continue
            future_d = math.hypot(comet_pos[0] - target_pos[0], comet_pos[1] - target_pos[1])
            gain = max(0.0, best_current - future_d)
            usable_life = max(0, life - dt)
            best = max(best, gain * 0.25 + target.production * 1.5 + usable_life * 0.05)
    return best


def _make_capture_candidate(kind, source, target, ships_needed, plan, view, tables, min_launch=MIN_ATTACK_LAUNCH, **terms):
    if ships_needed < min_launch:
        ships_needed = min_launch
    return Candidate(
        kind,
        source.id,
        target.id,
        ships_needed,
        plan.angle,
        plan.eta_turns,
        ships_cost=ships_needed,
        travel_penalty=plan.eta_turns * 0.5,
        source_exposure_penalty=_source_exposure(view, tables, source, ships_needed, plan.eta_turns),
        **terms,
    )


def _opening_anchor_target(world, view, tables, source, surplus):
    """Return an opening anchor.

    Normal anchors must be affordable soon.
    Close high-production neutrals get a longer wait window because they can
    decide the opening economy race.
    """
    if view.turn >= OPENING_WINDOW or surplus is None:
        return None

    best = None
    prod_per_turn = max(1, int(source.production))

    for target in view.neutral_planets:
        if target.id in view.comet_ids or target.production < OPENING_ANCHOR_PROD:
            continue

        rough_dist = _dist(tables, source, target)

        is_high_prod_anchor = (
            target.production >= HIGH_PROD_ANCHOR_MIN_PROD
            and rough_dist <= HIGH_PROD_ANCHOR_MAX_DIST
        )

        wait_limit = HIGH_PROD_ANCHOR_MAX_WAIT if is_high_prod_anchor else ANCHOR_MAX_WAIT
        future_available = surplus.available + prod_per_turn * wait_limit

        plan, ships_needed = _cached_plan_capture(
            source,
            target,
            world,
            tables,
            min_launch=MIN_ATTACK_LAUNCH,
        )

        if plan is None or not plan.ok or ships_needed is None:
            continue

        if ships_needed <= surplus.available or ships_needed > future_available:
            continue

        wait_turns = max(
            0,
            int(math.ceil((ships_needed - surplus.available) / float(prod_per_turn))),
        )

        if wait_turns > wait_limit:
            continue

        enemy_eta = min(
            (
                _rough_eta(ep, target, max(MIN_ATTACK_LAUNCH, int(ep.ships)), tables)
                for ep in view.enemy_planets
            ),
            default=999.0,
        )

        # Normal anchors should not be enemy-favored.
        # High-prod close anchors are still worth preparing for unless the enemy
        # is dramatically faster.
        enemy_buffer = 5 if is_high_prod_anchor else 2
        if enemy_eta + enemy_buffer < plan.eta_turns + wait_turns:
            tables.stats["anchor_skip_enemy_favored"] += 1
            continue

        score = (
            target.production * (150.0 if is_high_prod_anchor else 100.0)
            - rough_dist * (1.5 if is_high_prod_anchor else 2.0)
            - ships_needed * 0.25
            - wait_turns * (7.0 if is_high_prod_anchor else 12.0)
        )

        if best is None or score > best[0]:
            best = (
                    score,
                    target.id,
                    target.production,
                    ships_needed,
                    wait_turns,
                    plan.eta_turns,
                    is_high_prod_anchor,
                )

    return best


def _unique_planets_by_id(planets):
    seen = set()
    result = []
    for planet in planets:
        if planet.id in seen:
            continue
        seen.add(planet.id)
        result.append(planet)
    return result


def _neutral_targets_for_source(view, tables, source, surplus, is_opening):
    """Recall priority, affordable/ROI, and high-prior neutral targets.

    Rich-compact openings can be lost if a cheap prod-4 target is crowded out
    by heavier anchors. Priority targets are always included first.
    """
    neutrals = [p for p in view.neutral_planets if p.id not in view.comet_ids]
    if not neutrals:
        return []

    target_cap = MAX_NEUTRAL_TARGETS_PER_SOURCE_OPENING if is_opening else MAX_NEUTRAL_TARGETS_PER_SOURCE_MID
    eval_ships = max(MIN_ATTACK_LAUNCH, int(max(1, surplus.available)))

    def eta(p):
        return _rough_eta(source, p, eval_ships, tables)

    def need(p):
        return _static_capture_lower_bound(p, eta(p))

    priority_targets = sorted(
        (
            p for p in neutrals
            if is_opening
            and p.production >= OPENING_PRIORITY_PROD
            and int(p.ships) <= OPENING_PRIORITY_MAX_NEUTRAL_SHIPS
        ),
        key=lambda p: (_dist(tables, source, p), -p.production, int(p.ships)),
    )

    by_prior = sorted(
        neutrals,
        key=lambda p: (
            -(tables.target_prior.get(p.id, 0.0) - _dist(tables, source, p) * 0.15),
            _dist(tables, source, p),
        ),
    )[:target_cap]

    by_affordable = sorted(
        neutrals,
        key=lambda p: (
            need(p) / max(1.0, float(p.production)),
            need(p),
            _dist(tables, source, p),
            -p.production,
        ),
    )[:6]

    by_roi = sorted(
        neutrals,
        key=lambda p: -p.production / max(1.0, need(p) + eta(p) * 0.5),
    )[:6]

    return _unique_planets_by_id(priority_targets + by_prior + by_affordable + by_roi)


def _gen_neutral(world, view, tables):
    candidates = []
    is_opening = view.turn < OPENING_WINDOW

    for source in view.my_planets:
        s = tables.surplus_map.get(source.id)
        if s is None:
            continue
        if s.available < MIN_ATTACK_LAUNCH and int(source.ships) < MIN_ATTACK_LAUNCH:
            continue

        anchor = _opening_anchor_target(world, view, tables, source, s)
        targets = _neutral_targets_for_source(view, tables, source, s, is_opening)
        source_candidates = []

        for target in targets:
            plan, ships_needed = _cached_plan_capture(
                source,
                target,
                world,
                tables,
                min_launch=MIN_ATTACK_LAUNCH,
            )

            priority_neutral = _is_opening_priority_neutral(
                view, tables, source, target, plan, ships_needed,
            )
            foundation_anchor = _is_foundation_anchor(view, tables, source, target, plan, ships_needed)

            anchor_match = (
                anchor is not None
                and target.id == anchor[1]
                and len(anchor) >= 7
                and anchor[6]
            )

            effective_available = s.available
            if (anchor_match or priority_neutral or foundation_anchor) and view.turn < OPENING_WINDOW:
                effective_available = min(int(source.ships), s.available + s.locked)

            if not _cheap_capture_gate("neutral", view, tables, source, target, effective_available):
                continue

            if plan is None or not plan.ok or ships_needed is None or ships_needed > effective_available:
                if priority_neutral:
                    tables.stats["priority_neutral_budget_locked"] += 1
                if foundation_anchor:
                    tables.stats["foundation_anchor_budget_blocked"] += 1
                continue

            # Target reservation as discipline, not passivity: skip only when
            # existing friendly incoming already flips with enough buffer.
            required_buffer = _required_hold_buffer(view, tables, target, plan.eta_turns)
            if _friendly_incoming_already_saturates(target, view, tables, plan.eta_turns, required_buffer):
                tables.stats["skip_target_already_saturated"] += 1
                continue

            active_turns = _active_value_turns(view, plan.eta_turns)
            network = _position_value(view, tables, target)
            contest = _contest_risk_for_plan(view, tables, source, target, ships_needed, plan.eta_turns)
            source_drain = _source_exposure(view, tables, source, ships_needed, plan.eta_turns) * 0.35
            roi = target.production / max(1.0, ships_needed + plan.eta_turns * 0.5)
            tempo = (roi * 32.0 + target.production * 1.8) if is_opening else target.production
            kind = "neutral"
            if priority_neutral:
                tempo += OPENING_PRIORITY_BONUS
                kind = "opening_priority_neutral"
                tables.stats["priority_neutral_generated"] += 1
            if foundation_anchor:
                tempo += FOUNDATION_ANCHOR_BONUS
                kind = "foundation_anchor"
                tables.stats["foundation_anchor_generated"] += 1

            hold_penalty = 0.0
            if target.production >= 3:
                # Opening foundation anchors get a softer hold standard so Seed 3
                # does not starve before its first prod-5 capture.
                hold_penalty = _hold_quality_penalty(
                    view, tables, kind, target, [(plan.eta_turns, view.player, ships_needed)]
                )
                if foundation_anchor:
                    hold_penalty *= 0.35
                elif priority_neutral and view.turn < OPENING_PRIORITY_MAX_TURN:
                    hold_penalty *= 0.55

            low_prod_penalty = 0.0
            if _is_fortified_contested(view, tables) and target.production <= 1:
                low_prod_penalty = LOW_PROD_CAPTURE_PENALTY_FORTIFIED
                tables.stats["low_prod_capture_penalty"] += 1

            c = _make_capture_candidate(
                kind,
                source,
                target,
                ships_needed,
                plan,
                view,
                tables,
                uses_elastic=True,
                production_gain=target.production * active_turns,
                position_value=network,
                tempo_bonus=tempo,
                failure_risk_penalty=contest + source_drain + hold_penalty + low_prod_penalty,
                overkill_penalty=max(0, ships_needed - (target.ships + 1)) * 0.15,
            )

            source_candidates.append(c)

        if anchor is not None and source_candidates:
            anchor_score, anchor_id, anchor_prod, anchor_need, wait_turns, _eta, is_high_prod_anchor = anchor

            filtered = []
            best_now = max(sc.score for sc in source_candidates)
            compact_priority = _is_compact_contested_opening(view, tables)
            anchor_margin = 1.60 if compact_priority else ANCHOR_MARGIN

            for c in source_candidates:
                target = next((p for p in view.neutral_planets if p.id == c.target_id), None)

                if target is None:
                    filtered.append(c)
                    continue

                if c.kind in ("opening_priority_neutral", "foundation_anchor"):
                    if c.target_id != anchor_id:
                        tables.stats["anchor_suppressed_priority_prevented"] += 1
                    filtered.append(c)
                    continue

                if (
                    is_high_prod_anchor
                    and c.target_id != anchor_id
                    and target.production < anchor_prod
                    and wait_turns <= HIGH_PROD_ANCHOR_MAX_WAIT
                ):
                    tables.stats["neutral_hard_anchor_reserved"] += 1
                    continue

                if (
                    c.target_id != anchor_id
                    and target.production < anchor_prod
                    and anchor_score > max(best_now, c.score) * anchor_margin
                ):
                    tables.stats["neutral_soft_anchor_reserved"] += 1
                    continue

                filtered.append(c)

            source_candidates = filtered

        candidates.extend(source_candidates)
        tables.stats["candidates_neutral"] += len(source_candidates)

    return candidates

def _gen_enemy(world, view, tables):
    """Generate enemy attacks with class-specific reserve access.

    03g keeps 03d's throughput, but splits locked-reserve privilege by tactical
    purpose so generic attacks do not consume the same budget as hard recapture
    or counter-hammer moves.
    """
    candidates = []
    for source in view.my_planets:
        s = tables.surplus_map.get(source.id)
        if s is None or int(source.ships) < MIN_ATTACK_LAUNCH:
            continue

        source_candidates = []
        best_punish = None
        for target in _enemy_targets_for_source(view, tables, source):
            attack_class = _enemy_attack_class(view, tables, source, target)
            locked_fraction = _locked_fraction_for_enemy_class(view, tables, attack_class)
            suspect = attack_class in ("hard_recapture", "fresh_enemy_gain", "counter_hammer", "enemy_opportunistic")
            if suspect:
                tables.stats[f"{attack_class}_suspect"] += 1

            effective_available = min(
                int(source.ships),
                s.available + int(s.locked * locked_fraction),
            )
            if suspect and locked_fraction > 0:
                tables.stats["enemy_recapture_gate_with_locked"] += 1

            if effective_available < MIN_ATTACK_LAUNCH:
                continue

            gate_kind = "enemy_recapture" if suspect else "enemy"
            if not _cheap_capture_gate(gate_kind, view, tables, source, target, effective_available):
                # Urgent classes get one exact attempt; generic/opportunistic targets do not.
                if attack_class not in ("hard_recapture", "fresh_enemy_gain", "counter_hammer"):
                    continue

            plan, ships_needed = _cached_plan_capture(
                source,
                target,
                world,
                tables,
                min_launch=MIN_ATTACK_LAUNCH,
            )
            if plan is None or not plan.ok or ships_needed is None:
                continue
            if suspect and plan.eta_turns > ENEMY_RECAPTURE_MAX_ETA:
                continue
            if attack_class == "counter_hammer" and plan.eta_turns > COUNTER_HAMMER_MAX_ETA:
                continue
            if ships_needed > effective_available:
                if suspect:
                    tables.stats["enemy_recapture_budget_blocked"] += 1
                continue

            active_turns = _active_value_turns(view, plan.eta_turns)
            outgoing = tables.enemy_outgoing.get(target.id, 0)
            drained = outgoing > target.ships * 0.4
            urgent_punish = outgoing > target.ships * 0.35

            retaliation = sum(
                8.0 if _dist(tables, ep, target) < 25 else 3.0
                for ep in view.enemy_planets
                if ep.id != target.id and _dist(tables, ep, target) < 40
            )
            position = _position_value(view, tables, target)
            collapse = target.production * (12.0 if urgent_punish else 8.0) if drained or urgent_punish else 0.0
            bonus = 0.0
            if attack_class == "hard_recapture":
                bonus = ENEMY_RECAPTURE_BONUS
            elif attack_class == "fresh_enemy_gain":
                bonus = ENEMY_FRESH_GAIN_BONUS
            elif attack_class == "counter_hammer":
                bonus = COUNTER_HAMMER_BONUS
            elif attack_class == "enemy_opportunistic":
                bonus = ENEMY_RECAPTURE_BONUS * 0.35

            kind = _enemy_candidate_kind(attack_class, urgent_punish)
            hold_penalty = 0.0
            if target.production >= 3 or kind in ("hard_recapture", "fresh_enemy_gain", "counter_hammer"):
                hold_penalty = _hold_quality_penalty(
                    view, tables, kind, target, [(plan.eta_turns, view.player, ships_needed)]
                )
                if kind in ("hard_recapture", "counter_hammer"):
                    hold_penalty *= 0.75

            c = _make_capture_candidate(
                kind,
                source,
                target,
                ships_needed,
                plan,
                view,
                tables,
                uses_elastic=True,
                production_gain=target.production * active_turns,
                enemy_denial=target.production * active_turns,
                ship_swing=target.ships * (0.5 if suspect else (0.45 if urgent_punish else 0.35)),
                position_value=position * (1.25 if suspect else 1.0),
                tempo_bonus=collapse + bonus,
                failure_risk_penalty=retaliation + hold_penalty,
                overkill_penalty=max(0, ships_needed - (target.ships + target.production * plan.eta_turns + 1)) * 0.1,
            )
            source_candidates.append(c)
            if suspect:
                tables.stats["enemy_recapture_generated"] += 1
                tables.stats[f"{attack_class}_generated"] += 1
            if urgent_punish and c.score > 0:
                best_punish = c if best_punish is None or c.score > best_punish.score else best_punish

        if best_punish is not None:
            for c in source_candidates:
                if c.kind in ("hard_recapture", "fresh_enemy_gain", "counter_hammer", "enemy_opportunistic") or c is best_punish or c.score >= best_punish.score * PUNISH_MARGIN:
                    candidates.append(c)
                else:
                    tables.stats["enemy_punish_reserved_source"] += 1
        else:
            candidates.extend(source_candidates)
        tables.stats["candidates_enemy"] += len(source_candidates)
    return candidates

def _gen_recapture_bundle(world, view, tables):
    """Generate narrow urgent bundles using safe pooled budget.

    This is not broad group attack. It is for hard recapture, fresh enemy gain,
    and counter-hammer only, with soft hold-quality penalties.
    """
    candidates = []

    urgent_targets = []
    for p in view.enemy_planets:
        if p.production < ENEMY_RECAPTURE_MIN_PROD:
            continue
        # Use a pseudo-source-independent urgency test.
        recent = _recently_lost(view, p, RECAPTURE_BUNDLE_MAX_AGE)
        fresh = _fresh_enemy_gain(view, p, ENEMY_FRESH_GAIN_AGE) and p.production >= ENEMY_FRESH_GAIN_MIN_PROD
        hammer = _is_counter_hammer_target(view, tables, p)
        opportunistic_prod4 = p.production >= 4 and int(p.ships) <= FORTIFIED_OPPORTUNISTIC_MAX_GARRISON
        if recent or _is_original_home(view, p) or fresh or hammer or opportunistic_prod4:
            urgent_targets.append(p)

    for target in urgent_targets:
        source_plans = []
        for source in view.my_planets:
            s = tables.surplus_map.get(source.id)
            if s is None or int(source.ships) < MIN_ATTACK_LAUNCH:
                continue
            attack_class = _enemy_attack_class(view, tables, source, target)
            if attack_class == "enemy":
                continue
            locked_fraction = _locked_fraction_for_enemy_class(view, tables, attack_class)
            potential = min(int(source.ships), s.available + int(s.locked * locked_fraction))
            if potential < MIN_ATTACK_LAUNCH:
                continue
            rough_eta = _rough_eta(source, target, potential, tables)
            if rough_eta > RECAPTURE_BUNDLE_MAX_ETA:
                continue
            source_plans.append((rough_eta, source, potential, attack_class))

        source_plans.sort(key=lambda item: item[0])
        max_sources = 3 if any(cls in ("hard_recapture", "fresh_enemy_gain", "counter_hammer") for *_x, cls in source_plans) else 2
        if len(source_plans) < 2:
            continue

        # Try 2-source first, then 3-source for urgent targets.
        from itertools import combinations
        for k in (2, 3):
            if k > max_sources or len(source_plans) < k:
                continue
            for bundle in combinations(source_plans[:5], k):
                etas = [b[0] for b in bundle]
                if max(int(math.ceil(e)) for e in etas) - min(int(math.ceil(e)) for e in etas) > RECAPTURE_BUNDLE_MAX_ARRIVAL_SPREAD:
                    continue
                latest_eta = max(etas)
                need = _static_capture_lower_bound(target, latest_eta) + RECAPTURE_BUNDLE_NEED_MARGIN
                # Soft hold discipline: add part of required buffer, but do not
                # starve urgent bundles completely.
                need += int(_required_hold_buffer(view, tables, target, latest_eta) * 0.35)
                total_avail = sum(b[2] for b in bundle)
                if total_avail < need:
                    continue

                actions = []
                planned = []
                remaining = int(need)
                for idx, (_eta, source, avail, _cls) in enumerate(bundle):
                    slots_left = len(bundle) - idx
                    ships = min(avail, max(MIN_ATTACK_LAUNCH, int(math.ceil(remaining / max(1, slots_left)))))
                    if idx == len(bundle) - 1:
                        ships = min(avail, max(MIN_ATTACK_LAUNCH, remaining))
                    plan = _cached_plan_send(source, target, ships, world, view, tables)
                    if not plan.ok:
                        actions = []
                        break
                    actions.append((source.id, plan.angle, ships))
                    planned.append((plan.eta_turns, view.player, ships))
                    remaining -= ships
                if not actions or sum(a[2] for a in actions) < need:
                    continue
                if max(int(math.ceil(p[0])) for p in planned) - min(int(math.ceil(p[0])) for p in planned) > RECAPTURE_BUNDLE_MAX_ARRIVAL_SPREAD:
                    continue

                quality = _capture_hold_quality(view, tables, target, planned)
                hold_penalty = 0.0
                if not quality["ok"]:
                    hold_penalty += HOLD_FLIP_BACK_PENALTY
                    tables.stats["bundle_hold_no_flip_penalty"] += 1
                else:
                    missing = max(0, quality["required"] - quality["min_survivors"])
                    hold_penalty += missing * HOLD_MISSING_SHIP_PENALTY
                    if quality["flips_back"]:
                        hold_penalty += HOLD_FLIP_BACK_PENALTY
                    if missing > 0:
                        tables.stats["bundle_hold_missing_penalty"] += 1

                latest_eta = max(p[0] for p in planned)
                active_turns = _active_value_turns(view, latest_eta)
                total_sent = sum(a[2] for a in actions)
                main_class = "hard_recapture" if _recently_lost(view, target, RECAPTURE_BUNDLE_MAX_AGE) or _is_original_home(view, target) else ("counter_hammer" if _is_counter_hammer_target(view, tables, target) else "fresh_enemy_gain")
                candidate = Candidate(
                    main_class,
                    actions[0][0],
                    target.id,
                    total_sent,
                    actions[0][1],
                    latest_eta,
                    uses_elastic=True,
                    actions=actions,
                    production_gain=target.production * active_turns,
                    enemy_denial=target.production * active_turns,
                    ship_swing=target.ships * 0.45,
                    position_value=_position_value(view, tables, target) * 1.25,
                    tempo_bonus=ENEMY_RECAPTURE_BONUS if main_class == "hard_recapture" else (COUNTER_HAMMER_BONUS if main_class == "counter_hammer" else ENEMY_FRESH_GAIN_BONUS),
                    ships_cost=total_sent,
                    travel_penalty=latest_eta * 0.5,
                    failure_risk_penalty=hold_penalty,
                )
                candidates.append(candidate)
                tables.stats["cluster_bundle_generated"] += 1
                tables.stats["recapture_bundle_generated"] += 1

    return candidates

def _defense_value_cap(view, tables, target, safety):
    active = max(0.0, _active_value_turns(view, safety.loss_turn))
    raw = target.production * active
    strategic = _position_value(view, tables, target) * 2.0
    return raw + strategic


def _build_grouped_defense_candidate(world, view, tables, target, safety, emergency=False):
    if safety is None or safety.loss_turn is None or safety.abandon_ok:
        return None

    needed = int(safety.defense_need)
    if needed <= 0:
        return None

    defense_cap = _defense_value_cap(view, tables, target, safety)
    if needed > defense_cap * 0.35:
        tables.stats["defense_skip_cap"] += 1
        return None

    source_plans = []
    for source in view.my_planets:
        if source.id == target.id:
            continue
        s = tables.surplus_map.get(source.id)
        if s is None:
            continue
        available = s.available
        if available < MIN_DEFENSE_LAUNCH:
            continue
        rough_eta = _rough_eta(source, target, min(available, needed), tables)
        exposure = _source_exposure(view, tables, source, min(available, needed), rough_eta)
        source_plans.append((rough_eta + exposure * 0.05, source, int(available)))

    source_plans.sort(key=lambda item: item[0])
    actions = []
    total_sent = 0
    total_exposure = 0.0
    latest_eta = 0.0
    for _rank, source, available in source_plans:
        remaining = needed - total_sent
        if remaining <= 0:
            break
        ships = min(available, remaining)
        if ships < MIN_DEFENSE_LAUNCH and remaining > 0:
            ships = min(available, MIN_DEFENSE_LAUNCH)
        if ships <= 0:
            continue
        replanned = _cached_plan_send(source, target, ships, world, view, tables)
        if not replanned.ok or replanned.eta_turns > safety.loss_turn:
            continue
        actions.append((source.id, replanned.angle, ships))
        total_sent += ships
        total_exposure += _source_exposure(view, tables, source, ships, replanned.eta_turns)
        latest_eta = max(latest_eta, replanned.eta_turns)

    if total_sent < needed:
        return None

    return Candidate(
        "immediate_defense" if emergency else "defense",
        actions[0][0],
        target.id,
        total_sent,
        actions[0][1],
        latest_eta,
        uses_elastic=True,
        actions=actions,
        production_gain=target.production * max(0.0, _active_value_turns(view, safety.loss_turn)) * DEFENSE_PROD_MULT,
        position_value=safety.importance * DEFENSE_IMPORTANCE_MULT,
        tempo_bonus=max(0.0, SAFETY_HORIZON - safety.loss_turn) * DEFENSE_TEMPO_MULT,
        ships_cost=total_sent,
        travel_penalty=latest_eta * 0.3,
        source_exposure_penalty=total_exposure,
    )


def _gen_defense(world, view, tables, exclude=None):
    exclude = exclude or set()
    candidates = []
    for target in view.my_planets:
        if target.id in exclude:
            tables.stats["defense_skip_duplicate_emergency"] += 1
            continue
        safety = tables.safety_map.get(target.id)
        c = _build_grouped_defense_candidate(world, view, tables, target, safety, emergency=False)
        if c is not None:
            candidates.append(c)
    return candidates


def _gen_anchor_consolidation(world, view, tables):
    """Specific reinforcement for thin high-production anchors.

    This is not generic staging. It only reinforces newly captured prod-4/5
    planets whose projected hold buffer is low.
    """
    candidates = []
    for target in view.my_planets:
        if target.production < ANCHOR_CONSOLIDATION_MIN_PROD:
            continue
        if not _recently_captured_by_me(view, target, ANCHOR_CONSOLIDATION_MAX_AGE):
            continue
        required = _required_hold_buffer(view, tables, target, 0)
        if int(target.ships) >= required:
            continue
        need = required - int(target.ships)
        sources = sorted(
            (p for p in view.my_planets if p.id != target.id),
            key=lambda p: _dist(tables, p, target),
        )[:4]
        for source in sources:
            s = tables.surplus_map.get(source.id)
            if s is None or s.available < MIN_STAGING_LAUNCH:
                continue
            ships = min(s.available, max(MIN_STAGING_LAUNCH, need))
            plan = _cached_plan_send(source, target, ships, world, view, tables)
            if not plan.ok or plan.eta_turns > ANCHOR_CONSOLIDATION_MAX_ETA:
                continue
            candidates.append(
                Candidate(
                    "anchor_consolidation",
                    source.id,
                    target.id,
                    ships,
                    plan.angle,
                    plan.eta_turns,
                    uses_elastic=True,
                    position_value=_position_value(view, tables, target) * 0.8,
                    tempo_bonus=ANCHOR_CONSOLIDATION_BONUS + target.production * 3.0,
                    ships_cost=ships * 0.08,
                    travel_penalty=plan.eta_turns * 0.35,
                    source_exposure_penalty=_source_exposure(view, tables, source, ships, plan.eta_turns) * 0.5,
                )
            )
            tables.stats["anchor_consolidation_generated"] += 1
            break
    return candidates

def _classify_staging_hubs(view, tables):
    hubs = []
    for p in view.my_planets:
        if p.production < 2 and p.ships < 20:
            continue
        clean_enemy_shots = sum(1 for ep in view.enemy_planets if _dist(tables, p, ep) < 50)
        support = sum(1 for mp in view.my_planets if mp.id != p.id and _dist(tables, p, mp) < 35)
        exposure = sum(1 for ep in view.enemy_planets if _dist(tables, p, ep) < 20)
        if clean_enemy_shots and support >= exposure:
            hubs.append(p)
    return hubs


def _hammer_threshold(tables):
    if tables.cluster_available < HAMMER_ABSOLUTE_FLOOR:
        return max(MIN_STAGING_LAUNCH, int(tables.cluster_available * HAMMER_CLUSTER_FRACTION))
    return max(HAMMER_ABSOLUTE_FLOOR, int(tables.cluster_available * HAMMER_CLUSTER_FRACTION))


def _compute_best_direct_values(candidates, tables):
    best = {}
    for c in candidates:
        if c.kind in ("neutral", "enemy", "enemy_punish", "defense", "comet_capture"):
            best[c.source_id] = max(best.get(c.source_id, float("-inf")), c.score)
    tables.best_direct_by_source = best



def _best_attack_from_hub_after_load(world, view, tables, hub, added_ships, eta_to_hub):
    projected_ships = int(hub.ships + added_ships + hub.production * max(0.0, eta_to_hub))
    if projected_ships < MIN_ATTACK_LAUNCH:
        return 0.0

    best = 0.0
    for target in view.enemy_planets:
        rough_eta = _rough_eta(hub, target, projected_ships, tables)
        active = _active_value_turns(view, eta_to_hub + rough_eta)
        swing = (
            target.production * active * 1.8
            + target.ships * 0.5
            + _position_value(view, tables, target)
        )
        cost = projected_ships * 0.25 + rough_eta * 0.5
        best = max(best, swing - cost)
    return best


def _gen_staging(world, view, tables):
    candidates = []
    if not ENABLE_STAGING_TRANSFERS:
        return candidates
    if view.turn < OPENING_WINDOW:
        return candidates
    hubs = _classify_staging_hubs(view, tables)
    threshold = _hammer_threshold(tables)

    for source in view.my_planets:
        s = tables.surplus_map.get(source.id)
        if s is None or s.free < STAGING_SURPLUS_THRESHOLD:
            continue
        for hub in hubs:
            if hub.id == source.id or _dist(tables, source, hub) > 45:
                continue
            ships = s.free
            plan = _cached_plan_send(source, hub, ships, world, view, tables)
            if not plan.ok:
                continue

            enabled = _best_attack_from_hub_after_load(world, view, tables, hub, ships, plan.eta_turns)
            future_hammer = STAGING_ENABLED_ATTACK_MULT * enabled
            direct = tables.best_direct_by_source.get(source.id, 0.0)
            staging_cost = plan.eta_turns * 0.8 + _source_exposure(view, tables, source, ships, plan.eta_turns) * 0.5
            if future_hammer <= max(0.0, direct * 0.75) or future_hammer <= staging_cost:
                continue

            candidates.append(
                Candidate(
                    "staging",
                    source.id,
                    hub.id,
                    ships,
                    plan.angle,
                    plan.eta_turns,
                    uses_elastic=True,
                    position_value=future_hammer,
                    tempo_bonus=hub.production * 2.0,
                    ships_cost=ships * STAGING_SHIP_OPPORTUNITY_COST,
                    travel_penalty=plan.eta_turns * 0.8,
                    source_exposure_penalty=_source_exposure(view, tables, source, ships, plan.eta_turns) * 0.5,
                )
            )
            tables.stats["candidates_staging"] += 1

    for hub in hubs:
        s = tables.surplus_map.get(hub.id)
        if s is None or s.available < threshold or hub.ships < threshold:
            continue
        for target in view.enemy_planets:
            plan, ships_needed = _cached_plan_capture(hub, target, world, tables, min_launch=threshold)
            if plan is None or not plan.ok or ships_needed is None or ships_needed > s.available:
                continue
            active_turns = _active_value_turns(view, plan.eta_turns)
            candidates.append(
                _make_capture_candidate(
                    "hammer",
                    hub,
                    target,
                    ships_needed,
                    plan,
                    view,
                    tables,
                    uses_elastic=True,
                    production_gain=target.production * active_turns,
                    enemy_denial=target.production * active_turns,
                    ship_swing=target.ships * 0.5,
                    position_value=_position_value(view, tables, target) * 1.5,
                    tempo_bonus=target.production * 5.0,
                )
            )
            tables.stats["candidates_hammer"] += 1
    return candidates


def _gen_group_attack(world, view, tables):
    """Crude 2-3 source enemy capture bundle for midgame mass concentration."""
    candidates = []
    if view.turn < OPENING_WINDOW:
        return candidates

    for target in view.enemy_planets:
        source_rows = []
        for source in view.my_planets:
            s = tables.surplus_map.get(source.id)
            if s is None or s.available < MIN_ATTACK_LAUNCH:
                continue
            eta = _rough_eta(source, target, s.available, tables)
            if eta > GROUP_ATTACK_MAX_ETA:
                continue
            exposure = _source_exposure(view, tables, source, s.available, eta)
            source_rows.append((eta + exposure * 0.03, eta, source, int(s.available)))

        source_rows.sort(key=lambda row: row[0])
        for k in range(2, min(GROUP_ATTACK_MAX_SOURCES, len(source_rows)) + 1):
            bundle = source_rows[:k]
            latest_eta = max(row[1] for row in bundle)
            total_available = sum(row[3] for row in bundle)
            need = _static_capture_lower_bound(target, latest_eta)
            if total_available < need:
                continue

            actions = []
            total_sent = 0
            total_exposure = 0.0
            desired_total = int(math.ceil(need * 1.10))
            for idx, (_rank, eta, source, available) in enumerate(bundle):
                remaining = desired_total - total_sent
                sources_left = len(bundle) - idx
                if remaining <= 0:
                    break
                # Spread the bundle so this remains a genuine multi-source attack.
                ships = min(available, max(MIN_ATTACK_LAUNCH, int(math.ceil(remaining / max(1, sources_left)))))
                if ships <= 0:
                    continue
                plan = _cached_plan_send(source, target, ships, world, view, tables)
                if not plan.ok:
                    actions = []
                    break
                actions.append((source.id, plan.angle, ships))
                total_sent += ships
                total_exposure += _source_exposure(view, tables, source, ships, plan.eta_turns)

            if len(actions) < 2 or total_sent < need:
                continue

            active = _active_value_turns(view, latest_eta)
            contest = max(_contest_risk(view, tables, row[2], target) for row in bundle)
            c = Candidate(
                "group_attack",
                actions[0][0],
                target.id,
                total_sent,
                actions[0][1],
                latest_eta,
                uses_elastic=True,
                actions=actions,
                production_gain=target.production * active,
                enemy_denial=target.production * active,
                ship_swing=target.ships * 0.55,
                position_value=_position_value(view, tables, target) * 1.5,
                tempo_bonus=target.production * 8.0,
                ships_cost=total_sent,
                travel_penalty=latest_eta * 0.5,
                source_exposure_penalty=total_exposure,
                failure_risk_penalty=contest,
            )
            if c.score > 0:
                candidates.append(c)
                tables.stats["candidates_group_attack"] += 1
            break

    return candidates

def _gen_comet(world, view, tables):
    candidates = []
    player = view.player

    for comet in view.planets:
        if comet.id not in view.comet_ids:
            continue
        life = world.comet_remaining_life(comet.id)
        if life < 9:
            continue

        if comet.owner == -1:
            sources = sorted(
                view.my_planets,
                key=lambda p: tables.source_rank_by_target.get(comet.id, {}).get(p.id, 999),
            )
            for source in sources:
                s = tables.surplus_map.get(source.id)
                if s is None or s.available < MIN_ATTACK_LAUNCH:
                    continue
                plan, ships_needed = _cached_plan_capture(source, comet, world, tables, min_launch=MIN_ATTACK_LAUNCH)
                if plan is None or not plan.ok or ships_needed is None or ships_needed > s.available:
                    continue
                use_window = max(0, life - plan.eta_turns)
                if use_window < 10:
                    continue
                geometry = _future_comet_geometry(world, view, tables, comet, source)
                candidates.append(
                    _make_capture_candidate(
                        "comet_capture",
                        source,
                        comet,
                        ships_needed,
                        plan,
                        view,
                        tables,
                        production_gain=comet.production * use_window * 0.35,
                        comet_mobility_bonus=use_window * 0.4 + geometry,
                        failure_risk_penalty=max(0.0, 12.0 - use_window),
                    )
                )

        elif comet.owner == player:
            geometry = _future_comet_geometry(world, view, tables, comet)
            if geometry <= 5:
                continue
            sources = sorted(
                (p for p in view.my_planets if p.id != comet.id),
                key=lambda p: tables.source_rank_by_target.get(comet.id, {}).get(p.id, 999),
            )
            for source in sources:
                s = tables.surplus_map.get(source.id)
                if s is None or s.free < MIN_ATTACK_LAUNCH:
                    continue
                ships = min(s.free, max(MIN_ATTACK_LAUNCH, int(s.free * 0.5)))
                plan = _cached_plan_send(source, comet, ships, world, view, tables)
                if not plan.ok or plan.eta_turns + COMET_EVAC_THRESHOLD + 2 >= life:
                    continue
                candidates.append(
                    Candidate(
                        "comet_load",
                        source.id,
                        comet.id,
                        ships,
                        plan.angle,
                        plan.eta_turns,
                        uses_elastic=True,
                        comet_mobility_bonus=geometry,
                        tempo_bonus=life * 0.2,
                        ships_cost=ships * 0.25,
                        travel_penalty=plan.eta_turns * 0.5,
                        source_exposure_penalty=_source_exposure(view, tables, source, ships, plan.eta_turns),
                    )
                )
    return candidates


def _simulate_arrival_owner(target, owner, ships, eta, incoming, player):
    eta_int = int(math.ceil(eta))
    planet_owner = target.owner
    garrison = int(target.ships)
    by_turn = defaultdict(lambda: defaultdict(int))
    for arrival, fleet_owner, count in incoming:
        turn = int(math.ceil(arrival))
        if 1 <= turn <= eta_int:
            by_turn[turn][fleet_owner] += int(count)
    by_turn[eta_int][owner] += int(ships)
    for turn in range(1, eta_int + 1):
        if planet_owner != -1:
            garrison += target.production
        if turn in by_turn:
            planet_owner, garrison = resolve_arrivals(planet_owner, garrison, by_turn[turn])
    return planet_owner == player


def _is_safe_owned_evacuate_target(target, eta, view, tables):
    if target.id in view.comet_ids:
        return False
    safety = tables.safety_map.get(target.id)
    if safety is None:
        return False
    if safety.loss_turn is None:
        return True
    return safety.loss_turn > eta + 5 and not safety.abandon_ok


def _best_comet_landing_eta(world, view, tables, comet, ships):
    best_eta = None
    # Prefer safe owned destinations, but include profitable flips so evacuation
    # starts early enough when a comet must be spent offensively.
    for tgt in view.my_planets:
        if tgt.id == comet.id or tgt.id in view.comet_ids:
            continue
        plan = _cached_plan_send(comet, tgt, ships, world, view, tables)
        if plan.ok and _is_safe_owned_evacuate_target(tgt, plan.eta_turns, view, tables):
            best_eta = plan.eta_turns if best_eta is None else min(best_eta, plan.eta_turns)
    for tgt in view.enemy_planets + view.neutral_planets:
        if tgt.id == comet.id:
            continue
        plan = _cached_plan_send(comet, tgt, ships, world, view, tables)
        if not plan.ok:
            continue
        incoming = tables.incoming_map.get(tgt.id, [])
        if _simulate_arrival_owner(tgt, view.player, ships, plan.eta_turns, incoming, view.player):
            best_eta = plan.eta_turns if best_eta is None else min(best_eta, plan.eta_turns)
    return best_eta


def _emergency_evacuate_comets(world, view, tables):
    actions = []
    for planet in view.my_planets:
        if planet.id not in view.comet_ids:
            continue
        remaining = world.comet_remaining_life(planet.id)
        if planet.ships < 2:
            continue
        ships = int(planet.ships)
        best_eta = _best_comet_landing_eta(world, view, tables, planet, ships)
        dynamic_threshold = COMET_EVAC_THRESHOLD if best_eta is None else max(COMET_EVAC_THRESHOLD, int(math.ceil(best_eta)) + 2)
        if remaining > dynamic_threshold:
            continue

        owned = []
        for tgt in view.my_planets:
            if tgt.id == planet.id or tgt.id in view.comet_ids:
                continue
            if not _is_safe_owned_evacuate_target(tgt, 0, view, tables):
                continue
            plan = _cached_plan_send(planet, tgt, ships, world, view, tables)
            if plan.ok and _is_safe_owned_evacuate_target(tgt, plan.eta_turns, view, tables):
                owned.append((plan.eta_turns, plan.angle))
        if owned:
            owned.sort()
            actions.append([planet.id, owned[0][1], ships])
            continue

        captures = []
        for tgt in view.enemy_planets + view.neutral_planets:
            if tgt.id == planet.id:
                continue
            plan = _cached_plan_send(planet, tgt, ships, world, view, tables)
            if not plan.ok:
                continue
            incoming = tables.incoming_map.get(tgt.id, [])
            if _simulate_arrival_owner(tgt, view.player, ships, plan.eta_turns, incoming, view.player):
                value = _position_value(view, tables, tgt) + tgt.production * 8 - plan.eta_turns
                captures.append((value, plan.angle))
        if captures:
            captures.sort(reverse=True)
            actions.append([planet.id, captures[0][1], ships])
            continue

        fallback = []
        for tgt in view.planets:
            if tgt.id == planet.id:
                continue
            if tgt.id in view.comet_ids:
                life = world.comet_remaining_life(tgt.id)
                if life <= remaining + 3:
                    continue
            plan = _cached_plan_send(planet, tgt, ships, world, view, tables)
            if plan.ok:
                fallback.append((-plan.eta_turns, plan.angle))
        if fallback:
            fallback.sort(reverse=True)
            actions.append([planet.id, fallback[0][1], ships])
    return actions



def _immediate_defense(world, view, tables):
    actions = []
    defended_targets = set()
    for planet in view.my_planets:
        safety = tables.safety_map.get(planet.id)
        if safety is None or safety.loss_turn is None or safety.loss_turn > IMMEDIATE_DEFENSE_HORIZON or safety.abandon_ok:
            continue
        candidate = _build_grouped_defense_candidate(world, view, tables, planet, safety, emergency=True)
        if candidate is not None:
            actions.extend([list(a) for a in candidate.actions])
            defended_targets.add(planet.id)
    return actions, defended_targets

def _final_turn_cleanup(world, view, tables, spent):
    actions = []
    if view.total_turns - view.turn > ENDGAME_WINDOW:
        return actions
    for planet in view.my_planets:
        already = spent.get(planet.id, 0)
        ships = int(planet.ships) - already
        if ships <= 0:
            continue
        if planet.id in view.comet_ids and world.comet_remaining_life(planet.id) <= 3:
            for tgt in view.my_planets:
                if tgt.id == planet.id or tgt.id in view.comet_ids:
                    continue
                plan = _cached_plan_send(planet, tgt, ships, world, view, tables)
                if plan.ok:
                    actions.append([planet.id, plan.angle, ships])
                    spent[planet.id] = already + ships
                    break
            continue

        best = None
        remaining = view.total_turns - view.turn
        for tgt in view.neutral_planets + view.enemy_planets:
            plan, need = _cached_plan_capture(planet, tgt, world, tables, min_launch=MIN_ATTACK_LAUNCH)
            if plan is None or not plan.ok or need is None or need > ships:
                continue
            if plan.eta_turns > max(0, remaining - 1):
                continue
            value = tgt.production * max(1.0, min(12.0, remaining - plan.eta_turns)) + tgt.ships * 0.2 - need - plan.eta_turns * 0.4
            if best is None or value > best[0]:
                best = (value, plan.angle, need)
        if best is not None and best[0] > 0:
            actions.append([planet.id, best[1], best[2]])
            spent[planet.id] = already + best[2]
    return actions


def _sanitize(actions, view):
    clean = []
    spent = {}
    planet_ships = {p.id: int(p.ships) for p in view.my_planets}
    my_ids = set(planet_ships)

    for action in actions:
        src_id, angle, ships = action[0], action[1], int(action[2])
        if src_id not in my_ids or ships < 1:
            continue
        already = spent.get(src_id, 0)
        avail = planet_ships[src_id] - already
        if ships > avail:
            ships = avail
        if ships < 1:
            continue
        spent[src_id] = already + ships
        clean.append([src_id, float(angle), ships])
    return clean


def _select_candidates(world, view, tables, emergency_actions, candidates):
    candidates.sort(key=lambda c: c.value_per_ship_time, reverse=True)
    actions = list(emergency_actions)
    spent = defaultdict(int)
    for a in actions:
        spent[a[0]] += int(a[2])

    planet_by_id = {p.id: p for p in view.my_planets}
    planet_ships = {p.id: int(p.ships) for p in view.my_planets}
    budgets = {
        pid: {"elastic": s.elastic, "free": s.free, "locked": s.locked}
        for pid, s in tables.surplus_map.items()
    }
    for src_id, _angle, ships in actions:
        if src_id not in budgets:
            continue
        ships = int(ships)
        free_spend = min(ships, budgets[src_id]["free"])
        budgets[src_id]["free"] = max(0, budgets[src_id]["free"] - free_spend)
        remaining_after_free = max(0, ships - free_spend)
        elastic_spend = min(remaining_after_free, budgets[src_id]["elastic"])
        budgets[src_id]["elastic"] = max(0, budgets[src_id]["elastic"] - elastic_spend)
        budgets[src_id]["locked"] = max(0, budgets[src_id]["locked"] - max(0, remaining_after_free - elastic_spend))

    selected_attack_targets = set()
    frontier_commitments = 0
    attack_kinds = {
        "neutral", "opening_priority_neutral", "foundation_anchor",
        "enemy", "enemy_punish", "hard_recapture", "fresh_enemy_gain",
        "counter_hammer", "enemy_opportunistic", "enemy_recapture",
    }

    for c in candidates:
        if c.score <= 0:
            continue
        if c.kind in attack_kinds:
            if c.target_id in selected_attack_targets:
                tables.stats["skip_duplicate_selected_target"] += 1
                continue
            if _is_fortified_contested(view, tables) and c.kind in ("neutral", "enemy_opportunistic"):
                if frontier_commitments >= MAX_PARALLEL_FRONTIER_CAPTURES_FORTIFIED:
                    tables.stats["frontier_commitment_limited"] += 1
                    continue
        reservations = []
        ok = True
        for src_id, _angle, ships in c.actions:
            ships = int(ships)
            s = tables.surplus_map.get(src_id)
            if s is None:
                ok = False
                break
            already = spent.get(src_id, 0) + sum(r[1] for r in reservations if r[0] == src_id)
            can_use_locked = (
                (
                    c.kind in ("opening_priority_neutral", "foundation_anchor")
                    and view.turn < OPENING_PRIORITY_MAX_TURN
                )
                or (
                    c.kind in ("hard_recapture", "fresh_enemy_gain", "counter_hammer", "enemy_opportunistic", "enemy_recapture")
                    and view.turn <= ENEMY_RECAPTURE_MAX_TURN
                )
            )
            unlocked_avail = max(
                0,
                planet_ships.get(src_id, 0) - already - (0 if can_use_locked else s.locked),
            )
            source_budget = budgets[src_id]
            reserved_free = sum(r[2] for r in reservations if r[0] == src_id)
            reserved_elastic = sum(r[3] for r in reservations if r[0] == src_id)
            reserved_locked = sum(r[4] for r in reservations if r[0] == src_id)
            free_avail = max(0, source_budget["free"] - reserved_free)
            elastic_avail = max(0, source_budget["elastic"] - reserved_elastic) if c.uses_elastic else 0
            locked_avail = max(0, source_budget.get("locked", 0) - reserved_locked) if can_use_locked else 0
            spendable = free_avail + elastic_avail + locked_avail
            avail = min(unlocked_avail, spendable)
            if ships > avail:
                if c.kind == "opening_priority_neutral":
                    tables.stats["priority_neutral_budget_locked"] += 1
                elif c.kind in ("hard_recapture", "fresh_enemy_gain", "counter_hammer", "enemy_opportunistic", "enemy_recapture"):
                    tables.stats["enemy_recapture_budget_blocked"] += 1
                ok = False
                break

            # Mandatory source-drain invariant: do not let any non-defense
            # move make its source flip under currently visible incoming fleets.
            if c.kind not in ("defense", "immediate_defense"):
                source_planet = planet_by_id.get(src_id)
                if source_planet is not None:
                    loss_after = _source_loss_after_total_spend(
                        source_planet,
                        already + ships,
                        view,
                        tables,
                        horizon=SOURCE_SAFETY_HORIZON,
                    )
                    if loss_after is not None:
                        if c.kind == "opening_priority_neutral":
                            tables.stats["priority_neutral_source_unsafe"] += 1
                        elif c.kind in ("hard_recapture", "fresh_enemy_gain", "counter_hammer", "enemy_opportunistic", "enemy_recapture"):
                            tables.stats["enemy_recapture_source_unsafe"] += 1
                        tables.stats["reject_source_would_flip"] += 1
                        ok = False
                        break

            free_spend = min(ships, free_avail)
            remaining_after_free = ships - free_spend
            elastic_spend = min(remaining_after_free, elastic_avail)
            locked_spend = remaining_after_free - elastic_spend
            reservations.append((src_id, ships, free_spend, elastic_spend, locked_spend))
        if not ok:
            continue
        for src_id, ships, free_spend, elastic_spend, locked_spend in reservations:
            spent[src_id] += ships
            budgets[src_id]["free"] = max(0, budgets[src_id]["free"] - free_spend)
            budgets[src_id]["elastic"] = max(0, budgets[src_id]["elastic"] - elastic_spend)
            budgets[src_id]["locked"] = max(0, budgets[src_id]["locked"] - locked_spend)
        if c.kind == "opening_priority_neutral":
            tables.stats["priority_neutral_selected"] += 1
        elif c.kind == "foundation_anchor":
            tables.stats["foundation_anchor_selected"] += 1
        elif c.kind in ("hard_recapture", "fresh_enemy_gain", "counter_hammer", "enemy_opportunistic", "enemy_recapture"):
            tables.stats["enemy_recapture_selected"] += 1
            tables.stats[f"{c.kind}_selected"] += 1
            if len(c.actions) > 1:
                tables.stats["recapture_bundle_selected"] += 1
                tables.stats["cluster_bundle_selected"] += 1
        elif c.kind == "anchor_consolidation":
            tables.stats["anchor_consolidation_selected"] += 1
        if c.kind in attack_kinds:
            selected_attack_targets.add(c.target_id)
            if _is_fortified_contested(view, tables) and c.kind in ("neutral", "enemy_opportunistic"):
                frontier_commitments += 1
        actions.extend([list(a) for a in c.actions])

    actions += _final_turn_cleanup(world, view, tables, spent)
    return actions


def agent(obs):
    view = parse_observation(obs)
    if not view.my_planets:
        return []

    world = WorldModel(view)

    sig = _episode_signature(view)
    if _EPISODE["sig"] != sig:
        _EPISODE["sig"] = sig
        _EPISODE["last_owner"] = {}
        _EPISODE["lost_turn"] = {}
        _EPISODE["enemy_gain_turn"] = {}
        _EPISODE["my_capture_turn"] = {}

    _update_owner_memory(view)

    tables = _build_tables(world, view)

    emergency_actions = _emergency_evacuate_comets(world, view, tables)
    immediate_actions, emergency_defended = _immediate_defense(world, view, tables)
    emergency_actions += immediate_actions

    candidates = []
    candidates += _gen_defense(world, view, tables, exclude=emergency_defended)
    candidates += _gen_comet(world, view, tables)
    candidates += _gen_neutral(world, view, tables)
    candidates += _gen_anchor_consolidation(world, view, tables)
    candidates += _gen_recapture_bundle(world, view, tables)
    candidates += _gen_enemy(world, view, tables)
    if ENABLE_GROUP_ATTACK:
        candidates += _gen_group_attack(world, view, tables)
    _compute_best_direct_values(candidates, tables)
    candidates += _gen_staging(world, view, tables)

    actions = _select_candidates(world, view, tables, emergency_actions, candidates)
    if DEBUG:
        print(dict(tables.stats), file=sys.stderr)
    return _sanitize(actions, view)
