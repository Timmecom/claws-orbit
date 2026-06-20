"""Per-step feature assembly.

For one step (player-0 canonical frame) we emit a single flat feature vector
laid out as:

    [ global features ] + [ seat 0 block ] + [ seat 1 block ] + ...

Seats are ordered by SEAT_ORDER (BR, TR, BL, TL). Each seat block contains the
four agreed feature groups:

    A  economy / resources   (planets, ships, production, densities, static/rot)
    B  fleets in flight       (ETA buckets + own/neutral/enemy target volumes)
    D  action / intent        (fleets launched THIS step, by target type)

and group C (global / board spec) is the shared prefix.

Group D ("what the player just did") is derived by diffing fleet IDs between the
current step and the next step -- a fleet launched at step t first appears at
t+1. This avoids parsing raw action angles, which are expressed in each player's
own rotated frame.
"""

from __future__ import annotations

import math

import numpy as np

from ..config import (
    CENTER, HORIZON, REACH_DIST, ETA_BUCKETS, TARGET_TYPES, TARGET_OWN,
    TARGET_NEUTRAL, TARGET_ENEMY, NEUTRAL_OWNER,
)
from ..data.replays import Step
from .geometry import planet_motion, infer_target, target_type, is_rotating

# Episodes are 500 steps; used only to normalise the step index.
MAX_STEPS = 500.0

ETA_BUCKET_LABELS = ("eta0_2", "eta3_7", "eta8_15", "eta16p")


def _eta_bucket(eta: float) -> int:
    for i, (lo, hi) in enumerate(ETA_BUCKETS):
        if lo <= eta < hi:
            return i
    return len(ETA_BUCKETS) - 1


# ---------------------------------------------------------------------------
# Feature name schema (built once; guarantees a stable column order)
# ---------------------------------------------------------------------------
GLOBAL_FEATURES = (
    "angular_velocity",
    "step_frac",
    "num_players",
    "neutral_planets",
    "neutral_production",
)


def _seat_feature_names() -> list[str]:
    names = [
        # group A -- economy / resources
        "planet_count", "ships_planets", "production", "fleets_in_air",
        "ships_fleets", "total_ships",
        "ships_per_planet", "ships_per_production", "production_per_planet",
        "static_planets", "rotating_planets",
        "static_production", "rotating_production",
        "static_ships", "rotating_ships",
        "centroid_x", "centroid_y", "constellation_spread",
    ]
    # group B -- fleets in flight
    for lab in ETA_BUCKET_LABELS:
        names += [f"flightB_{lab}_n", f"flightB_{lab}_ships"]
    for tt in TARGET_TYPES:
        names += [f"flightB_{tt}_n", f"flightB_{tt}_ships"]
    names += ["flightB_unresolved_n"]
    # group D -- action / intent this step
    names += ["launch_n", "launch_ships"]
    for tt in TARGET_TYPES:
        names += [f"launch_{tt}_n", f"launch_{tt}_ships"]
    names += ["launch_passive"]
    # group E -- incoming threat (enemy fleets inbound to THIS seat's planets)
    for lab in ETA_BUCKET_LABELS:
        names += [f"incomingE_{lab}_n", f"incomingE_{lab}_ships"]
    names += ["incomingE_total_ships", "incomingE_imminent_ratio"]
    # group F -- relative position + net flux
    names += ["ships_share", "prod_share", "planet_share",
              "ships_lead", "prod_lead", "net_incoming_ships"]
    # group G -- per-planet at-risk accounting (within the horizon)
    names += ["planets_at_risk", "production_at_risk", "ships_at_risk", "defense_deficit"]
    # group H -- forward-looking proximity threat / opportunity (not-yet-launched)
    names += ["reach_enemy_ships", "reach_enemy_planets", "nearest_enemy_dist",
              "exposed_planets", "exposed_production", "reach_neutral_prod"]
    return names


SEAT_FEATURES = _seat_feature_names()


def feature_names(num_seats: int) -> list[str]:
    """Full ordered column names for the flat per-step vector."""
    names = list(GLOBAL_FEATURES)
    for slot in range(num_seats):
        names += [f"s{slot}_{n}" for n in SEAT_FEATURES]
    return names


# ---------------------------------------------------------------------------
# Per-step computation
# ---------------------------------------------------------------------------
def _classify_fleets(step: Step):
    """Return {fleet_id: (owner, ships, target_type|None, eta, hit_kind, target_owner, target_id)}.

    target_owner / target_id describe the planet the fleet will hit -- needed for
    group E (incoming threat) and group G (per-planet at-risk accounting).
    """
    motion = planet_motion(step.planets, step.angular_velocity)
    info = {}
    for fl in step.fleets:
        tgt, eta, kind = infer_target(fl, step.planets, step.angular_velocity, motion=motion)
        tt = target_type(fl.owner, tgt) if tgt is not None else None
        target_owner = tgt.owner if tgt is not None else None
        target_id = tgt.id if tgt is not None else None
        info[fl.id] = (fl.owner, fl.ships, tt, eta, kind, target_owner, target_id)
    return info


def _seat_block(owner: int, step: Step, fleet_info: dict, launched: list, totals: dict) -> list[float]:
    """Compute one seat's A/B/D/E/F feature block.

    ``totals`` holds per-seat ships/planets/production and their all-seat sums,
    used for the group-F relative-position features.
    """
    # --- group A: planet economy ---
    planets = [p for p in step.planets if p.owner == owner]
    planet_count = len(planets)
    ships_planets = sum(p.ships for p in planets)
    production = sum(p.production for p in planets)
    static = [p for p in planets if not is_rotating(p)]
    rotating = [p for p in planets if is_rotating(p)]
    static_planets = len(static)
    rotating_planets = len(rotating)
    static_production = sum(p.production for p in static)
    rotating_production = sum(p.production for p in rotating)
    static_ships = sum(p.ships for p in static)
    rotating_ships = sum(p.ships for p in rotating)

    # constellation centroid + spread of this seat's STATIC planets
    if static:
        cx = sum(p.x for p in static) / static_planets
        cy = sum(p.y for p in static) / static_planets
        spread = math.sqrt(sum((p.x - cx) ** 2 + (p.y - cy) ** 2 for p in static) / static_planets)
    else:
        cx, cy, spread = CENTER, CENTER, 0.0   # neutral default when no static planets

    # --- group B: fleets in flight (this seat's outgoing) ---
    # --- group E: incoming threat (others' fleets inbound to this seat's planets) ---
    flight_bucket_n = [0.0] * len(ETA_BUCKETS)
    flight_bucket_ships = [0.0] * len(ETA_BUCKETS)
    flight_tt_n = {tt: 0.0 for tt in TARGET_TYPES}
    flight_tt_ships = {tt: 0.0 for tt in TARGET_TYPES}
    fleets_in_air = 0
    ships_fleets = 0.0
    unresolved = 0.0
    incoming_bucket_n = [0.0] * len(ETA_BUCKETS)
    incoming_bucket_ships = [0.0] * len(ETA_BUCKETS)
    for (f_owner, ships, tt, eta, kind, target_owner, target_id) in fleet_info.values():
        if f_owner == owner:
            fleets_in_air += 1
            ships_fleets += ships
            b = _eta_bucket(eta)
            flight_bucket_n[b] += 1
            flight_bucket_ships[b] += ships
            if tt is None:
                unresolved += 1
            else:
                flight_tt_n[tt] += 1
                flight_tt_ships[tt] += ships
        elif target_owner == owner:
            # someone else's fleet heading at a planet this seat currently owns
            b = _eta_bucket(eta)
            incoming_bucket_n[b] += 1
            incoming_bucket_ships[b] += ships

    total_ships = ships_planets + ships_fleets
    incoming_total_ships = sum(incoming_bucket_ships)
    # imminent threat (eta 0-2) relative to this seat's whole force
    incoming_imminent_ratio = incoming_bucket_ships[0] / (total_ships + 1.0)

    # --- group D: launched this step ---
    launch_n = 0.0
    launch_ships = 0.0
    launch_tt_n = {tt: 0.0 for tt in TARGET_TYPES}
    launch_tt_ships = {tt: 0.0 for tt in TARGET_TYPES}
    for (l_owner, ships, tt) in launched:
        if l_owner != owner:
            continue
        launch_n += 1
        launch_ships += ships
        if tt is not None:
            launch_tt_n[tt] += 1
            launch_tt_ships[tt] += ships

    block = [
        planet_count, ships_planets, production, fleets_in_air,
        ships_fleets, total_ships,
        total_ships / max(1.0, planet_count),
        total_ships / max(1.0, production),
        production / max(1.0, planet_count),
        static_planets, rotating_planets,
        static_production, rotating_production,
        static_ships, rotating_ships,
        cx, cy, spread,
    ]
    for i in range(len(ETA_BUCKETS)):
        block += [flight_bucket_n[i], flight_bucket_ships[i]]
    for tt in TARGET_TYPES:
        block += [flight_tt_n[tt], flight_tt_ships[tt]]
    block += [unresolved]
    block += [launch_n, launch_ships]
    for tt in TARGET_TYPES:
        block += [launch_tt_n[tt], launch_tt_ships[tt]]
    block += [1.0 if launch_n == 0 else 0.0]
    # group E -- incoming threat
    for i in range(len(ETA_BUCKETS)):
        block += [incoming_bucket_n[i], incoming_bucket_ships[i]]
    block += [incoming_total_ships, incoming_imminent_ratio]
    # group F -- relative position + net flux
    s_ships, s_plan, s_prod = totals["ships"], totals["plan"], totals["prod"]
    others = [o for o in totals["seats"] if o != owner]
    best_ships = max((s_ships[o] for o in others), default=0.0)
    best_prod = max((s_prod[o] for o in others), default=0.0)
    block += [
        s_ships[owner] / (totals["ships_all"] + 1.0),
        s_prod[owner] / (totals["prod_all"] + 1.0),
        s_plan[owner] / (totals["plan_all"] + 1.0),
        s_ships[owner] - best_ships,
        s_prod[owner] - best_prod,
        incoming_total_ships - ships_fleets,
    ]
    # group G -- planets at risk within the horizon
    inc_enemy, reinforce = totals["inc_enemy"], totals["reinforce"]
    planets_at_risk = 0.0
    production_at_risk = 0.0
    ships_at_risk = 0.0
    defense_deficit = 0.0
    for p in planets:
        deficit = inc_enemy.get(p.id, 0.0) - (p.ships + reinforce.get(p.id, 0.0))
        if deficit > 0.0:
            planets_at_risk += 1.0
            production_at_risk += p.production
            ships_at_risk += p.ships
            defense_deficit += deficit
    block += [planets_at_risk, production_at_risk, ships_at_risk, defense_deficit]
    # group H -- forward-looking proximity (reach maps precomputed per planet)
    reach = totals["reach"]
    reach_enemy_ships = 0.0
    reach_enemy_planets = 0.0
    reach_neutral_prod = 0.0
    exposed_planets = 0.0
    exposed_production = 0.0
    nearest_enemy_dist = float(2 * CENTER)        # board-diagonal-ish default
    for p in planets:
        es, ep, npd, nd = reach[p.id]
        reach_enemy_ships += es
        reach_enemy_planets += ep
        reach_neutral_prod += npd
        nearest_enemy_dist = min(nearest_enemy_dist, nd)
        if es > p.ships:                          # reachable enemy force exceeds defenders
            exposed_planets += 1.0
            exposed_production += p.production
    block += [reach_enemy_ships, reach_enemy_planets, nearest_enemy_dist,
              exposed_planets, exposed_production, reach_neutral_prod]
    return block


def step_vector(step: Step, next_step: Step | None, seats: list[int], num_players: int) -> np.ndarray:
    """Assemble the full flat feature vector for one step.

    ``seats`` are owner ids in SEAT_ORDER slot order; ``next_step`` supplies the
    launched-fleet diff for group D (None -> no launches recorded for this step).
    """
    fleet_info = _classify_fleets(step)

    launched: list = []
    if next_step is not None:
        prev_ids = {f.id for f in step.fleets}
        motion_next = planet_motion(next_step.planets, next_step.angular_velocity)
        for fl in next_step.fleets:
            if fl.id not in prev_ids:
                tgt, _eta, _kind = infer_target(
                    fl, next_step.planets, next_step.angular_velocity, motion=motion_next
                )
                tt = target_type(fl.owner, tgt) if tgt is not None else None
                launched.append((fl.owner, fl.ships, tt))

    # per-seat totals (ships incl. in-flight, planets, production) for group F
    s_ships = {o: 0.0 for o in seats}
    s_plan = {o: 0.0 for o in seats}
    s_prod = {o: 0.0 for o in seats}
    for p in step.planets:
        if p.owner in s_ships:
            s_ships[p.owner] += p.ships
            s_plan[p.owner] += 1.0
            s_prod[p.owner] += p.production
    # per-planet incoming-enemy / friendly-reinforcement ships within the horizon
    # (group G). Classified relative to each TARGET planet's current owner.
    owner_by_pid = {p.id: p.owner for p in step.planets}
    inc_enemy: dict[int, float] = {}
    reinforce: dict[int, float] = {}
    for (f_owner, ships, tt, eta, kind, t_owner, t_id) in fleet_info.values():
        if f_owner in s_ships:
            s_ships[f_owner] += ships
        if t_id is None or eta > HORIZON:
            continue
        po = owner_by_pid.get(t_id)
        if po is None or po == NEUTRAL_OWNER:
            continue
        if f_owner == po:
            reinforce[t_id] = reinforce.get(t_id, 0.0) + ships
        else:
            inc_enemy[t_id] = inc_enemy.get(t_id, 0.0) + ships
    # group H -- per owned planet, proximity threat/opportunity from the static
    # board (forecasts not-yet-launched attacks/expansion). O(planets^2).
    # reach[pid] = (reachable_enemy_ships, reachable_enemy_planets,
    #               reachable_neutral_production, nearest_enemy_distance)
    reach: dict[int, tuple] = {}
    plist = step.planets
    for p in plist:
        if p.owner < 0:
            continue
        es = ep = npd = 0.0
        nd = float(2 * CENTER)
        for q in plist:
            if q.id == p.id:
                continue
            d = math.hypot(p.x - q.x, p.y - q.y)
            if q.owner >= 0 and q.owner != p.owner:        # enemy planet
                if d < nd:
                    nd = d
                if d <= REACH_DIST:
                    es += q.ships
                    ep += 1.0
            elif q.owner == NEUTRAL_OWNER and d <= REACH_DIST:
                npd += q.production
        reach[p.id] = (es, ep, npd, nd)

    totals = {
        "ships": s_ships, "plan": s_plan, "prod": s_prod, "seats": seats,
        "ships_all": sum(s_ships.values()),
        "plan_all": sum(s_plan.values()),
        "prod_all": sum(s_prod.values()),
        "inc_enemy": inc_enemy, "reinforce": reinforce,
        "reach": reach,
    }

    # group C -- global / board spec
    neutral = [p for p in step.planets if p.owner == NEUTRAL_OWNER]
    values = [
        step.angular_velocity,
        step.index / MAX_STEPS,
        float(num_players),
        float(len(neutral)),
        float(sum(p.production for p in neutral)),
    ]
    for owner in seats:
        values += _seat_block(owner, step, fleet_info, launched, totals)
    return np.asarray(values, dtype=np.float64)
