"""Faithful no-new-launch forward simulation that RESOLVES in-flight combat.

To predict the state HORIZON steps ahead, the deterministic part is: production
accrues, planets rotate, fleets already in flight land and fight. This module
rolls the present state forward with NO new launches, applying the engine's
exact ordering and combat rules (python_version/orbit_wars.py):

  per tick:  production -> planet rotation -> fleet move + swept-pair collision
             -> bounds/sun removal -> combat resolution

Combat at a planet: arriving fleets are summed per owner; the top attacker minus
the second survives (tie -> 0); that survivor then fights the garrison (reinforce
if same owner, else subtract and flip if it goes negative).

Comets are held at their current position (their future path is hidden); this is
a minor approximation. The projected per-seat (ships, planets, production) is the
knowable, combat-resolved forecast that raw fleet counts never expose.
"""

from __future__ import annotations

import math

from ..config import (
    CENTER, SUN_RADIUS, ROTATION_RADIUS_LIMIT, BOARD_SIZE, NEUTRAL_OWNER,
)
from .geometry import fleet_speed, _swept_pair_hit, _point_seg_dist_sq


def _seat_totals(planets, fleets, seats):
    ships = {o: 0.0 for o in seats}
    plan = {o: 0.0 for o in seats}
    prod = {o: 0.0 for o in seats}
    for p in planets:
        o = p["owner"]
        if o in ships:
            ships[o] += p["ships"]
            plan[o] += 1.0
            prod[o] += p["prod"]
    for f in fleets:
        if f["owner"] in ships:
            ships[f["owner"]] += f["ships"]
    return ships, plan, prod


def rollout_projection(step, seats, horizon):
    """Roll the present state forward `horizon` ticks with no new launches.

    Returns (proj_ships, proj_planets, proj_production) dicts keyed by seat owner.
    """
    aw = step.angular_velocity
    planets = []
    for p in step.planets:
        orb_r = math.hypot(p.x - CENTER, p.y - CENTER)
        orbiting = (not p.is_comet) and aw != 0.0 and (orb_r + p.radius < ROTATION_RADIUS_LIMIT)
        planets.append({
            "id": p.id, "owner": p.owner, "x": float(p.x), "y": float(p.y),
            "r": p.radius, "ships": float(p.ships), "prod": p.production,
            "orbiting": orbiting, "orb_r": orb_r,
            "angle": math.atan2(p.y - CENTER, p.x - CENTER),
            "ox": float(p.x), "oy": float(p.y),
        })
    fleets = [{"owner": f.owner, "x": float(f.x), "y": float(f.y),
               "angle": f.angle, "ships": float(f.ships)} for f in step.fleets]
    sun_r_sq = SUN_RADIUS * SUN_RADIUS

    for t in range(horizon):
        if not fleets:
            # nothing left in flight -> remaining ticks are pure production
            rem = horizon - t
            for p in planets:
                if p["owner"] >= 0:
                    p["ships"] += p["prod"] * rem
            break

        # 1. production (every owned planet, before movement/combat)
        for p in planets:
            if p["owner"] >= 0:
                p["ships"] += p["prod"]

        # 2. planet rotation (record swept segment old->new)
        for p in planets:
            p["ox"], p["oy"] = p["x"], p["y"]
            if p["orbiting"]:
                p["angle"] += aw
                p["x"] = CENTER + p["orb_r"] * math.cos(p["angle"])
                p["y"] = CENTER + p["orb_r"] * math.sin(p["angle"])

        # 3. fleet movement + continuous collision (planets first, like engine)
        combat: dict[int, dict[int, float]] = {}
        surviving = []
        for f in fleets:
            spd = fleet_speed(f["ships"])
            ox, oy = f["x"], f["y"]
            nx = ox + math.cos(f["angle"]) * spd
            ny = oy + math.sin(f["angle"]) * spd
            hit_pid = None
            for p in planets:
                if _swept_pair_hit(ox, oy, nx, ny, p["ox"], p["oy"], p["x"], p["y"], p["r"]):
                    hit_pid = p["id"]
                    break
            if hit_pid is not None:
                d = combat.setdefault(hit_pid, {})
                d[f["owner"]] = d.get(f["owner"], 0.0) + f["ships"]
                continue
            if not (0.0 <= nx <= BOARD_SIZE and 0.0 <= ny <= BOARD_SIZE):
                continue                                  # out of bounds
            if _point_seg_dist_sq(CENTER, CENTER, ox, oy, nx, ny) < sun_r_sq:
                continue                                  # crossed the sun
            f["x"], f["y"] = nx, ny
            surviving.append(f)
        fleets = surviving

        # 4. combat resolution
        pmap = {p["id"]: p for p in planets}
        for pid, player_ships in combat.items():
            planet = pmap.get(pid)
            if planet is None or not player_ships:
                continue
            sp = sorted(player_ships.items(), key=lambda kv: kv[1], reverse=True)
            top_owner, top = sp[0]
            if len(sp) > 1:
                second = sp[1][1]
                surv = top - second
                if top == second:
                    surv = 0.0
                surv_owner = top_owner if surv > 0 else NEUTRAL_OWNER
            else:
                surv_owner, surv = top_owner, top
            if surv > 0:
                if planet["owner"] == surv_owner:
                    planet["ships"] += surv
                else:
                    planet["ships"] -= surv
                    if planet["ships"] < 0:
                        planet["owner"] = surv_owner
                        planet["ships"] = abs(planet["ships"])

    return _seat_totals(planets, fleets, seats)
