"""How much of the launch-effect residual is recoverable? (group K feasibility)

The no-launch rollout leaves a residual that is 39% of ship-delta variance and is
unpredictable from launch *volume* (R^2=0.017). The open question: is that residual
driven by future launches (recoverable in principle if we knew/guessed targeting)
or by rollout approximation? We answer it with three forward sims sharing the SAME
engine-exact tick (production -> rotation -> swept-pair move+combat):

  no-launch : present best physics (== group I).                       [baseline]
  oracle    : inject the ACTUAL future launches read from the replay   [upper bound]
              (canonical-frame new fleets, with ships deducted from the
              real source planet so totals stay consistent).
  heuristic : inject PREDICTED volume (past launch rate / step) from each
              seat's strongest planet toward its nearest enemy planet.  [deployable]

If oracle MAE -> ~0, the residual is entirely future-action-driven and the only
path below the floor is predicting opponent targeting; heuristic MAE then bounds
how far a real, past-only group K can get.

Usage: python -m outlook.outlook.exp_rollout_oracle [n_games]
"""

from __future__ import annotations

import math
import sys

import numpy as np

from .config import (
    CENTER, SUN_RADIUS, ROTATION_RADIUS_LIMIT, BOARD_SIZE, NEUTRAL_OWNER,
    HORIZON, WINDOW, MIN_DECISION_STEP,
)
from .data.replays import load_replay
from .datasets import EPISODES_DIR
from .features.geometry import (
    fleet_speed, _swept_pair_hit, _point_seg_dist_sq, assign_seats,
    infer_target, target_type, planet_motion,
)
from .config import TARGET_OWN, TARGET_NEUTRAL, TARGET_ENEMY
from .targets import seat_totals


def _init_planets(step):
    aw = step.angular_velocity
    out = []
    for p in step.planets:
        orb_r = math.hypot(p.x - CENTER, p.y - CENTER)
        orbiting = (not p.is_comet) and aw != 0.0 and (orb_r + p.radius < ROTATION_RADIUS_LIMIT)
        out.append({
            "id": p.id, "owner": p.owner, "x": float(p.x), "y": float(p.y),
            "r": p.radius, "ships": float(p.ships), "prod": p.production,
            "orbiting": orbiting, "orb_r": orb_r,
            "angle": math.atan2(p.y - CENTER, p.x - CENTER),
            "ox": float(p.x), "oy": float(p.y),
        })
    return out


def _init_fleets(step):
    return [{"owner": f.owner, "x": float(f.x), "y": float(f.y),
             "angle": f.angle, "ships": float(f.ships)} for f in step.fleets]


def _seat_totals(planets, fleets, seats):
    ships = {o: 0.0 for o in seats}
    for p in planets:
        if p["owner"] in ships:
            ships[p["owner"]] += p["ships"]
    for f in fleets:
        if f["owner"] in ships:
            ships[f["owner"]] += f["ships"]
    return ships


def _simulate(planets, fleets, aw, horizon, inject=None):
    """Engine-exact forward sim. ``inject(t, planets)`` returns a list of new
    fleet dicts to add at the END of tick t (they move from tick t+1)."""
    sun_r_sq = SUN_RADIUS * SUN_RADIUS
    for t in range(horizon):
        for p in planets:                                   # 1. production
            if p["owner"] >= 0:
                p["ships"] += p["prod"]
        for p in planets:                                   # 2. rotation
            p["ox"], p["oy"] = p["x"], p["y"]
            if p["orbiting"]:
                p["angle"] += aw
                p["x"] = CENTER + p["orb_r"] * math.cos(p["angle"])
                p["y"] = CENTER + p["orb_r"] * math.sin(p["angle"])
        combat = {}                                         # 3. move + collide
        surviving = []
        for f in fleets:
            spd = fleet_speed(f["ships"])
            ox, oy = f["x"], f["y"]
            nx = ox + math.cos(f["angle"]) * spd
            ny = oy + math.sin(f["angle"]) * spd
            hit = None
            for p in planets:
                if _swept_pair_hit(ox, oy, nx, ny, p["ox"], p["oy"], p["x"], p["y"], p["r"]):
                    hit = p["id"]; break
            if hit is not None:
                d = combat.setdefault(hit, {})
                d[f["owner"]] = d.get(f["owner"], 0.0) + f["ships"]
                continue
            if not (0.0 <= nx <= BOARD_SIZE and 0.0 <= ny <= BOARD_SIZE):
                continue
            if _point_seg_dist_sq(CENTER, CENTER, ox, oy, nx, ny) < sun_r_sq:
                continue
            f["x"], f["y"] = nx, ny
            surviving.append(f)
        fleets = surviving
        pmap = {p["id"]: p for p in planets}                # 4. combat
        for pid, ps in combat.items():
            planet = pmap.get(pid)
            if planet is None or not ps:
                continue
            sp = sorted(ps.items(), key=lambda kv: kv[1], reverse=True)
            top_owner, top = sp[0]
            if len(sp) > 1:
                second = sp[1][1]
                surv = 0.0 if top == second else top - second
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
        if inject is not None:                              # 5. new launches
            fleets.extend(inject(t, planets))
    return planets, fleets


def _new_fleets_by_step(replay):
    """new[k] = list of (fleet, target_type) first appearing at step k (canonical)."""
    new = [[] for _ in range(replay.num_steps)]
    prev = set()
    for k, st in enumerate(replay.steps):
        fresh = [f for f in st.fleets if f.id not in prev]
        if fresh:
            motion = planet_motion(st.planets, st.angular_velocity)
            for f in fresh:
                tgt, _eta, _kind = infer_target(f, st.planets, st.angular_velocity, motion=motion)
                tt = target_type(f.owner, tgt) if tgt is not None else None
                pid = tgt.id if tgt is not None else None
                new[k].append((f, tt, pid))
        prev = {f.id for f in st.fleets}
    return new


def _nearest_of_type(planets, owner, ttype, fx, fy):
    if ttype == TARGET_OWN:
        cand = [p for p in planets if p["owner"] == owner]
    elif ttype == TARGET_NEUTRAL:
        cand = [p for p in planets if p["owner"] == NEUTRAL_OWNER]
    elif ttype == TARGET_ENEMY:
        cand = [p for p in planets if p["owner"] != owner and p["owner"] != NEUTRAL_OWNER]
    else:
        return None
    if not cand:
        return None
    return min(cand, key=lambda p: (p["x"] - fx) ** 2 + (p["y"] - fy) ** 2)


def _nearest_enemy_planet(planets, owner):
    mine = [p for p in planets if p["owner"] == owner]
    foes = [p for p in planets if p["owner"] != owner and p["owner"] != NEUTRAL_OWNER]
    if not mine or not foes:
        foes = [p for p in planets if p["owner"] != owner]   # fall back to neutral
    if not mine or not foes:
        return None, None
    src = max(mine, key=lambda p: p["ships"])                # launch from strongest
    tgt = min(foes, key=lambda p: (p["x"]-src["x"])**2 + (p["y"]-src["y"])**2)
    return src, tgt


def main(n_games: int = 150):
    files = sorted((EPISODES_DIR / "4p").glob("episode-*.json"))[:n_games]
    mae = {"zero": [], "nolaunch": [], "oracle": [], "oracle_near": [],
           "oracle_far": [], "intent": [], "recent": [], "heuristic": []}
    NEAR = 5   # launches in the first NEAR ticks (reach+fight within horizon)

    for fi, f in enumerate(files):
        replay = load_replay(f)
        seats = assign_seats(replay)
        n = replay.num_steps
        last = n - 1 - HORIZON
        if last < MIN_DECISION_STEP:
            continue
        newf = _new_fleets_by_step(replay)
        steps = replay.steps

        for i in range(MIN_DECISION_STEP, last + 1):
            aw = steps[i].angular_velocity
            # past launch volume per seat over the window -> per-tick rate
            rate = {o: 0.0 for o in seats}
            for w in range(i - WINDOW + 1, i + 1):
                for fl, _tt, _pid in newf[w]:
                    if fl.owner in rate:
                        rate[fl.owner] += fl.ships
            for o in rate:
                rate[o] /= WINDOW
            # per-owner dominant TARGET planet id over the window (temporal targeting)
            tgt_hist = {o: {} for o in seats}
            for w in range(i - WINDOW + 1, i + 1):
                for fl, _tt, pid in newf[w]:
                    if fl.owner in tgt_hist and pid is not None:
                        tgt_hist[fl.owner][pid] = tgt_hist[fl.owner].get(pid, 0.0) + fl.ships
            recent_pid = {o: (max(h, key=h.get) if h else None) for o, h in tgt_hist.items()}

            now = {o: seat_totals(steps[i], o)[0] for o in seats}
            fut = {o: seat_totals(steps[i + HORIZON], o)[0] for o in seats}
            true_d = {o: fut[o] - now[o] for o in seats}

            # --- no-launch ---
            pl, fls = _simulate(_init_planets(steps[i]), _init_fleets(steps[i]), aw, HORIZON)
            proj = _seat_totals(pl, fls, seats)
            nl = {o: proj[o] - now[o] for o in seats}

            # --- oracle: inject real future fleets, deduct from source planet ---
            def oracle_inject(t, planets, i=i):
                out = []
                src_step = i + t + 1
                if src_step >= n:
                    return out
                pmap = {p["id"]: p for p in planets}
                for fl, _tt, _pid in newf[src_step]:
                    out.append({"owner": fl.owner, "x": float(fl.x), "y": float(fl.y),
                                "angle": fl.angle, "ships": float(fl.ships)})
                    sp = pmap.get(fl.from_planet_id)
                    if sp is not None and sp["owner"] == fl.owner:
                        sp["ships"] = max(0.0, sp["ships"] - fl.ships)
                return out
            pl, fls = _simulate(_init_planets(steps[i]), _init_fleets(steps[i]), aw,
                                HORIZON, inject=oracle_inject)
            proj = _seat_totals(pl, fls, seats)
            orc = {o: proj[o] - now[o] for o in seats}

            # --- oracle gated by launch time: near (t<NEAR) vs far (t>=NEAR) ---
            def oracle_gated(lo, hi, i=i):
                def inj(t, planets, i=i):
                    out = []
                    if not (lo <= t < hi):
                        return out
                    src_step = i + t + 1
                    if src_step >= n:
                        return out
                    pmap = {p["id"]: p for p in planets}
                    for fl, _tt, _pid in newf[src_step]:
                        out.append({"owner": fl.owner, "x": float(fl.x), "y": float(fl.y),
                                    "angle": fl.angle, "ships": float(fl.ships)})
                        sp = pmap.get(fl.from_planet_id)
                        if sp is not None and sp["owner"] == fl.owner:
                            sp["ships"] = max(0.0, sp["ships"] - fl.ships)
                    return out
                return inj
            pl, fls = _simulate(_init_planets(steps[i]), _init_fleets(steps[i]), aw,
                                HORIZON, inject=oracle_gated(0, NEAR))
            proj = _seat_totals(pl, fls, seats)
            orn = {o: proj[o] - now[o] for o in seats}
            pl, fls = _simulate(_init_planets(steps[i]), _init_fleets(steps[i]), aw,
                                HORIZON, inject=oracle_gated(NEAR, HORIZON))
            proj = _seat_totals(pl, fls, seats)
            orf = {o: proj[o] - now[o] for o in seats}

            # --- intent oracle: real volume+source, re-aimed at nearest of TRUE type ---
            def intent_inject(t, planets, i=i):
                out = []
                src_step = i + t + 1
                if src_step >= n:
                    return out
                pmap = {p["id"]: p for p in planets}
                for fl, tt, _pid in newf[src_step]:
                    sp = pmap.get(fl.from_planet_id)
                    if sp is None or tt is None:
                        continue
                    amt = min(float(fl.ships), max(0.0, sp["ships"]))
                    if amt <= 0.0:
                        continue
                    tgt = _nearest_of_type(planets, fl.owner, tt, sp["x"], sp["y"])
                    if tgt is None:
                        continue
                    ang = math.atan2(tgt["y"] - sp["y"], tgt["x"] - sp["x"])
                    sp["ships"] -= amt
                    out.append({"owner": fl.owner, "x": sp["x"], "y": sp["y"],
                                "angle": ang, "ships": amt})
                return out
            pl, fls = _simulate(_init_planets(steps[i]), _init_fleets(steps[i]), aw,
                                HORIZON, inject=intent_inject)
            proj = _seat_totals(pl, fls, seats)
            itt = {o: proj[o] - now[o] for o in seats}

            # --- recent-target: real volume+source, aimed at owner's window-dominant
            #     target planet (by id); fall back to nearest-of-type. PAST-only. ---
            def recent_inject(t, planets, i=i, recent_pid=recent_pid):
                out = []
                src_step = i + t + 1
                if src_step >= n:
                    return out
                pmap = {p["id"]: p for p in planets}
                for fl, tt, _pid in newf[src_step]:
                    sp = pmap.get(fl.from_planet_id)
                    if sp is None:
                        continue
                    amt = min(float(fl.ships), max(0.0, sp["ships"]))
                    if amt <= 0.0:
                        continue
                    tgt = pmap.get(recent_pid.get(fl.owner))
                    if tgt is None and tt is not None:
                        tgt = _nearest_of_type(planets, fl.owner, tt, sp["x"], sp["y"])
                    if tgt is None:
                        continue
                    ang = math.atan2(tgt["y"] - sp["y"], tgt["x"] - sp["x"])
                    sp["ships"] -= amt
                    out.append({"owner": fl.owner, "x": sp["x"], "y": sp["y"],
                                "angle": ang, "ships": amt})
                return out
            pl, fls = _simulate(_init_planets(steps[i]), _init_fleets(steps[i]), aw,
                                HORIZON, inject=recent_inject)
            proj = _seat_totals(pl, fls, seats)
            rct = {o: proj[o] - now[o] for o in seats}

            # --- heuristic: predicted volume -> nearest enemy ---
            def heur_inject(t, planets, rate=rate):
                out = []
                for o in seats:
                    vol = rate[o]
                    if vol < 1.0:
                        continue
                    src, tgt = _nearest_enemy_planet(planets, o)
                    if src is None:
                        continue
                    amt = min(vol, max(0.0, src["ships"] - 1.0))   # cap to stock
                    if amt < 1.0:
                        continue
                    ang = math.atan2(tgt["y"] - src["y"], tgt["x"] - src["x"])
                    src["ships"] -= amt
                    out.append({"owner": o, "x": src["x"], "y": src["y"],
                                "angle": ang, "ships": amt})
                return out
            pl, fls = _simulate(_init_planets(steps[i]), _init_fleets(steps[i]), aw,
                                HORIZON, inject=heur_inject)
            proj = _seat_totals(pl, fls, seats)
            heu = {o: proj[o] - now[o] for o in seats}

            for o in seats:
                mae["zero"].append(abs(true_d[o]))
                mae["nolaunch"].append(abs(true_d[o] - nl[o]))
                mae["oracle"].append(abs(true_d[o] - orc[o]))
                mae["oracle_near"].append(abs(true_d[o] - orn[o]))
                mae["oracle_far"].append(abs(true_d[o] - orf[o]))
                mae["intent"].append(abs(true_d[o] - itt[o]))
                mae["recent"].append(abs(true_d[o] - rct[o]))
                mae["heuristic"].append(abs(true_d[o] - heu[o]))
        if (fi + 1) % 25 == 0:
            print(f"  ...{fi+1} games  (n={len(mae['zero'])})", flush=True)

    print(f"\ngames={len(files)} seat-samples={len(mae['zero'])}")
    print(f"{'predictor':12s} {'ship MAE':>9s}")
    for k in ("zero", "nolaunch", "heuristic", "intent", "recent",
              "oracle_far", "oracle_near", "oracle"):
        print(f"{k:12s} {np.mean(mae[k]):9.2f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 150)
