"""Analyze replays to find fleets that leave the board (true geometric misses)."""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def analyze_kaggle_replay(path: Path) -> None:
    with open(path, "r") as f:
        data = json.load(f)

    steps = data["steps"]
    board = 100.0
    sun_x, sun_y, sun_r = 50.0, 50.0, 10.0

    print(f"Replay: {path.name}  ({len(steps)} steps)")

    # Track fleets across steps
    fleet_last_seen: dict[int, tuple[int, float, float, float, int, float, int]] = {}
    # fid -> (step, x, y, angle, from_pid, ships, owner)
    fleet_births: dict[int, int] = {}
    fleet_deaths: list[dict] = []

    for step_idx in range(len(steps)):
        obs = steps[step_idx][0]["observation"]
        fleets = obs.get("fleets", [])
        planets = obs.get("planets", [])
        curr_fids = set()

        for f in fleets:
            fid = f[0]
            curr_fids.add(fid)
            fleet_last_seen[fid] = (step_idx, f[2], f[3], f[4], f[5], f[6], f[1])
            if fid not in fleet_births:
                fleet_births[fid] = step_idx

        # Detect deaths — fleets that were in previous step but not in current
        for fid, info in list(fleet_last_seen.items()):
            if fid not in curr_fids and info[0] == step_idx - 1:
                last_step, lx, ly, angle, from_pid, ships, owner = info
                fleet_deaths.append({
                    "fid": fid, "birth_step": fleet_births[fid],
                    "death_step": step_idx, "last_x": lx, "last_y": ly,
                    "angle": angle, "from_pid": from_pid, "ships": ships,
                    "owner": owner,
                })
                del fleet_last_seen[fid]

    # Classify each death
    bounds_misses = []
    sun_hits = []
    planet_hits = []

    for d in fleet_deaths:
        lx, ly = d["last_x"], d["last_y"]
        angle = d["angle"]
        ships = d["ships"]

        speed_raw = 1.0 + (6.0 - 1.0) * (math.log(max(ships, 1.0)) / math.log(1000.0)) ** 1.5
        speed = max(1.0, min(6.0, speed_raw))
        nx = lx + math.cos(angle) * speed
        ny = ly + math.sin(angle) * speed

        goes_oob = nx < 0 or nx > board or ny < 0 or ny > board

        # Sun check on segment
        def pt_seg_dist_sq(px, py, ax, ay, bx, by):
            ddx, ddy = bx - ax, by - ay
            if ddx == 0 and ddy == 0:
                return (px - ax)**2 + (py - ay)**2
            t = max(0, min(1, ((px - ax)*ddx + (py - ay)*ddy) / (ddx*ddx + ddy*ddy)))
            cx, cy = ax + t*ddx, ay + t*ddy
            return (px - cx)**2 + (py - cy)**2

        sun_d2 = pt_seg_dist_sq(sun_x, sun_y, lx, ly, nx, ny)
        hits_sun = sun_d2 < sun_r * sun_r

        if goes_oob and not hits_sun:
            d["type"] = "bounds_miss"
            bounds_misses.append(d)
        elif hits_sun:
            d["type"] = "sun_miss"
            sun_hits.append(d)
        else:
            d["type"] = "planet_hit"
            planet_hits.append(d)

    total = len(fleet_deaths)
    print(f"  Total fleet deaths: {total}")
    print(f"  Planet hits:  {len(planet_hits):4d}  ({len(planet_hits)/max(total,1)*100:.1f}%)")
    print(f"  BOUNDS MISS:  {len(bounds_misses):4d}  ({len(bounds_misses)/max(total,1)*100:.1f}%)")
    print(f"  Sun hits:     {len(sun_hits):4d}  ({len(sun_hits)/max(total,1)*100:.1f}%)")

    # Group misses by owner
    by_owner: dict[int, list[dict]] = defaultdict(list)
    for m in bounds_misses:
        by_owner[m["owner"]].append(m)
    for owner, ms in sorted(by_owner.items()):
        print(f"\n  Player {owner} bounds misses: {len(ms)}")

    if bounds_misses:
        # Look up planet info at step 0 for context
        initial_planets = steps[0][0]["observation"].get("planets", [])
        planet_info = {}
        for p in initial_planets:
            pid = p[0]
            planet_info[pid] = {
                "id": pid, "owner": p[1], "x": p[2], "y": p[3],
                "radius": p[4], "ships": p[5], "production": p[6],
            }

        print(f"\n  --- BOUNDS MISS DETAILS (first 30) ---")
        for m in bounds_misses[:30]:
            src = planet_info.get(m["from_pid"], {})
            src_r = src.get("radius", "?")
            src_prod = src.get("production", "?")
            print(
                f"    fleet {m['fid']:3d}: player={m['owner']} born={m['birth_step']:3d} "
                f"died={m['death_step']:3d} "
                f"last=({m['last_x']:.1f},{m['last_y']:.1f}) "
                f"angle={math.degrees(m['angle']):.1f}° "
                f"ships={m['ships']:.0f} speed={1+5*(math.log(max(m['ships'],1))/math.log(1000))**1.5:.2f} "
                f"from_pid={m['from_pid']}(r={src_r},prod={src_prod}) "
                f"lifetime={m['death_step']-m['birth_step']}steps"
            )

    # For bounds misses, analyze the target — what was the fleet aimed at?
    # We can try to find which enemy planet was closest to the fleet's trajectory
    if bounds_misses:
        print(f"\n  --- TRAJECTORY ANALYSIS (bounds misses) ---")
        for m in bounds_misses[:15]:
            death_step = m["death_step"]
            if death_step >= len(steps):
                continue
            obs_at_death = steps[death_step][0]["observation"]
            planets_at_death = obs_at_death.get("planets", [])
            lx, ly, angle = m["last_x"], m["last_y"], m["angle"]
            dx, dy = math.cos(angle), math.sin(angle)

            # Find closest planet to the trajectory line
            closest_dist = 9999
            closest_pid = -1
            closest_r = 0.0
            for p in planets_at_death:
                px, py, pr = p[2], p[3], p[4]
                # Distance from planet center to the line (lx,ly) + t*(dx,dy)
                t = max(0, (px - lx)*dx + (py - ly)*dy)
                cx, cy = lx + t*dx, ly + t*dy
                d = math.hypot(px - cx, py - cy)
                if d < closest_dist:
                    closest_dist = d
                    closest_pid = p[0]
                    closest_r = pr
            pi = planet_info.get(closest_pid, {})
            print(
                f"    fleet {m['fid']:3d}: nearest planet to trajectory = "
                f"pid={closest_pid} (r={closest_r:.2f}, prod={pi.get('production','?')}) "
                f"miss_dist={closest_dist:.2f}"
            )


def analyze_viewer_replay(path: Path) -> None:
    with open(path, "r") as f:
        data = json.load(f)

    frames = data.get("frames", [])
    config = data.get("config", {})
    board = config.get("boardSize", 100.0)
    sun_x = config.get("sunX", 50.0)
    sun_y = config.get("sunY", 50.0)
    sun_r = config.get("sunRadius", 10.0)

    print(f"Replay: {path.name}  ({len(frames)} frames)")

    fleet_last_seen: dict[int, tuple[int, float, float, float, float, int]] = {}
    fleet_births: dict[int, int] = {}
    fleet_deaths: list[dict] = []

    for frame_idx, frame in enumerate(frames):
        fleets = frame.get("fleets", [])
        curr_fids = set()
        for f in fleets:
            fid = f.get("id", f.get("fleet_id", -1))
            curr_fids.add(fid)
            fleet_last_seen[fid] = (
                frame_idx, f.get("x", 0), f.get("y", 0),
                f.get("angle", 0), f.get("ships", 0),
                f.get("fromPlanetId", f.get("from_planet_id", -1)),
            )
            if fid not in fleet_births:
                fleet_births[fid] = frame_idx

        for fid, info in list(fleet_last_seen.items()):
            if fid not in curr_fids and info[0] == frame_idx - 1:
                _, lx, ly, angle, ships, from_pid = info
                speed_raw = 1.0 + 5.0 * (math.log(max(ships, 1)) / math.log(1000)) ** 1.5
                speed = max(1.0, min(6.0, speed_raw))
                nx = lx + math.cos(angle) * speed
                ny = ly + math.sin(angle) * speed
                goes_oob = nx < 0 or nx > board or ny < 0 or ny > board

                fleet_deaths.append({
                    "fid": fid, "birth": fleet_births[fid], "death": frame_idx,
                    "last_x": lx, "last_y": ly, "angle": angle, "ships": ships,
                    "from_pid": from_pid, "goes_oob": goes_oob,
                    "speed": speed,
                })
                del fleet_last_seen[fid]

    bounds_misses = [d for d in fleet_deaths if d["goes_oob"]]
    total = len(fleet_deaths)
    print(f"  Total fleet deaths: {total}")
    print(f"  Bounds misses: {len(bounds_misses)} ({len(bounds_misses)/max(total,1)*100:.1f}%)")

    if bounds_misses:
        print(f"\n  --- BOUNDS MISSES ---")
        for m in bounds_misses[:30]:
            print(
                f"    fleet {m['fid']:3d}: born={m['birth']:3d} died={m['death']:3d} "
                f"last=({m['last_x']:.1f},{m['last_y']:.1f}) "
                f"angle={math.degrees(m['angle']):.1f}° "
                f"ships={m['ships']:.0f} speed={m['speed']:.2f} "
                f"from_pid={m['from_pid']} "
                f"lifetime={m['death']-m['birth']}steps"
            )


if __name__ == "__main__":
    for path_str in sys.argv[1:]:
        p = Path(path_str)
        if not p.exists():
            print(f"Not found: {p}")
            continue
        with open(p) as f:
            data = json.load(f)
        if "steps" in data:
            analyze_kaggle_replay(p)
        elif "frames" in data:
            analyze_viewer_replay(p)
        else:
            print(f"Unknown format: {list(data.keys())[:10]}")
        print()
