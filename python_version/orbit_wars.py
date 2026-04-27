import json
import math
from collections import namedtuple
from os import path
import random

import numpy as np

# Named tuples for agent convenience.
# Planets and fleets share a common [id, owner, x, y, ...] prefix.
Planet = namedtuple(
    "Planet", ["id", "owner", "x", "y", "radius", "ships", "production"]
)
Fleet = namedtuple(
    "Fleet", ["id", "owner", "x", "y", "angle", "from_planet_id", "ships"]
)

# Constants
BOARD_SIZE = 100.0
CENTER = BOARD_SIZE / 2.0
SUN_RADIUS = 10.0
ROTATION_RADIUS_LIMIT = 50.0
COMET_RADIUS = 1.0
COMET_PRODUCTION = 1
PLANET_CLEARANCE = 7
MIN_PLANET_GROUPS = 5
MAX_PLANET_GROUPS = 10
MIN_STATIC_GROUPS = 3
COMET_SPAWN_STEPS = [50, 150, 250, 350, 450]


def distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def point_to_segment_distance(p, v, w):
    """Minimum distance from point p to line segment v-w."""
    l2 = (v[0] - w[0]) ** 2 + (v[1] - w[1]) ** 2
    if l2 == 0.0:
        return distance(p, v)
    t = max(
        0, min(1, ((p[0] - v[0]) * (w[0] - v[0]) + (p[1] - v[1]) * (w[1] - v[1])) / l2)
    )
    projection = (v[0] + t * (w[0] - v[0]), v[1] + t * (w[1] - v[1]))
    return distance(p, projection)


def _seg_dists_to_points(ax, ay, bx, by, points_x, points_y):
    """Distance from each of N points to a single segment (a,b).

    ax, ay, bx, by: scalars.  points_x/y: (N,) arrays.  Returns: (N,) array.
    Equivalent to calling point_to_segment_distance(point_i, (ax,ay), (bx,by))
    for each i, but without the Python-level loop.
    """
    dx = bx - ax
    dy = by - ay
    l2 = dx * dx + dy * dy
    if l2 == 0.0:
        return np.hypot(points_x - ax, points_y - ay)
    t = ((points_x - ax) * dx + (points_y - ay) * dy) / l2
    np.clip(t, 0.0, 1.0, out=t)
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return np.hypot(points_x - proj_x, points_y - proj_y)


def _segs_to_points_matrix(seg_ax, seg_ay, seg_bx, seg_by, pts_x, pts_y):
    """For each of N segments and M points, return the (N,M) distance matrix.

    seg_*: (N,) arrays (segment endpoints).  pts_*: (M,) arrays.
    Matches point_to_segment_distance exactly, including the l2==0 case.
    """
    ax = seg_ax[:, None]                      # (N, 1)
    ay = seg_ay[:, None]
    dx = (seg_bx - seg_ax)[:, None]           # (N, 1)
    dy = (seg_by - seg_ay)[:, None]
    l2 = dx * dx + dy * dy                    # (N, 1)
    denom = np.where(l2 == 0.0, 1.0, l2)
    px = pts_x[None, :]                       # (1, M)
    py = pts_y[None, :]
    t = ((px - ax) * dx + (py - ay) * dy) / denom       # (N, M)
    np.clip(t, 0.0, 1.0, out=t)
    proj_x = ax + t * dx                      # (N, M)
    proj_y = ay + t * dy
    return np.hypot(px - proj_x, py - proj_y)


def generate_planets():
    planets = []
    num_q1 = random.randint(MIN_PLANET_GROUPS, MAX_PLANET_GROUPS)
    id_counter = 0

    # Phase 1: Generate 3 guaranteed static planet groups using polar coordinates.
    # Sample within the circular region where orbital_radius + r >= ROTATION_RADIUS_LIMIT.
    static_groups = 0
    for _ in range(5000):
        if static_groups >= MIN_STATIC_GROUPS:
            break
        prod = random.randint(1, 5)
        r = 1 + math.log(prod)
        angle = random.uniform(0, math.pi / 2)  # Q1 angle from center
        min_orbital = ROTATION_RADIUS_LIMIT - r
        # Max orbital radius constrained by board edges
        max_orbital = (BOARD_SIZE - CENTER - r) / max(math.cos(angle), math.sin(angle))
        if min_orbital > max_orbital:
            continue
        orbital_r = random.uniform(min_orbital, max_orbital)
        x = CENTER + orbital_r * math.cos(angle)
        y = CENTER + orbital_r * math.sin(angle)

        # Verify board bounds for all four symmetric copies
        if x + r > BOARD_SIZE or x - r < 0 or y + r > BOARD_SIZE or y - r < 0:
            continue
        if (BOARD_SIZE - x) - r < 0 or (BOARD_SIZE - y) - r < 0:
            continue
        # Ensure symmetric copies don't overlap: Q1 must be far enough from axes
        if (x - CENTER) < r + 5 or (y - CENTER) < r + 5:
            continue

        ships = min(random.randint(5, 99), random.randint(5, 99))
        temp_planets = [
            [id_counter, -1, x, y, r, ships, prod],
            [id_counter + 1, -1, BOARD_SIZE - x, y, r, ships, prod],
            [id_counter + 2, -1, x, BOARD_SIZE - y, r, ships, prod],
            [id_counter + 3, -1, BOARD_SIZE - x, BOARD_SIZE - y, r, ships, prod],
        ]

        # Check overlap with existing planets
        valid = True
        for tp in temp_planets:
            for p in planets:
                if distance((p[2], p[3]), (tp[2], tp[3])) < p[4] + tp[4] + PLANET_CLEARANCE:
                    valid = False
                    break
            if not valid:
                break

        if valid:
            planets.extend(temp_planets)
            id_counter += 4
            static_groups += 1

    # Phase 1.5: Generate one guaranteed orbiting group on the y=x diagonal.
    # In 4p games, starting on an orbiting planet is only fair when all 4
    # copies are evenly spaced (π/2 apart). The y=x diagonal (angle=π/4)
    # gives exactly this: copies at π/4, 3π/4, 5π/4, 7π/4.
    for _ in range(1000):
        prod = random.randint(1, 5)
        r = 1 + math.log(prod)
        min_orbital = SUN_RADIUS + r + 10
        max_orbital = ROTATION_RADIUS_LIMIT - r
        if min_orbital >= max_orbital:
            continue
        orbital_r = random.uniform(min_orbital, max_orbital)
        x = CENTER + orbital_r * math.cos(math.pi / 4)
        y = CENTER + orbital_r * math.sin(math.pi / 4)

        ships = min(random.randint(5, 99), random.randint(5, 99))
        temp_planets = [
            [id_counter, -1, x, y, r, ships, prod],
            [id_counter + 1, -1, BOARD_SIZE - x, y, r, ships, prod],
            [id_counter + 2, -1, x, BOARD_SIZE - y, r, ships, prod],
            [id_counter + 3, -1, BOARD_SIZE - x, BOARD_SIZE - y, r, ships, prod],
        ]

        valid = True
        for tp in temp_planets:
            tp_orbital = distance((tp[2], tp[3]), (CENTER, CENTER))
            for p in planets:
                p_orbital = distance((p[2], p[3]), (CENTER, CENTER))
                p_is_static = p_orbital + p[4] >= ROTATION_RADIUS_LIMIT

                if distance((p[2], p[3]), (tp[2], tp[3])) < p[4] + tp[4] + PLANET_CLEARANCE:
                    valid = False
                    break

                # Orbiting vs static cross-check
                if p_is_static:
                    if abs(tp_orbital - p_orbital) < tp[4] + p[4] + PLANET_CLEARANCE:
                        valid = False
                        break
            if not valid:
                break

        if valid:
            planets.extend(temp_planets)
            id_counter += 4
            break

    # Phase 2: Fill remaining planet groups with the normal random loop.
    attempts = 0
    max_attempts = 5000
    has_orbiting = False

    while len(planets) < num_q1 * 4 or (not has_orbiting and attempts < max_attempts):
        attempts += 1
        if attempts >= max_attempts:
            break
        prod = random.randint(1, 5)
        r = 1 + math.log(prod)
        x = random.uniform(CENTER + 15, BOARD_SIZE - r - 5)
        y = random.uniform(CENTER + 15, BOARD_SIZE - r - 5)

        orbital_radius = distance((x, y), (CENTER, CENTER))

        # Reject if too close to sun
        if orbital_radius < SUN_RADIUS + r + 10:
            continue

        # Reject if planet body would extend past board edge during rotation
        if orbital_radius + r >= ROTATION_RADIUS_LIMIT:
            # Planet is static (won't rotate), just check it stays on board
            if x + r > BOARD_SIZE or x - r < 0 or y + r > BOARD_SIZE or y - r < 0:
                continue

        valid = True
        ships = random.randint(5, 30)
        temp_planets = [
            [id_counter, -1, x, y, r, ships, prod],
            [id_counter + 1, -1, BOARD_SIZE - x, y, r, ships, prod],
            [id_counter + 2, -1, x, BOARD_SIZE - y, r, ships, prod],
            [id_counter + 3, -1, BOARD_SIZE - x, BOARD_SIZE - y, r, ships, prod],
        ]

        for tp in temp_planets:
            tp_orbital = distance((tp[2], tp[3]), (CENTER, CENTER))
            tp_is_rotating = tp_orbital + tp[4] < ROTATION_RADIUS_LIMIT

            for p in planets:
                p_orbital = distance((p[2], p[3]), (CENTER, CENTER))
                p_is_rotating = p_orbital + p[4] < ROTATION_RADIUS_LIMIT

                # Standard initial distance check
                if distance((p[2], p[3]), (tp[2], tp[3])) < p[4] + tp[4] + PLANET_CLEARANCE:
                    valid = False
                    break

                # Cross-check: one rotating, one static -> min distance over
                # full rotation is |orbital_radius_1 - orbital_radius_2|
                if tp_is_rotating != p_is_rotating:
                    if abs(tp_orbital - p_orbital) < tp[4] + p[4] + PLANET_CLEARANCE:
                        valid = False
                        break

            if not valid:
                break

        if valid:
            if orbital_radius + r < ROTATION_RADIUS_LIMIT:
                has_orbiting = True
            planets.extend(temp_planets)
            id_counter += 4

    return planets


def generate_comet_paths(
    initial_planets,
    angular_velocity,
    spawn_step,
    comet_planet_ids=None,
    comet_speed=4.0,
):
    """Generate 4 symmetric elliptical orbit paths for extra-solar objects.

    Returns list of 4 paths (one per quadrant symmetry), each path a list
    of [x, y] positions at comet_speed units/turn.  Returns None on failure.
    """
    if comet_planet_ids is None:
        comet_planet_ids = set()
    else:
        comet_planet_ids = set(comet_planet_ids)

    # Hoisted: planet classification doesn't change across retry attempts.
    static_px_list, static_py_list, static_pr_list = [], [], []
    orb_px_list,    orb_py_list,    orb_pr_list    = [], [], []
    for planet in initial_planets:
        if planet[0] in comet_planet_ids:
            continue
        pr = math.hypot(planet[2] - CENTER, planet[3] - CENTER)
        if pr + planet[4] < ROTATION_RADIUS_LIMIT:
            orb_px_list.append(planet[2])
            orb_py_list.append(planet[3])
            orb_pr_list.append(planet[4])
        else:
            static_px_list.append(planet[2])
            static_py_list.append(planet[3])
            static_pr_list.append(planet[4])
    static_px = np.array(static_px_list, dtype=np.float64)
    static_py = np.array(static_py_list, dtype=np.float64)
    static_pr = np.array(static_pr_list, dtype=np.float64)
    orb_px = np.array(orb_px_list, dtype=np.float64)
    orb_py = np.array(orb_py_list, dtype=np.float64)
    orb_pr = np.array(orb_pr_list, dtype=np.float64)
    # Pre-compute orbiting-planet invariants.
    if orb_px.size:
        orb_r = np.hypot(orb_px - CENTER, orb_py - CENTER)
        orb_init_angle = np.arctan2(orb_py - CENTER, orb_px - CENTER)
    else:
        orb_r = orb_init_angle = None

    for _ in range(300):
        # Highly eccentric ellipse with sun at one focus
        e = random.uniform(0.75, 0.93)
        a = random.uniform(60, 150)
        perihelion = a * (1 - e)
        if perihelion < SUN_RADIUS + COMET_RADIUS:
            continue

        b = a * math.sqrt(1 - e**2)
        c_val = a * e
        # Orientation: perihelion direction from sun (keep in Q4 quadrant)
        phi = random.uniform(math.pi / 6, math.pi / 3)

        # Dense sample around perihelion half of orbit.
        # Vectorized: ~60x faster than the Python loop on 5000 points.
        num = 5000
        t = 0.3 * math.pi + 1.4 * math.pi * np.arange(num) / (num - 1)
        ex = c_val + a * np.cos(t)
        ey = b * np.sin(t)
        cos_phi = math.cos(phi)
        sin_phi = math.sin(phi)
        dense_x = CENTER + ex * cos_phi - ey * sin_phi
        dense_y = CENTER + ex * sin_phi + ey * cos_phi

        # Re-sample at constant comet_speed arc-length intervals.
        # Original: walk dense in order, append whenever cumulative distance
        # crosses the next multiple of comet_speed. Vectorized equivalent:
        # build cumulative arc-length, then use searchsorted.
        seg = np.hypot(np.diff(dense_x), np.diff(dense_y))
        cumlen = np.empty(num)
        cumlen[0] = 0.0
        np.cumsum(seg, out=cumlen[1:])
        max_len = cumlen[-1]
        if max_len < comet_speed:
            path_idx = np.array([0], dtype=np.int64)
        else:
            num_samples = int(max_len // comet_speed)
            targets = comet_speed * np.arange(1, num_samples + 1, dtype=np.float64)
            idxs = np.searchsorted(cumlen, targets, side="left")
            path_idx = np.concatenate(([0], idxs))
        path_x = dense_x[path_idx]
        path_y = dense_y[path_idx]

        # Extract contiguous on-board segment (first-to-last on-board index).
        on_board = (path_x >= 0) & (path_x <= BOARD_SIZE) & \
                   (path_y >= 0) & (path_y <= BOARD_SIZE)
        if not on_board.any():
            continue
        board_start = int(np.argmax(on_board))
        board_end = len(on_board) - 1 - int(np.argmax(on_board[::-1]))
        visible_len = board_end - board_start + 1
        if not (5 <= visible_len <= 40):
            continue
        vx = path_x[board_start:board_end + 1]
        vy = path_y[board_start:board_end + 1]
        visible = list(zip(vx.tolist(), vy.tolist()))

        # Build 4 symmetric paths
        paths = [
            [[x, y] for x, y in visible],
            [[BOARD_SIZE - x, y] for x, y in visible],
            [[x, BOARD_SIZE - y] for x, y in visible],
            [[BOARD_SIZE - x, BOARD_SIZE - y] for x, y in visible],
        ]

        # Separate planets into static and orbiting (exclude other comets).
        # Classification already hoisted above the attempt loop.

        # Vectorized collision checks. All checks are "does ANY of these
        # conditions fail?" so early-break Python was equivalent to any().
        vx_arr = vx                                 # from on-board slice above
        vy_arr = vy
        V = vx_arr.size

        # Sun check
        sun_d2 = (vx_arr - CENTER) ** 2 + (vy_arr - CENTER) ** 2
        if np.any(sun_d2 < (SUN_RADIUS + COMET_RADIUS) ** 2):
            continue

        # 4 symmetric points per comet position: shape (V, 4)
        sym_x = np.column_stack([
            vx_arr, BOARD_SIZE - vx_arr, vx_arr,            BOARD_SIZE - vx_arr,
        ])
        sym_y = np.column_stack([
            vy_arr, vy_arr,            BOARD_SIZE - vy_arr, BOARD_SIZE - vy_arr,
        ])
        buf = COMET_RADIUS + 0.5

        # Static planets: (V, 4, S) distance^2 < (radius + buf)^2
        if static_px.size:
            dxs = sym_x[:, :, None] - static_px[None, None, :]
            dys = sym_y[:, :, None] - static_py[None, None, :]
            d2 = dxs * dxs + dys * dys
            if np.any(d2 < (static_pr + buf) ** 2):
                continue

        # Orbiting planets: positions change with game_step = spawn_step-1 + k.
        if orb_px.size:
            game_steps = np.arange(V, dtype=np.float64) + (spawn_step - 1)
            cur_angle = orb_init_angle[None, :] + angular_velocity * game_steps[:, None]
            opx = CENTER + orb_r[None, :] * np.cos(cur_angle)      # (V, O)
            opy = CENTER + orb_r[None, :] * np.sin(cur_angle)
            # (V, 4, O)
            dxo = sym_x[:, :, None] - opx[:, None, :]
            dyo = sym_y[:, :, None] - opy[:, None, :]
            d2 = dxo * dxo + dyo * dyo
            if np.any(d2 < (orb_pr + COMET_RADIUS) ** 2):
                continue

        # All collision checks passed.
        return paths
    return None


def interpreter(state, env):
    configuration = env.configuration
    num_agents = len(state)
    obs0 = state[0].observation

    if env.done:
        return state

    # Initialize game state if not already done
    if not hasattr(obs0, "planets") or not obs0.planets:
        angular_velocity = random.uniform(0.025, 0.05)
        obs0.angular_velocity = angular_velocity
        obs0.planets = generate_planets()
        obs0.initial_planets = [p.copy() for p in obs0.planets]
        obs0.fleets = []
        obs0.next_fleet_id = 0
        obs0.comets = []
        obs0.comet_planet_ids = []

        # Assign home planets — pick a random symmetric group of 4
        num_groups = len(obs0.planets) // 4
        if num_groups > 0:
            home_group = random.randint(0, num_groups - 1)
            base = home_group * 4

            if num_agents == 4:
                # In 4p, orbiting planets introduce asymmetry unless on the
                # y=x diagonal (where all 4 copies stay evenly spaced under
                # rotation). If the randomly picked group is orbiting,
                # redirect to the diagonal orbiting group.
                q1 = obs0.planets[base]
                orb_r = distance((q1[2], q1[3]), (CENTER, CENTER))
                if orb_r + q1[4] < ROTATION_RADIUS_LIMIT:
                    # Find the diagonal group (Q1 planet where x ≈ y)
                    for g in range(num_groups):
                        gb = g * 4
                        gp = obs0.planets[gb]
                        g_orb = distance((gp[2], gp[3]), (CENTER, CENTER))
                        if g_orb + gp[4] < ROTATION_RADIUS_LIMIT:
                            if abs((gp[2] - CENTER) - (gp[3] - CENTER)) < 0.01:
                                home_group = g
                                base = gb
                                break

            if num_agents == 2:
                obs0.planets[base][1] = 0  # Q1
                obs0.planets[base][5] = 10
                obs0.planets[base + 3][1] = 1  # Q4
                obs0.planets[base + 3][5] = 10
            elif num_agents == 4:
                for j in range(4):
                    obs0.planets[base + j][1] = j
                    obs0.planets[base + j][5] = 10

        for i in range(num_agents):
            state[i].observation.player = i
            if i > 0:
                state[i].observation.angular_velocity = obs0.angular_velocity
                state[i].observation.planets = obs0.planets
                state[i].observation.initial_planets = obs0.initial_planets
                state[i].observation.fleets = obs0.fleets
                state[i].observation.next_fleet_id = obs0.next_fleet_id
                state[i].observation.comets = obs0.comets
                state[i].observation.comet_planet_ids = obs0.comet_planet_ids

        return state

    # Remove expired comets before fleet launch so agents can't act on them
    expired_comet_pids = []
    for group in obs0.comets:
        idx = group["path_index"]
        for i, pid in enumerate(group["planet_ids"]):
            if idx >= len(group["paths"][i]):
                expired_comet_pids.append(pid)
    if expired_comet_pids:
        expired_set = set(expired_comet_pids)
        obs0.planets = [p for p in obs0.planets if p[0] not in expired_set]
        obs0.initial_planets = [
            p for p in obs0.initial_planets if p[0] not in expired_set
        ]
        obs0.comet_planet_ids = [
            pid for pid in obs0.comet_planet_ids if pid not in expired_set
        ]
        for group in obs0.comets:
            group["planet_ids"] = [
                pid for pid in group["planet_ids"] if pid not in expired_set
            ]
        obs0.comets = [g for g in obs0.comets if g["planet_ids"]]

    # Spawn extra-solar comets at designated steps
    step = get(obs0, "step", 0)
    comet_speed = configuration.cometSpeed
    if (step + 1) in COMET_SPAWN_STEPS:
        comet_paths = generate_comet_paths(
            obs0.initial_planets,
            obs0.angular_velocity,
            step + 1,
            obs0.comet_planet_ids,
            comet_speed,
        )
        if comet_paths:
            next_id = max(p[0] for p in obs0.planets) + 1
            comet_ships = min(
                random.randint(1, 99),
                random.randint(1, 99),
                random.randint(1, 99),
                random.randint(1, 99),
            )
            group = {"planet_ids": [], "paths": comet_paths, "path_index": -1}
            for i, p_path in enumerate(comet_paths):
                pid = next_id + i
                group["planet_ids"].append(pid)
                obs0.comet_planet_ids.append(pid)
                # Start off-board; first advancement will place at path[0]
                planet = [
                    pid,
                    -1,
                    -99,
                    -99,
                    COMET_RADIUS,
                    comet_ships,
                    COMET_PRODUCTION,
                ]
                obs0.planets.append(planet)
                obs0.initial_planets.append(planet[:])
            obs0.comets.append(group)

    # 0. Fleet Launch
    # Build an id -> planet dict for O(1) lookups (planet list has just been
    # updated by expired-comet removal and new-comet spawn above).
    planet_by_id = {p[0]: p for p in obs0.planets}

    def process_moves(player_id, action):
        if not action or not isinstance(action, list):
            return
        for move in action:
            if len(move) != 3:
                continue
            from_id, angle, ships = move
            ships = int(ships)  # Sanitize to integer

            from_planet = planet_by_id.get(from_id)

            if from_planet and from_planet[1] == player_id:
                if from_planet[5] >= ships and ships > 0:
                    if len(obs0.fleets) >= 200:
                        continue
                    from_planet[5] -= ships
                    # Start fleet just outside the planet so it doesn't
                    # immediately collide with its origin.
                    start_x = from_planet[2] + math.cos(angle) * (from_planet[4] + 0.1)
                    start_y = from_planet[3] + math.sin(angle) * (from_planet[4] + 0.1)
                    obs0.fleets.append(
                        [
                            obs0.next_fleet_id,
                            player_id,
                            start_x,
                            start_y,
                            angle,
                            from_id,
                            ships,
                        ]
                    )
                    obs0.next_fleet_id += 1

    for i in range(num_agents):
        process_moves(i, state[i].action)

    # 1. Production
    for planet in obs0.planets:
        if planet[1] != -1:
            planet[5] += planet[6]

    # 2. Fleet Movement (with continuous collision detection)
    # Speed scales with fleet size: 1 ship = 1/turn, max = shipSpeed (default 6)
    max_speed = configuration.shipSpeed
    fleets_to_remove = []
    removed_ids = set()          # mirrors fleets_to_remove for O(1) membership
    combat_lists = {p[0]: [] for p in obs0.planets}

    if obs0.fleets:
        N = len(obs0.fleets)
        fleets = obs0.fleets
        # Pack fleet state into numpy arrays (one pass).
        fx = np.empty(N, dtype=np.float64)
        fy = np.empty(N, dtype=np.float64)
        ang = np.empty(N, dtype=np.float64)
        ships_arr = np.empty(N, dtype=np.float64)
        for i, f in enumerate(fleets):
            fx[i] = f[2]
            fy[i] = f[3]
            ang[i] = f[4]
            ships_arr[i] = f[6]

        _LOG_1000 = math.log(1000)
        speeds = 1.0 + (max_speed - 1.0) * (np.log(ships_arr) / _LOG_1000) ** 1.5
        np.minimum(speeds, max_speed, out=speeds)

        old_x = fx                              # rename for readability
        old_y = fy
        new_x = old_x + np.cos(ang) * speeds
        new_y = old_y + np.sin(ang) * speeds

        # Write new positions back into the fleet list objects.
        for i, f in enumerate(fleets):
            f[2] = float(new_x[i])
            f[3] = float(new_y[i])

        # Bounds and sun checks (vectorized).
        out_of_bounds = (new_x < 0) | (new_x > BOARD_SIZE) | \
                        (new_y < 0) | (new_y > BOARD_SIZE)

        # Sun distance: segment (old->new) vs the single sun point.
        # Hand-inline — one scalar point, N segments, no broadcast needed.
        sdx = new_x - old_x
        sdy = new_y - old_y
        sl2 = sdx * sdx + sdy * sdy
        denom = np.where(sl2 == 0.0, 1.0, sl2)
        st = ((CENTER - old_x) * sdx + (CENTER - old_y) * sdy) / denom
        np.clip(st, 0.0, 1.0, out=st)
        spx = old_x + st * sdx
        spy = old_y + st * sdy
        sun_dists = np.hypot(spx - CENTER, spy - CENTER)
        hits_sun = sun_dists < SUN_RADIUS

        # Fleet-vs-planet collision: (N_fleets, N_planets) matrix, then pick
        # the first planet hit per fleet (matching original break-on-first).
        alive_for_planets = ~(out_of_bounds | hits_sun)
        if obs0.planets and alive_for_planets.any():
            M = len(obs0.planets)
            px = np.empty(M, dtype=np.float64)
            py = np.empty(M, dtype=np.float64)
            pr = np.empty(M, dtype=np.float64)
            for j, pl in enumerate(obs0.planets):
                px[j] = pl[2]
                py[j] = pl[3]
                pr[j] = pl[4]
            D = _segs_to_points_matrix(old_x, old_y, new_x, new_y, px, py)
            collides = D < pr[None, :]
            collides[~alive_for_planets, :] = False
            any_hit = collides.any(axis=1)
            first_hit = collides.argmax(axis=1)     # valid only where any_hit
        else:
            any_hit = np.zeros(N, dtype=bool)
            first_hit = np.zeros(N, dtype=np.int64)

        # Walk fleets once to populate fleets_to_remove / combat_lists,
        # preserving the original iteration order.
        for i, f in enumerate(fleets):
            if out_of_bounds[i] or hits_sun[i]:
                fleets_to_remove.append(f)
                removed_ids.add(f[0])
            elif any_hit[i]:
                planet_id = obs0.planets[int(first_hit[i])][0]
                combat_lists[planet_id].append(f)
                fleets_to_remove.append(f)
                removed_ids.add(f[0])

    # 3. Planet Movement & Sweep
    angular_velocity = obs0.angular_velocity
    step = get(obs0, "step", 1)
    comet_pid_set = set(obs0.comet_planet_ids)
    initial_by_id = {p[0]: p for p in obs0.initial_planets}

    # Cache fleet positions as arrays once; sweep_fleets reads current
    # positions (fleets have already moved at this point).
    _fleets = obs0.fleets
    if _fleets:
        _fx = np.fromiter((f[2] for f in _fleets), dtype=np.float64, count=len(_fleets))
        _fy = np.fromiter((f[3] for f in _fleets), dtype=np.float64, count=len(_fleets))
    else:
        _fx = _fy = None

    def sweep_fleets(planet, old_pos, new_pos):
        """Check if any fleet is caught by a planet moving from old to new."""
        if old_pos == new_pos or not _fleets:
            return
        # Vectorized: distance from every fleet point to the planet's segment.
        dists = _seg_dists_to_points(
            old_pos[0], old_pos[1], new_pos[0], new_pos[1], _fx, _fy
        )
        mask = dists < planet[4]
        if not mask.any():
            return
        pid = planet[0]
        lst = combat_lists[pid]
        for i in np.flatnonzero(mask):
            f = _fleets[int(i)]
            if f[0] in removed_ids:
                continue
            lst.append(f)
            fleets_to_remove.append(f)
            removed_ids.add(f[0])

    # Regular planet rotation — batched. Compute each planet's new position,
    # then run ONE _segs_to_points_matrix call for all rotating planets'
    # sweeps, instead of calling sweep_fleets once per planet.
    #
    # Collect old/new positions and radii for all non-comet planets that have
    # an initial counterpart. Only the "rotating" subset contributes to the
    # sweep matrix.
    _planets_list = obs0.planets
    N_p = len(_planets_list)
    if N_p:
        p_old_x = np.empty(N_p, dtype=np.float64)
        p_old_y = np.empty(N_p, dtype=np.float64)
        p_new_x = np.empty(N_p, dtype=np.float64)
        p_new_y = np.empty(N_p, dtype=np.float64)
        p_radius = np.empty(N_p, dtype=np.float64)
        p_rotating = np.zeros(N_p, dtype=bool)

        for i, planet in enumerate(_planets_list):
            p_old_x[i] = planet[2]
            p_old_y[i] = planet[3]
            p_radius[i] = planet[4]
            if planet[0] in comet_pid_set:
                # Comet planet: handled in the comet loop below, don't sweep here.
                p_new_x[i] = planet[2]
                p_new_y[i] = planet[3]
                continue
            initial_p = initial_by_id.get(planet[0])
            if not initial_p:
                p_new_x[i] = planet[2]
                p_new_y[i] = planet[3]
                continue
            dx = initial_p[2] - CENTER
            dy = initial_p[3] - CENTER
            r = math.sqrt(dx * dx + dy * dy)
            if r + planet[4] < ROTATION_RADIUS_LIMIT:
                init_angle = math.atan2(dy, dx)
                cur_angle = init_angle + angular_velocity * step
                nx = CENTER + r * math.cos(cur_angle)
                ny = CENTER + r * math.sin(cur_angle)
                planet[2] = nx
                planet[3] = ny
                p_new_x[i] = nx
                p_new_y[i] = ny
                p_rotating[i] = True
            else:
                p_new_x[i] = planet[2]
                p_new_y[i] = planet[3]

        # Batched sweep across all rotating planets.
        rot_idx = np.flatnonzero(p_rotating)
        if rot_idx.size and _fx is not None and _fx.size:
            D = _segs_to_points_matrix(
                p_old_x[rot_idx], p_old_y[rot_idx],
                p_new_x[rot_idx], p_new_y[rot_idx],
                _fx, _fy,
            )  # (R_rot, F)
            collides = D < p_radius[rot_idx][:, None]
            any_hit = collides.any(axis=0)
            if any_hit.any():
                first_row = collides.argmax(axis=0)  # per fleet index
                for j in np.flatnonzero(any_hit):
                    f = _fleets[int(j)]
                    if f[0] in removed_ids:
                        continue
                    planet_idx = int(rot_idx[first_row[j]])
                    pid = _planets_list[planet_idx][0]
                    combat_lists[pid].append(f)
                    fleets_to_remove.append(f)
                    removed_ids.add(f[0])

    # Comet movement along pre-computed paths
    expired_comet_pids = []
    for group in obs0.comets:
        group["path_index"] += 1
        idx = group["path_index"]
        for i, pid in enumerate(group["planet_ids"]):
            planet = planet_by_id.get(pid)
            if planet is None:
                continue
            p_path = group["paths"][i]
            if idx >= len(p_path):
                expired_comet_pids.append(pid)
            else:
                old_pos = (planet[2], planet[3])
                planet[2] = p_path[idx][0]
                planet[3] = p_path[idx][1]
                # Skip sweep on first placement (old_pos is off-board placeholder)
                if old_pos[0] >= 0:
                    sweep_fleets(planet, old_pos, (planet[2], planet[3]))

    # Remove expired comets immediately
    if expired_comet_pids:
        expired_set = set(expired_comet_pids)
        obs0.planets = [p for p in obs0.planets if p[0] not in expired_set]
        obs0.initial_planets = [
            p for p in obs0.initial_planets if p[0] not in expired_set
        ]
        obs0.comet_planet_ids = [
            pid for pid in obs0.comet_planet_ids if pid not in expired_set
        ]
        for group in obs0.comets:
            group["planet_ids"] = [
                pid for pid in group["planet_ids"] if pid not in expired_set
            ]
        obs0.comets = [g for g in obs0.comets if g["planet_ids"]]
        # Rebuild id->planet index after removals so combat resolution sees
        # only surviving planets.
        planet_by_id = {p[0]: p for p in obs0.planets}

    # O(N) set-membership filter replaces O(N * R) list membership.
    obs0.fleets = [f for f in obs0.fleets if f[0] not in removed_ids]

    # 4. Combat Resolution
    for pid, planet_fleets in combat_lists.items():
        planet = planet_by_id.get(pid)
        if not planet or not planet_fleets:
            continue

        # Sum ships per player
        player_ships = {}
        for fleet in planet_fleets:
            owner = fleet[1]
            player_ships[owner] = player_ships.get(owner, 0) + fleet[6]

        if not player_ships:
            continue

        sorted_players = sorted(
            player_ships.items(), key=lambda item: item[1], reverse=True
        )
        top_player, top_ships = sorted_players[0]

        if len(sorted_players) > 1:
            second_ships = sorted_players[1][1]
            survivor_ships = top_ships - second_ships

            if sorted_players[0][1] == sorted_players[1][1]:
                survivor_ships = 0

            survivor_owner = top_player if survivor_ships > 0 else -1
        else:
            survivor_owner = top_player
            survivor_ships = top_ships

        if survivor_ships > 0:
            if planet[1] == survivor_owner:
                planet[5] += survivor_ships
            else:
                planet[5] -= survivor_ships
                if planet[5] < 0:
                    planet[1] = survivor_owner
                    planet[5] = abs(planet[5])

    for i in range(1, num_agents):
        state[i].observation.planets = obs0.planets
        state[i].observation.initial_planets = obs0.initial_planets
        state[i].observation.fleets = obs0.fleets
        state[i].observation.next_fleet_id = obs0.next_fleet_id
        state[i].observation.comets = obs0.comets
        state[i].observation.comet_planet_ids = obs0.comet_planet_ids

    terminated = False
    step = get(obs0, "step", 0)
    if step >= configuration.episodeSteps - 2:
        terminated = True

    alive_players = set()
    for p in obs0.planets:
        if p[1] != -1:
            alive_players.add(p[1])
    for f in obs0.fleets:
        alive_players.add(f[1])

    if len(alive_players) <= 1:
        terminated = True

    if terminated:
        for s in state:
            s.status = "DONE"

        scores = [0] * num_agents
        for p in obs0.planets:
            if p[1] != -1:
                scores[p[1]] += p[5]
        for f in obs0.fleets:
            scores[f[1]] += f[6]

        max_score = max(scores)
        for i in range(num_agents):
            if scores[i] == max_score and max_score > 0:
                state[i].reward = 100
            else:
                state[i].reward = -100

    return state


def get(d, key, default):
    """Helper to get from dict or SimpleNamespace."""
    if isinstance(d, dict):
        return d.get(key, default)
    return getattr(d, key, default)


def renderer(state, env):
    obs = state[0].observation
    out = f"Step {get(obs, 'step', 0)}\n"
    out += "Planets:\n"
    for p in get(obs, "planets", []):
        out += f"  ID: {p[0]}, Owner: {p[1]}, Pos: ({p[2]:.1f}, {p[3]:.1f}), R: {p[4]:.1f}, Ships: {p[5]}, Prod: {p[6]}\n"
    out += "Fleets:\n"
    for f in get(obs, "fleets", []):
        out += f"  ID: {f[0]}, Owner: {f[1]}, Pos: ({f[2]:.1f}, {f[3]:.1f}), Angle: {f[4]:.2f}, Ships: {f[6]}\n"
    return out


dir_path = path.dirname(__file__)
json_path = path.abspath(path.join(dir_path, "orbit_wars.json"))
with open(json_path) as json_file:
    specification = json.load(json_file)


def html_renderer(env, mode):
    # In ipython/notebook mode, use the lightweight single-file JS renderer
    if mode == "ipython":
        js_path = path.abspath(path.join(dir_path, "orbit_wars.js"))
        if path.exists(js_path):
            with open(js_path, encoding="utf-8") as js_file:
                return js_file.read()
    # Default: use the full Vite-built visualizer
    jspath = path.join(dir_path, "visualizer", "default", "dist", "index.html")
    if path.exists(jspath):
        with open(jspath, encoding="utf-8") as f:
            return f.read()
    # Fallback to single-file JS renderer
    js_path = path.abspath(path.join(dir_path, "orbit_wars.js"))
    if path.exists(js_path):
        with open(js_path, encoding="utf-8") as js_file:
            return js_file.read()
    return ""


def random_agent(obs):
    moves = []
    player = obs.get("player", 0)
    # Optimization: direct indexing instead of namedtuple overhead in tight loops
    planets = obs.get("planets", [])
    for p in planets:
        # p[1] is owner, p[5] is ships
        if p[1] == player and p[5] >= 40:
            angle = random.uniform(0, 2 * math.pi)
            ships = int(p[5] // 2)
            moves.append([p[0], angle, ships])
    return moves


def starter_agent(obs):
    moves = []
    player = obs.get("player", 0)
    planets = obs.get("planets", [])

    static_targets = []
    my_planets = []

    # Optimization 1: Single pass filter. 
    # Optimization 2: Use squared distance (R**2) to eliminate math.sqrt
    for p in planets:
        if p[1] == player:
            if p[5] >= 40:  # Only add if ships are enough to matter
                my_planets.append(p)
        else:
            # SQUARED orbital radius
            orbital_r2 = (p[2] - CENTER) ** 2 + (p[3] - CENTER) ** 2
            limit = ROTATION_RADIUS_LIMIT - p[4]
            if limit <= 0 or orbital_r2 >= limit * limit:
                static_targets.append(p)

    if not static_targets or not my_planets:
        return moves

    for mp in my_planets:
        closest_id = None
        closest_x = 0.0
        closest_y = 0.0
        min_dist_sq = float("inf")
        
        m_x, m_y = mp[2], mp[3]

        # Optimization 3: SQUARED distance inner loop. 
        # This loop runs millions of times in 4P games.
        for t in static_targets:
            dist_sq = (m_x - t[2]) ** 2 + (m_y - t[3]) ** 2
            if dist_sq < min_dist_sq:
                min_dist_sq = dist_sq
                closest_id = t[0]
                closest_x = t[2]
                closest_y = t[3]

        if closest_id is not None:
            angle = math.atan2(closest_y - m_y, closest_x - m_x)
            ships = int(mp[5] // 2)
            moves.append([mp[0], angle, ships])

    return moves

def rand_starter_agent(obs):
    if random.random() < 0.5:
        return random_agent(obs)
    else:
        return starter_agent(obs)

def rand_starter_better_agent(obs):
    if random.random() < 0.8:
        return starter_agent(obs)
    else:
        return random_agent(obs)

agents = {"random": random_agent, "starter": starter_agent, "rand_starter": rand_starter_agent, "rand_starter_better": rand_starter_better_agent}
