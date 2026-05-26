"""Physics and routing helpers for Orbit Wars rule agents.

The main primitive is :func:`plan_send`: given a source, target and ship
count, it chooses an angle and simulates the resulting fleet using the same
ordering as the game engine:

  launch -> production -> fleet movement/planet collision -> bounds/sun
  -> rotating planet sweep -> comet movement/sweep.

The implementation is intentionally Python-only so packaged rule agents can
use it directly.
"""

from dataclasses import dataclass, field
import math

from lib.geometry import BOARD_SIZE, SUN_CENTER, SUN_RADIUS

ROTATION_RADIUS_LIMIT = 50.0
DEFAULT_MAX_SHIP_SPEED = 6.0
LAUNCH_CLEARANCE = 0.1


@dataclass(frozen=True)
class SendPlan:
    ok: bool
    angle: float
    eta_turns: float
    impact_point: tuple | None
    target_position: tuple | None
    hit_kind: str | None
    hit_id: int | None
    blocked_by: str | None = None
    diagnostics: dict = field(default_factory=dict)


class WorldModel:
    """Unified per-observation world/cache model.

    `view` is the normalized object returned by ``parse_observation``. The
    object is intentionally rebuilt per turn, but it carries all expensive
    per-turn indexes and caches used by physics, targeting, and threat helpers.
    """

    def __init__(
        self,
        view=None,
        *,
        angular_velocity=0.0,
        initial_planets=None,
        comet_ids=None,
        comets=None,
        future_horizon=500,
    ):
        self.view = view
        self.angular_velocity = float(getattr(view, "angular_velocity", angular_velocity) or 0.0)
        self.turn = int(getattr(view, "turn", 0) or 0) if view is not None else 0
        self.player = getattr(view, "player", None)
        self.planets = list(getattr(view, "planets", []) or []) if view is not None else []
        self.planets_by_id = {p.id: p for p in self.planets}
        self.initial_by_id = {}
        self.regular_planet_ids = set()
        self._static_pids = set()
        self.comet_ids = set(comet_ids or [])
        self.comets = list(comets or [])
        self.comet_groups = self.comets
        self.owner_by_id = {p.id: p.owner for p in self.planets}
        self.ships_by_id = {p.id: p.ships for p in self.planets}
        self.production_by_id = {p.id: p.production for p in self.planets}
        self.radius = {p.id: p.radius for p in self.planets}
        self.is_orbiting_by_id = {}
        self.orbit_radius = {}
        self.initial_angle = {}
        self.current_angle = {}
        self.current_position = {p.id: (float(p.x), float(p.y)) for p in self.planets}
        self.future_pos = {}
        self.comet_remaining_life_by_id = {}
        self.speed_cache = {}
        self.shot_cache = {}
        self.route_cache = {}
        self.incoming_cache = None

        if view is not None:
            initial_planets = getattr(view, "initial_planets", initial_planets) or []
            self.comet_ids = set(getattr(view, "comet_ids", self.comet_ids) or self.comet_ids)
            self.comets = list(getattr(view, "comets", self.comets) or self.comets)
            self.comet_groups = self.comets

        for p in initial_planets or []:
            self.initial_by_id[p.id] = p
        if not self.planets and initial_planets:
            self.planets = list(initial_planets)
            self.planets_by_id = {p.id: p for p in self.planets}
            self.current_position = {p.id: (float(p.x), float(p.y)) for p in self.planets}

        for p in self.planets:
            self._precompute_planet_motion(p)
        for pid in self.comet_ids:
            self.comet_remaining_life_by_id[pid] = self._compute_comet_remaining_life(pid)
        if self.planets:
            self._precompute_future_positions(future_horizon)

    def is_comet(self, planet):
        return planet.id in self.comet_ids or bool(getattr(planet, "is_comet", False))

    def _precompute_planet_motion(self, planet):
        init = self.initial_by_id.get(planet.id, planet)
        dx = float(init.x) - SUN_CENTER[0]
        dy = float(init.y) - SUN_CENTER[1]
        r = math.hypot(dx, dy)
        orbiting = (r + float(getattr(init, "radius", planet.radius))) < ROTATION_RADIUS_LIMIT
        self.is_orbiting_by_id[planet.id] = orbiting
        self.orbit_radius[planet.id] = r
        self.initial_angle[planet.id] = math.atan2(dy, dx) if orbiting else 0.0
        if orbiting:
            self.current_angle[planet.id] = math.atan2(planet.y - SUN_CENTER[1], planet.x - SUN_CENTER[0])
        else:
            self.current_angle[planet.id] = 0.0
            if not self.is_comet(planet):
                self.regular_planet_ids.add(planet.id)

    def _compute_comet_remaining_life(self, planet_id):
        for group in self.comets:
            pids = group.get("planet_ids", [])
            if planet_id not in pids:
                continue
            idx = pids.index(planet_id)
            paths = group.get("paths", [])
            if idx >= len(paths):
                return 0
            return max(0, len(paths[idx]) - int(group.get("path_index", 0) or 0))
        return 0

    def _precompute_future_positions(self, horizon):
        aw = self.angular_velocity
        cx, cy = SUN_CENTER
        comet_ids = self.comet_ids
        orbiting_lookup = self.is_orbiting_by_id

        for p in self.planets:
            pid = p.id
            is_cmt = pid in comet_ids
            is_orb = orbiting_lookup.get(pid, False)

            if not is_cmt and (not is_orb or aw == 0.0):
                pos = (float(p.x), float(p.y))
                self.future_pos[pid] = (pos,)
                self._static_pids.add(pid)
                continue

            if is_cmt:
                remaining = self.comet_remaining_life(pid)
                limit = min(horizon, remaining) if remaining > 0 else 0
                positions = []
                for dt in range(limit + 1):
                    cpos = self.comet_position(pid, dt)
                    if cpos is None:
                        break
                    positions.append(cpos)
                self.future_pos[pid] = positions
            else:
                cur_angle = self.current_angle[pid]
                r = self.orbit_radius[pid]
                positions = [None] * (horizon + 1)
                for dt in range(horizon + 1):
                    a = cur_angle + aw * dt
                    positions[dt] = (cx + r * math.cos(a), cy + r * math.sin(a))
                self.future_pos[pid] = positions

    def comet_position(self, planet_id, turns_after_now):
        for group in self.comets:
            pids = group.get("planet_ids", [])
            if planet_id not in pids:
                continue
            idx = pids.index(planet_id)
            paths = group.get("paths", [])
            if idx >= len(paths):
                return None
            path = paths[idx]
            path_index = int(group.get("path_index", 0) or 0)
            future_idx = path_index + int(turns_after_now)
            if 0 <= future_idx < len(path):
                return float(path[future_idx][0]), float(path[future_idx][1])
            return None
        return None

    def comet_remaining_life(self, planet_id):
        if planet_id not in self.comet_remaining_life_by_id:
            self.comet_remaining_life_by_id[planet_id] = self._compute_comet_remaining_life(planet_id)
        return self.comet_remaining_life_by_id[planet_id]

    def predict_position(self, planet, turns_after_now):
        pid = planet.id
        cached = self.future_pos.get(pid)
        if cached is not None:
            if pid in self._static_pids:
                return cached[0]
            idx = int(turns_after_now)
            if 0 <= idx < len(cached):
                pos = cached[idx]
                if pos is not None:
                    return pos
        if pid in self.comet_ids:
            pos = self.comet_position(pid, turns_after_now)
            return pos if pos is not None else None
        if self.angular_velocity == 0.0 or not self.is_orbiting_by_id.get(pid, False):
            return planet.x, planet.y

        init = self.initial_by_id.get(pid)
        if init is not None:
            r = math.hypot(init.x - SUN_CENTER[0], init.y - SUN_CENTER[1])
        else:
            r = math.hypot(planet.x - SUN_CENTER[0], planet.y - SUN_CENTER[1])
        cur_angle = math.atan2(planet.y - SUN_CENTER[1], planet.x - SUN_CENTER[0])
        new_angle = cur_angle + self.angular_velocity * turns_after_now
        return (
            SUN_CENTER[0] + r * math.cos(new_angle),
            SUN_CENTER[1] + r * math.sin(new_angle),
        )

    def speed(self, ships):
        key = int(max(1, round(float(ships))))
        if key not in self.speed_cache:
            self.speed_cache[key] = fleet_speed(key)
        return self.speed_cache[key]


class PhysicsContext(WorldModel):
    """Backward-compatible name for the unified world/cache model."""
    pass


_CONTEXT_FROM_CACHE = {}


def context_from(view_or_context=None, *, angular_velocity=0.0):
    if isinstance(view_or_context, WorldModel):
        return view_or_context
    if (
        view_or_context is not None
        and hasattr(view_or_context, "predict_position")
        and hasattr(view_or_context, "angular_velocity")
    ):
        return view_or_context
    player = getattr(view_or_context, "player", None)
    turn = getattr(view_or_context, "turn", None)
    if player is not None and turn is not None:
        key = (player, turn)
        cached = _CONTEXT_FROM_CACHE.get(key)
        if cached is not None:
            return cached
        result = PhysicsContext(view_or_context, angular_velocity=angular_velocity)
        if len(_CONTEXT_FROM_CACHE) > 8:
            _CONTEXT_FROM_CACHE.clear()
        _CONTEXT_FROM_CACHE[key] = result
        return result
    return PhysicsContext(view_or_context, angular_velocity=angular_velocity)


def _xy(obj):
    return (obj.x, obj.y) if hasattr(obj, "x") else obj


def _point_segment_dist_sq(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom == 0.0:
        return (px - ax) ** 2 + (py - ay) ** 2
    t = ((px - ax) * dx + (py - ay) * dy) / denom
    t = max(0.0, min(1.0, t))
    cx, cy = ax + t * dx, ay + t * dy
    return (px - cx) ** 2 + (py - cy) ** 2


def _swept_pair_hit(ax, ay, bx, by, p0x, p0y, p1x, p1y, r):
    d0x, d0y = ax - p0x, ay - p0y
    dvx = (bx - ax) - (p1x - p0x)
    dvy = (by - ay) - (p1y - p0y)
    a = dvx * dvx + dvy * dvy
    b = 2.0 * (d0x * dvx + d0y * dvy)
    c = d0x * d0x + d0y * d0y - r * r
    if a < 1e-12:
        return c <= 0.0
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return False
    sq = math.sqrt(disc)
    t1 = (-b - sq) / (2.0 * a)
    t2 = (-b + sq) / (2.0 * a)
    return t2 >= 0.0 and t1 <= 1.0


def _segment_circle_first_point(ax, ay, bx, by, cx, cy, radius):
    dx, dy = bx - ax, by - ay
    fx, fy = ax - cx, ay - cy
    a = dx * dx + dy * dy
    if a == 0.0:
        return (ax, ay) if fx * fx + fy * fy < radius * radius else None
    b = 2.0 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - radius * radius
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None
    root = math.sqrt(disc)
    ts = [(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)]
    ts = [t for t in ts if 0.0 <= t <= 1.0]
    if not ts:
        return None
    t = min(ts)
    return ax + dx * t, ay + dy * t


def fleet_speed(ships, max_speed=DEFAULT_MAX_SHIP_SPEED):
    """Fleet speed in board-units per turn, matching the engine formula."""
    ships = max(1.0, float(ships))
    speed = 1.0 + (max_speed - 1.0) * ((math.log(ships) / math.log(1000.0)) ** 1.5)
    return max(1.0, min(max_speed, speed))


def launch_point(source, angle):
    return (
        source.x + math.cos(angle) * (source.radius + LAUNCH_CLEARANCE),
        source.y + math.sin(angle) * (source.radius + LAUNCH_CLEARANCE),
    )


def travel_turns(x1, y1, x2, y2, ships):
    """Legacy center-to-center float travel estimate."""
    return math.hypot(x2 - x1, y2 - y1) / fleet_speed(ships)


def _diagnostics(debug, path, speed):
    return {"path": path, "speed": speed} if debug else {"speed": speed}


def is_orbiting(planet, context=None):
    """Whether a planet rotates around the sun, using initial radius if known."""
    ctx = context if isinstance(context, WorldModel) else None
    if ctx is not None and planet.id in ctx.is_orbiting_by_id:
        return ctx.is_orbiting_by_id[planet.id]
    init = ctx.initial_by_id.get(planet.id) if ctx is not None else None
    x, y, radius = (init.x, init.y, init.radius) if init is not None else (planet.x, planet.y, planet.radius)
    orbital_radius = math.hypot(x - SUN_CENTER[0], y - SUN_CENTER[1])
    return orbital_radius + radius < ROTATION_RADIUS_LIMIT


def predict_planet_position(planet, angular_velocity, turns_ahead, context=None):
    """Predict a planet/comet position from the current observation."""
    ctx = context_from(context, angular_velocity=angular_velocity)
    pos = ctx.predict_position(planet, turns_ahead)
    return (planet.x, planet.y) if pos is None else pos


def _snapshot_planets(planets):
    return {p.id: {"planet": p, "x": float(p.x), "y": float(p.y)} for p in planets}


def _move_planets_once(positions, ctx, turn):
    moves = []
    comet_ids = ctx.comet_ids
    orbiting_lookup = ctx.is_orbiting_by_id
    aw = ctx.angular_velocity
    cx, cy = SUN_CENTER
    comet_position = ctx.comet_position
    initial_by_id = ctx.initial_by_id
    for pid, state in positions.items():
        p = state["planet"]
        old_x, old_y = state["x"], state["y"]
        if pid in comet_ids:
            pos = comet_position(pid, turn)
            if pos is None:
                continue
            new = pos
        elif orbiting_lookup.get(pid, False) and aw != 0.0:
            cur_angle = math.atan2(old_y - cy, old_x - cx)
            init = initial_by_id.get(pid)
            r = math.hypot(init.x - cx, init.y - cy) if init is not None else math.hypot(old_x - cx, old_y - cy)
            new = (cx + r * math.cos(cur_angle + aw), cy + r * math.sin(cur_angle + aw))
        else:
            continue
        state["x"], state["y"] = new
        moves.append((pid, p, (old_x, old_y), new))
    return moves


def simulate_route(source, ships, angle, planets, view_or_context=None, max_turns=160, target_id=None, debug=False):
    """Simulate one launched fleet and return the first thing it hits."""
    ctx = context_from(view_or_context)
    speed = fleet_speed(ships)
    x, y = launch_point(source, angle)
    return _simulate_from_point(x, y, ships, angle, planets, ctx, max_turns, target_id, debug=debug)


def simulate_existing_fleet(fleet, planets, view_or_context=None, max_turns=160, target_id=None, debug=False):
    """Simulate an already in-flight fleet from its current position."""
    ctx = context_from(view_or_context)
    return _simulate_from_point(
        float(fleet.x),
        float(fleet.y),
        fleet.ships,
        fleet.angle,
        planets,
        ctx,
        max_turns,
        target_id,
        debug=debug,
    )


def _simulate_from_point(x, y, ships, angle, planets, ctx, max_turns, target_id, debug=False):
    speed = ctx.speed(ships) if hasattr(ctx, "speed") else fleet_speed(ships)

    future_pos = ctx.future_pos if hasattr(ctx, "future_pos") else {}
    static_pids = ctx._static_pids if hasattr(ctx, "_static_pids") else set()

    planet_data = []
    for p in planets:
        pid = p.id
        r = float(p.radius)
        fp = future_pos.get(pid)
        if pid in static_pids or fp is None or len(fp) <= 1:
            pos = fp[0] if (fp and len(fp) > 0) else (float(p.x), float(p.y))
            planet_data.append((pid, r, pos[0], pos[1], None, 0))
        else:
            planet_data.append((pid, r, 0.0, 0.0, fp, len(fp)))

    dx_step = math.cos(angle) * speed
    dy_step = math.sin(angle) * speed
    scx, scy = SUN_CENTER
    sr_sq = SUN_RADIUS * SUN_RADIUS

    path = [(x, y)] if debug else None

    for turn in range(1, max_turns + 1):
        old_x, old_y = x, y
        x += dx_step
        y += dy_step

        dt_before = turn - 1

        for pid, radius, s_x, s_y, fps, fps_len in planet_data:
            if fps is None:
                p0x, p0y = s_x, s_y
                p1x, p1y = s_x, s_y
            else:
                if dt_before >= fps_len:
                    continue
                p0x, p0y = fps[dt_before]
                if turn >= fps_len:
                    continue
                p1x, p1y = fps[turn]
            if _swept_pair_hit(old_x, old_y, x, y, p0x, p0y, p1x, p1y, radius):
                return SendPlan(
                    ok=(target_id is None or pid == target_id),
                    angle=angle,
                    eta_turns=float(turn),
                    impact_point=(x, y),
                    target_position=(p1x, p1y),
                    hit_kind="planet",
                    hit_id=pid,
                    blocked_by=None if target_id is None or pid == target_id else "planet",
                    diagnostics=_diagnostics(debug, path + [(x, y)] if debug else None, speed),
                )

        if x < 0.0 or x > BOARD_SIZE or y < 0.0 or y > BOARD_SIZE:
            return SendPlan(False, angle, float(turn), (x, y), None, "bounds", None, "bounds", _diagnostics(debug, path + [(x, y)] if debug else None, speed))

        if _point_segment_dist_sq(scx, scy, old_x, old_y, x, y) < sr_sq:
            return SendPlan(False, angle, float(turn), None, None, "sun", None, "sun", _diagnostics(debug, path + [(x, y)] if debug else None, speed))

        if debug:
            path.append((x, y))

    return SendPlan(False, angle, float(max_turns), (x, y), None, None, None, "horizon", _diagnostics(debug, path, speed))


def _estimate_candidate_turns(source, target, ships, ctx, horizon):
    speed = ctx.speed(ships) if hasattr(ctx, "speed") else fleet_speed(ships)
    rough_angle = math.atan2(target.y - source.y, target.x - source.x)
    lx, ly = launch_point(source, rough_angle)
    pos_now = ctx.predict_position(target, 0) or (target.x, target.y)
    t = math.hypot(pos_now[0] - lx, pos_now[1] - ly) / speed

    for _ in range(4):
        dt = max(0, min(horizon, int(round(t))))
        future = ctx.predict_position(target, dt)
        if future is None:
            break
        angle = math.atan2(future[1] - source.y, future[0] - source.x)
        lx, ly = launch_point(source, angle)
        t = math.hypot(future[0] - lx, future[1] - ly) / speed

    base = int(round(t))
    offsets = [-6, -4, -2, -1, 0, 1, 2, 4, 6]
    if ctx.is_comet(target) or getattr(target, "production", 0) >= 3:
        offsets = [-12, -9, -6, -4, -2, -1, 0, 1, 2, 4, 6, 9, 12]
    return sorted({dt for dt in (base + off for off in offsets) if 0 <= dt <= horizon})


def plan_send(source, target, ships, view_or_context=None, planets=None, max_turns=160, debug=False):
    """Choose an angle for ``source -> target`` and simulate the result."""
    ctx = context_from(view_or_context)
    if planets is None:
        planets = getattr(view_or_context, "planets", None)
    if planets is None:
        planets = [target]

    horizon = max_turns
    if ctx.is_comet(target):
        remaining = ctx.comet_remaining_life(target.id)
        if remaining > 0:
            horizon = min(horizon, remaining)

    ship_bucket = int(max(1, round(float(ships))))
    cache_key = (ctx.turn, source.id, target.id, ship_bucket, horizon, bool(debug))
    if not debug and hasattr(ctx, "shot_cache") and cache_key in ctx.shot_cache:
        return ctx.shot_cache[cache_key]

    candidates = []
    for t in _estimate_candidate_turns(source, target, ships, ctx, horizon):
        pos = ctx.predict_position(target, t)
        if pos is None:
            continue
        rough_angle = math.atan2(pos[1] - source.y, pos[0] - source.x)
        lx, ly = launch_point(source, rough_angle)
        candidates.append((t, math.atan2(pos[1] - ly, pos[0] - lx), pos))

    best_blocked = None
    seen = set()
    for _t, angle, _pos in candidates:
        key = round(angle, 10)
        if key in seen:
            continue
        seen.add(key)
        plan = simulate_route(source, ships, angle, planets, ctx, max_turns=horizon, target_id=target.id, debug=debug)
        if plan.ok:
            if not debug and hasattr(ctx, "shot_cache"):
                ctx.shot_cache[cache_key] = plan
            return plan
        if best_blocked is None or plan.eta_turns < best_blocked.eta_turns:
            best_blocked = plan

    if best_blocked is not None:
        if not debug and hasattr(ctx, "shot_cache"):
            ctx.shot_cache[cache_key] = best_blocked
        return best_blocked

    angle = math.atan2(target.y - source.y, target.x - source.x)
    fallback = simulate_route(source, ships, angle, planets, ctx, max_turns=horizon, target_id=target.id, debug=debug)
    if not debug and hasattr(ctx, "shot_cache"):
        ctx.shot_cache[cache_key] = fallback
    return fallback


def lead_target(source, target, ships, angular_velocity=0.0, max_iterations=8, tolerance=0.05, context=None, planets=None):
    """Compatibility wrapper returning ``(angle, eta_turns)``."""
    ctx = context if context is not None else PhysicsContext(angular_velocity=angular_velocity)
    plan = plan_send(source, target, ships, ctx, planets=planets or [target])
    return plan.angle, plan.eta_turns


def minimum_ships_for_capture(target, travel_turns_estimate=0.0):
    """Ships required to guarantee capture, including enemy production."""
    if target.owner == -1:
        return int(target.ships) + 1
    reinforcements = int(math.ceil(target.production * travel_turns_estimate))
    return int(target.ships) + reinforcements + 1
