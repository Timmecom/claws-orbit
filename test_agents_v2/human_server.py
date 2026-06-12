from __future__ import annotations

import json
import math
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
RULE_AGENTS_DIR = REPO_ROOT / "rule-agents"
if str(RULE_AGENTS_DIR) not in sys.path:
    sys.path.insert(0, str(RULE_AGENTS_DIR))

from lib.geometry import BOARD_SIZE, SUN_CENTER, SUN_RADIUS

try:
    from .human_session import HumanGameSession
except ImportError:
    from human_session import HumanGameSession


ROTATION_RADIUS_LIMIT = 50.0
SHIP_SPEED = 6.0
SUN_R2 = SUN_RADIUS * SUN_RADIUS
INV_LOG_1000 = 1.0 / math.log(1000.0)


def _planet_obj(planet: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        id=int(planet["id"]),
        owner=int(planet.get("owner", -1)),
        x=float(planet["x"]),
        y=float(planet["y"]),
        radius=float(planet["radius"]),
        ships=float(planet.get("ships", 0)),
        production=float(planet.get("production", 0)),
    )


def _segment_point_dist_sq(point: tuple[float, float], start: tuple[float, float], end: tuple[float, float]) -> float:
    px, py = point
    x1, y1 = start
    x2, y2 = end
    dx = x2 - x1
    dy = y2 - y1
    length_sq = dx * dx + dy * dy
    if length_sq == 0.0:
        return (px - x1) ** 2 + (py - y1) ** 2
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / length_sq))
    cx = x1 + t * dx
    cy = y1 + t * dy
    return (px - cx) ** 2 + (py - cy) ** 2


def _fleet_speed(ships: int) -> float:
    log_ships = math.log(max(1.0, float(ships)))
    speed_raw = 1.0 + (SHIP_SPEED - 1.0) * (log_ships * INV_LOG_1000) ** 1.5
    return max(1.0, min(SHIP_SPEED, speed_raw))


def _build_comet_lookup(comets_data: list[dict[str, Any]] | None) -> dict[int, tuple[list[list[float]], int]]:
    lookup: dict[int, tuple[list[list[float]], int]] = {}
    for comet_group in comets_data or []:
        ids = comet_group.get("planet_ids", []) or []
        paths = comet_group.get("paths", []) or []
        path_index = int(comet_group.get("path_index", 0) or 0)
        for idx, pid in enumerate(ids):
            if idx < len(paths):
                lookup[int(pid)] = (paths[idx], path_index)
    return lookup


def _predict_target_pos(planet: dict[str, Any], turns_ahead: float, angular_velocity: float, comet_lookup: dict[int, tuple[list[list[float]], int]]) -> tuple[float, float]:
    pid = int(planet["id"])
    comet_entry = comet_lookup.get(pid)
    if comet_entry is not None:
        path, path_index = comet_entry
        if path:
            future = min(max(float(path_index) + float(turns_ahead), 0.0), float(len(path) - 1))
            lo = int(math.floor(future))
            hi = min(lo + 1, len(path) - 1)
            frac = future - float(lo)
            ax, ay = path[lo]
            bx, by = path[hi]
            return (
                float(ax) + (float(bx) - float(ax)) * frac,
                float(ay) + (float(by) - float(ay)) * frac,
            )
        return float(planet["x"]), float(planet["y"])

    dx = float(planet["x"]) - SUN_CENTER[0]
    dy = float(planet["y"]) - SUN_CENTER[1]
    orbital_r = math.hypot(dx, dy)
    if orbital_r > 1e-6 and orbital_r + float(planet["radius"]) < ROTATION_RADIUS_LIMIT:
        cur_angle = math.atan2(dy, dx)
        future_angle = cur_angle + angular_velocity * float(turns_ahead)
        return (
            SUN_CENTER[0] + orbital_r * math.cos(future_angle),
            SUN_CENTER[1] + orbital_r * math.sin(future_angle),
        )
    return float(planet["x"]), float(planet["y"])


def _solve_intercept(
    source_planet: dict[str, Any],
    target_planet: dict[str, Any],
    ships: int,
    angular_velocity: float,
    comet_lookup: dict[int, tuple[list[list[float]], int]],
    predict_offset: float = 0.0,
) -> tuple[float, float, float, tuple[float, float], bool]:
    speed = _fleet_speed(ships)
    sx = float(source_planet["x"])
    sy = float(source_planet["y"])
    src_r = float(source_planet["radius"])
    r_offset = src_r + 0.1

    def f_at(turns: float) -> float:
        px, py = _predict_target_pos(target_planet, max(float(turns) + predict_offset, 0.0), angular_velocity, comet_lookup)
        return math.hypot(px - sx, py - sy) - (r_offset + float(turns) * speed)

    dist_now = math.hypot(float(target_planet["x"]) - sx, float(target_planet["y"]) - sy)
    target_max_speed = 4.0 if int(target_planet["id"]) in comet_lookup else 0.5
    closing = max(speed - target_max_speed, 0.5)
    t_cap_est = int(math.ceil(max(dist_now - r_offset, 0.0) / closing)) + 16
    t_cap_est = max(8, min(250, t_cap_est))

    bracket_lo = 0.0
    bracket_hi = -1.0
    f_lo = f_at(0.0)
    for ti in range(1, t_cap_est + 1):
        turns = float(ti)
        if f_at(turns) <= 0.0:
            bracket_lo = turns - 1.0
            bracket_hi = turns
            f_lo = f_at(bracket_lo)
            break
    if bracket_hi < 0.0 and t_cap_est < 250:
        for ti in range(t_cap_est + 1, 251):
            turns = float(ti)
            if f_at(turns) <= 0.0:
                bracket_lo = turns - 1.0
                bracket_hi = turns
                f_lo = f_at(bracket_lo)
                break

    if bracket_hi < 0.0:
        px = float(target_planet["x"])
        py = float(target_planet["y"])
        flight_steps = 1.0
        angle = math.atan2(py - sy, px - sx)
        return angle, 0.0, flight_steps, (px, py), False

    lo = bracket_lo
    hi = bracket_hi
    flo = f_lo
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        fmid = f_at(mid)
        if (hi - lo) < 1e-3:
            break
        if (flo <= 0.0) == (fmid <= 0.0):
            lo = mid
            flo = fmid
        else:
            hi = mid
    intercept_t = 0.5 * (lo + hi)
    px, py = _predict_target_pos(target_planet, max(intercept_t + predict_offset, 0.0), angular_velocity, comet_lookup)
    flight_steps = max(1.0, intercept_t)
    angle = math.atan2(py - sy, px - sx)
    return angle, intercept_t, flight_steps, (px, py), True


def _simulate_fleet_path(
    start_pos: tuple[float, float],
    angle: float,
    ships: int,
    all_planets: list[dict[str, Any]],
    angular_velocity: float,
    comet_lookup: dict[int, tuple[list[list[float]], int]],
    *,
    source_id: int | None = None,
    target_id: int | None = None,
    max_steps: int = 250,
    predict_offset: float = 0.0,
) -> dict[str, Any]:
    speed = _fleet_speed(ships)
    pos = (float(start_pos[0]), float(start_pos[1]))
    path = [pos]
    blocked_by: str | int | None = None
    will_hit = False
    eta_steps: int | None = None
    impact = pos
    impact_target_id: int | None = None

    for k in range(1, max_steps + 1):
        new_pos = (pos[0] + math.cos(angle) * speed, pos[1] + math.sin(angle) * speed)

        hit_any_planet = False
        impact_pos: tuple[float, float] | None = None
        # Match the engine's per-tick planet sweep. A fleet launched at engine
        # step S takes its k-th move during step S+k-1, when the planet sweeps
        # from angle offset (k-1) to k relative to its currently-observed
        # position. At step 0 the planet is frozen for the launch tick, so the
        # observed position is already one angular step ahead and predict_offset
        # shifts the whole lookahead back by one (-1).
        turns_before_rotation = max(0.0, (k - 1) + predict_offset)
        turns_after_rotation = max(0.0, k + predict_offset)
        for planet in all_planets:
            pid = int(planet["id"])
            if source_id is not None and pid == source_id and target_id != source_id:
                continue
            ppos = _predict_target_pos(planet, turns_before_rotation, angular_velocity, comet_lookup)
            if _segment_point_dist_sq(ppos, pos, new_pos) < float(planet["radius"]) ** 2:
                hit_any_planet = True
                impact_pos = ppos
                impact_target_id = pid
                eta_steps = k
                if target_id is None:
                    will_hit = True
                elif pid == target_id:
                    will_hit = True
                else:
                    blocked_by = pid
                break
        if hit_any_planet:
            path.append(new_pos)
            if impact_pos is not None:
                impact = impact_pos
            break

        if not (0 <= new_pos[0] <= BOARD_SIZE and 0 <= new_pos[1] <= BOARD_SIZE):
            blocked_by = "bounds"
            path.append(new_pos)
            impact = new_pos
            break
        if _segment_point_dist_sq(SUN_CENTER, pos, new_pos) < SUN_RADIUS**2:
            blocked_by = "sun"
            path.append(new_pos)
            impact = new_pos
            break

        swept_by_planet = False
        for planet in all_planets:
            pid = int(planet["id"])
            old_pp = _predict_target_pos(planet, turns_before_rotation, angular_velocity, comet_lookup)
            new_pp = _predict_target_pos(planet, turns_after_rotation, angular_velocity, comet_lookup)
            if old_pp == new_pp:
                continue
            if _segment_point_dist_sq(new_pos, old_pp, new_pp) < float(planet["radius"]) ** 2:
                swept_by_planet = True
                impact_pos = new_pp
                impact_target_id = pid
                eta_steps = k
                if target_id is None:
                    will_hit = True
                elif pid == target_id:
                    will_hit = True
                else:
                    blocked_by = pid
                break

        path.append(new_pos)
        if swept_by_planet:
            if impact_pos is not None:
                impact = impact_pos
            break
        pos = new_pos

    if eta_steps is None:
        eta_steps = max(1, max_steps if path else 1)

    return {
        "path": [[float(x), float(y)] for x, y in path],
        "impact": [float(impact[0]), float(impact[1])],
        "will_hit": bool(will_hit),
        "blocked_by": blocked_by,
        "eta_steps": eta_steps,
        "target_id": impact_target_id,
        "fleet_speed": speed,
    }


def compute_intercept(
    source_planet: dict[str, Any],
    target_planet: dict[str, Any],
    ships: int,
    angular_velocity: float,
    all_planets: list[dict[str, Any]] | None = None,
    comets_data: list[dict[str, Any]] | None = None,
    step: int = 0,
) -> dict[str, Any]:
    if ships <= 0:
        raise ValueError("ships must be positive")
    if int(source_planet["id"]) == int(target_planet["id"]):
        return {
            "angle": 0.0,
            "eta_steps": 0,
            "fleet_speed": _fleet_speed(ships),
            "spawn": [float(source_planet["x"]), float(source_planet["y"])],
            "impact": [float(source_planet["x"]), float(source_planet["y"])],
            "path": [[float(source_planet["x"]), float(source_planet["y"])]],
            "will_hit": False,
            "blocked_by": "self",
        }
    source = _planet_obj(source_planet)
    comet_lookup = _build_comet_lookup(comets_data)
    # Mirror the Rust engine's launch-tick rotation handling: at engine step 0
    # the planet does not rotate during the launch tick (its stored position is
    # already the end-of-tick position), so the lookahead is shifted back by one
    # (predict_offset = -1). At every later step the planet rotates during the
    # tick and the stored position is one angular step behind (predict_offset =
    # 0). See env.rs `compile_nn_action_row`.
    predict_offset = -1.0 if int(step) == 0 else 0.0
    angle, intercept_t, flight_steps, impact_xy, has_bracket = _solve_intercept(
        source_planet,
        target_planet,
        ships,
        angular_velocity,
        comet_lookup,
        predict_offset,
    )
    speed = _fleet_speed(ships)
    spawn = (source.x + math.cos(angle) * (source.radius + 0.1), source.y + math.sin(angle) * (source.radius + 0.1))
    long_end = (
        spawn[0] + math.cos(angle) * speed * flight_steps,
        spawn[1] + math.sin(angle) * speed * flight_steps,
    )
    if _segment_point_dist_sq(SUN_CENTER, spawn, long_end) < SUN_R2:
        return {
            "angle": float(angle),
            "eta_steps": 0,
            "fleet_speed": speed,
            "spawn": [float(spawn[0]), float(spawn[1])],
            "impact": [float(impact_xy[0]), float(impact_xy[1])],
            "path": [[float(spawn[0]), float(spawn[1])], [float(long_end[0]), float(long_end[1])]],
            "will_hit": False,
            "blocked_by": "sun",
        }

    if not has_bracket:
        flight_steps = 250.0

    planets = all_planets or [source_planet, target_planet]
    # Keep the simulator floor aligned with the canonical MAX_INTERCEPT_T.
    max_steps = max(int(math.ceil(flight_steps)) + 10, 250)
    sim = _simulate_fleet_path(
        spawn,
        angle,
        ships,
        planets,
        angular_velocity,
        comet_lookup,
        source_id=int(source_planet["id"]),
        target_id=int(target_planet["id"]),
        max_steps=max_steps,
        predict_offset=predict_offset,
    )
    return {
        "angle": float(angle),
        "eta_steps": sim["eta_steps"],
        "fleet_speed": speed,
        "spawn": [float(spawn[0]), float(spawn[1])],
        "impact": sim["impact"],
        "path": sim["path"],
        "will_hit": bool(sim["will_hit"]),
        "blocked_by": sim["blocked_by"],
    }


def validate_moves(session: HumanGameSession, moves: Any) -> list[list[Any]]:
    if not isinstance(moves, list):
        raise ValueError("moves must be a list")
    with session.lock:
        obs = session.current_obs
        seat = session.my_seat
    if obs is None:
        raise ValueError("No active turn is available.")
    planets = {int(p[0]): p for p in obs.get("planets", [])}
    available: dict[int, int] = {}
    for planet in planets.values():
        if int(planet[1]) == seat:
            available[int(planet[0])] = int(float(planet[5]))

    normalized: list[list[Any]] = []
    for move in moves:
        if not isinstance(move, (list, tuple)) or len(move) != 3:
            raise ValueError("Each move must be [source_id, angle_radians, ships].")
        source_id = int(move[0])
        angle = float(move[1])
        ships = int(move[2])
        if source_id not in available:
            raise ValueError(f"Planet {source_id} is not owned by the human player.")
        if ships <= 0:
            raise ValueError("ships must be positive")
        if ships > available[source_id]:
            raise ValueError(f"Planet {source_id} only has {available[source_id]} ships available.")
        available[source_id] -= ships
        normalized.append([source_id, angle, ships])
    return normalized


class HumanHTTPServer(ThreadingHTTPServer):
    def __init__(self, server_address: tuple[str, int], handler_cls: type[BaseHTTPRequestHandler], session: HumanGameSession):
        super().__init__(server_address, handler_cls)
        self.session = session


def make_handler(static_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        server: HumanHTTPServer

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _json(self, payload: dict[str, Any], status: int = 200) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(length).decode("utf-8") if length else "{}"
            data = json.loads(body)
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                html = (static_dir / "interactive_viewer.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if path == "/state.json":
                self._json(self.server.session.to_state_json())
                return
            if path == "/replay":
                state = self.server.session.to_state_json()
                replay_path = state.get("replay_path")
                if not replay_path:
                    self._json({"error": "Replay is not available yet."}, 404)
                    return
                replay_file = Path(replay_path)
                if not replay_file.exists():
                    self._json({"error": "Replay file was not found."}, 404)
                    return
                data = replay_file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if path == "/replay-view":
                replay_path = self.server.session.replay_path
                if not replay_path:
                    self._json({"error": "Replay not available."}, 404)
                    return
                replay_file = Path(replay_path)
                if not replay_file.exists():
                    self._json({"error": "Replay not available."}, 404)
                    return
                template = (REPO_ROOT / "test_agents_v1" / "viewer.html").read_text(encoding="utf-8")
                replay_blob = replay_file.read_text(encoding="utf-8")
                inline = f'<script>const REPLAY_DATA = {replay_blob};</script>'
                if '<script src="replay_data.js"></script>' in template:
                    patched = template.replace('<script src="replay_data.js"></script>', inline)
                else:
                    patched = template.replace("</head>", inline + "</head>", 1)
                payload = patched.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self._json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            try:
                path = urlparse(self.path).path
                if path == "/noop":
                    self.server.session.submit_action([])
                    self._json({"ok": True, "moves": []})
                    return
                data = self._read_json()
                if path == "/action":
                    moves = validate_moves(self.server.session, data.get("moves", []))
                    self.server.session.submit_action(moves)
                    self._json({"ok": True, "moves": moves})
                    return
                if path == "/predict":
                    with self.server.session.lock:
                        frame = self.server.session.current_frame
                        angular_velocity = self.server.session.angular_velocity
                        current_obs = self.server.session.current_obs
                    if frame is None:
                        raise ValueError("No active frame is available.")
                    planets = frame.get("planets", [])
                    by_id = {int(p["id"]): p for p in planets}
                    source = by_id[int(data["source_id"])]
                    target = by_id[int(data["target_id"])]
                    comets_data = (current_obs or {}).get("comets", [])
                    step = int(frame.get("step", 0) or 0)
                    result = compute_intercept(source, target, int(data["ships"]), angular_velocity, planets, comets_data, step)
                    self._json(result)
                    return
                if path == "/predict_inbound":
                    with self.server.session.lock:
                        frame = self.server.session.current_frame
                        angular_velocity = self.server.session.angular_velocity
                        current_obs = self.server.session.current_obs
                    if frame is None:
                        raise ValueError("No active frame is available.")
                    planets = frame.get("planets", [])
                    comets_data = (current_obs or {}).get("comets", [])
                    comet_lookup = _build_comet_lookup(comets_data)
                    step = int(frame.get("step", 0) or 0)
                    predict_offset = -1.0 if step == 0 else 0.0
                    fleets = frame.get("fleets", [])
                    predictions = []
                    for fleet in fleets:
                        owner = int(fleet.get("owner", -1))
                        result = _simulate_fleet_path(
                            (float(fleet["x"]), float(fleet["y"])),
                            float(fleet["angle"]),
                            int(float(fleet["ships"])),
                            planets,
                            angular_velocity,
                            comet_lookup,
                            source_id=None,
                            target_id=None,
                            max_steps=250,
                            predict_offset=predict_offset,
                        )
                        predictions.append(
                            {
                                "fleet_id": int(fleet["id"]),
                                "owner": owner,
                                "ships": float(fleet["ships"]),
                                "start": [float(fleet["x"]), float(fleet["y"])],
                                "path": result["path"],
                                "impact": result["impact"],
                                "target_id": result["target_id"],
                                "blocked_by": result["blocked_by"],
                                "eta_steps": result["eta_steps"],
                                "will_hit": result["will_hit"],
                            }
                        )
                    self._json(
                        {
                            "step": int(frame.get("step", 0)),
                            "predictions": predictions,
                        }
                    )
                    return
                self._json({"error": "not found"}, 404)
            except Exception as exc:
                self._json({"error": str(exc)}, 400)

    return Handler


def start_http_server(session: HumanGameSession, *, host: str = "127.0.0.1", port: int = 0) -> HumanHTTPServer:
    server = HumanHTTPServer((host, port), make_handler(Path(__file__).resolve().parent), session)
    thread = threading.Thread(target=server.serve_forever, name="human-play-http", daemon=True)
    thread.start()
    return server
