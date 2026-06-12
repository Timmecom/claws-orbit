from __future__ import annotations

import math
import threading
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

from test_agents_v2 import arena_core
from test_agents_v2.human_server import _build_comet_lookup, _simulate_fleet_path, compute_intercept, start_http_server, validate_moves
from test_agents_v2.human_session import HumanGameSession


CENTER = 50.0
ROTATION_RADIUS_LIMIT = 50.0
SHIP_SPEED = 6.0
SUN_RADIUS = 10.0
SUN_R2 = SUN_RADIUS * SUN_RADIUS
INV_LOG_1000 = 1.0 / math.log(1000.0)


def _make_planet_row(planet: dict[str, Any]) -> list[Any]:
    return [
        int(planet["id"]),
        int(planet["owner"]),
        float(planet["x"]),
        float(planet["y"]),
        float(planet["radius"]),
        int(planet["ships"]),
        float(planet.get("production", 0)),
    ]


def _planet_from_row(row: list[Any]) -> dict[str, Any]:
    return {
        "id": int(row[0]),
        "owner": int(row[1]),
        "x": float(row[2]),
        "y": float(row[3]),
        "radius": float(row[4]),
        "ships": float(row[5]),
        "production": float(row[6]),
    }


def _make_interpreter_state(
    source: dict[str, Any],
    target: dict[str, Any],
    action: list[list[Any]] | None = None,
    *,
    angular_velocity: float = 0.0,
    comets: list[dict[str, Any]] | None = None,
):
    source_row = _make_planet_row(source)
    target_row = _make_planet_row(target)
    obs = SimpleNamespace(
        player=0,
        step=0,
        turn=0,
        angular_velocity=angular_velocity,
        planets=[source_row, target_row],
        initial_planets=[source_row.copy(), target_row.copy()],
        fleets=[],
        next_fleet_id=0,
        comets=comets or [],
        comet_planet_ids=[int(pid) for comet in (comets or []) for pid in comet.get("planet_ids", [])],
        remainingOverageTime=60.0,
    )
    state = [
        SimpleNamespace(observation=obs, action=action or [], status="ACTIVE", reward=0.0),
        SimpleNamespace(observation=obs, action=[], status="ACTIVE", reward=0.0),
    ]
    env = SimpleNamespace(configuration=arena_core._config_for_game(123), done=False, info={})
    return obs, state, env


def _advance_one_tick(state: list[SimpleNamespace], env: SimpleNamespace, tick: int) -> list[SimpleNamespace]:
    obs = state[0].observation
    obs.step = tick
    obs.turn = tick
    state = arena_core.py_orbit.interpreter(state, env)
    for item in state:
        item.action = []
    return state


def _pre_roll(state: list[SimpleNamespace], env: SimpleNamespace, ticks: int) -> list[SimpleNamespace]:
    for tick in range(ticks):
        state = _advance_one_tick(state, env, tick)
    return state


def _point_segment_dist_sq(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx = bx - ax
    dy = by - ay
    length_sq = dx * dx + dy * dy
    if length_sq <= 0.0:
        ddx = px - ax
        ddy = py - ay
        return ddx * ddx + ddy * ddy
    t = ((px - ax) * dx + (py - ay) * dy) / length_sq
    t = max(0.0, min(1.0, t))
    qx = ax + t * dx
    qy = ay + t * dy
    ddx = px - qx
    ddy = py - qy
    return ddx * ddx + ddy * ddy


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


def _predict_target_pos_for_decode(tgt: dict[str, Any], turns_ahead: float, angular_velocity: float, comet_lookup: dict[int, tuple[list[list[float]], int]]) -> tuple[float, float]:
    pid = int(tgt["id"])
    entry = comet_lookup.get(pid)
    if entry is not None:
        path, path_index = entry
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
        return float(tgt["x"]), float(tgt["y"])

    dx = float(tgt["x"]) - CENTER
    dy = float(tgt["y"]) - CENTER
    orbital_r = math.hypot(dx, dy)
    if orbital_r > 1e-6 and orbital_r + float(tgt["radius"]) < ROTATION_RADIUS_LIMIT:
        cur_angle = math.atan2(dy, dx)
        future_angle = cur_angle + angular_velocity * float(turns_ahead)
        return (
            CENTER + orbital_r * math.cos(future_angle),
            CENTER + orbital_r * math.sin(future_angle),
        )
    return float(tgt["x"]), float(tgt["y"])


def _canonical_decode_intercept(
    source: dict[str, Any],
    target: dict[str, Any],
    ships: int,
    angular_velocity: float,
    comets_data: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    comet_lookup = _build_comet_lookup(comets_data)
    log_ships = math.log(max(1.0, float(ships)))
    fleet_speed = max(1.0, min(SHIP_SPEED, 1.0 + (SHIP_SPEED - 1.0) * (log_ships * INV_LOG_1000) ** 1.5))
    sx = float(source["x"])
    sy = float(source["y"])
    src_r = float(source["radius"])
    r_offset = src_r + 0.1

    def f_at(turns: float) -> float:
        # Mirror the packager templates (_main_template*.py), which predict the
        # target at lookahead `t` (predict_offset = 0), matching the Rust engine
        # for every launch step after step 0.
        px, py = _predict_target_pos_for_decode(target, max(float(turns), 0.0), angular_velocity, comet_lookup)
        return math.hypot(px - sx, py - sy) - (r_offset + float(turns) * fleet_speed)

    dist_now = math.hypot(float(target["x"]) - sx, float(target["y"]) - sy)
    target_max_speed = 4.0 if int(target["id"]) in comet_lookup else 0.5
    closing = max(fleet_speed - target_max_speed, 0.5)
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
        px = float(target["x"])
        py = float(target["y"])
        flight_steps = 1.0
        intercept_t = 0.0
    else:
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
        px, py = _predict_target_pos_for_decode(target, max(intercept_t, 0.0), angular_velocity, comet_lookup)
        flight_steps = max(1.0, intercept_t)

    angle = math.atan2(py - sy, px - sx)
    dirx = math.cos(angle)
    diry = math.sin(angle)
    spawn_x = sx + dirx * (src_r + 0.1)
    spawn_y = sy + diry * (src_r + 0.1)
    end_x = spawn_x + dirx * fleet_speed * flight_steps
    end_y = spawn_y + diry * fleet_speed * flight_steps
    return {
        "angle": angle,
        "intercept_t": intercept_t,
        "flight_steps": flight_steps,
        "impact": [px, py],
        "sun_blocked": _point_segment_dist_sq(CENTER, CENTER, spawn_x, spawn_y, end_x, end_y) < SUN_R2,
        "path": [[spawn_x, spawn_y], [end_x, end_y]],
    }


def test_session_contract_delivers_submitted_moves() -> None:
    session = HumanGameSession()
    session.status = "awaiting"
    received: list[list] = []

    def waiter() -> None:
        received.extend(session.wait_for_action(timeout=1.0))

    thread = threading.Thread(target=waiter)
    thread.start()
    session.submit_action([[0, 0.0, 5]])
    thread.join(timeout=2.0)

    assert received == [[0, 0.0, 5]]
    assert session.action_event.is_set()


def test_wait_for_action_timeout_prefers_real_submit_if_event_sets_during_race() -> None:
    session = HumanGameSession()
    session.status = "awaiting"

    class TimeoutThenSubmitEvent:
        def __init__(self) -> None:
            self._is_set = False
            self._submitted = False

        def wait(self, timeout: float | None) -> bool:
            if not self._submitted:
                self._submitted = True
                session.submit_action([[7, 0.25, 3]])
            return False

        def is_set(self) -> bool:
            return self._is_set

        def set(self) -> None:
            self._is_set = True

        def clear(self) -> None:
            self._is_set = False

    session.action_event = TimeoutThenSubmitEvent()  # type: ignore[assignment]

    assert session.wait_for_action(timeout=0.005) == [[7, 0.25, 3]]


def test_mark_done_clears_pending_moves() -> None:
    session = HumanGameSession()
    session.pending_moves = [[0, 0.0, 5]]

    session.mark_done({"replay_path": "replay.json"})

    assert session.pending_moves == []
    assert session.status == "done"
    assert session.action_event.is_set()


def test_predict_endpoint_math_static_target_hits() -> None:
    source = {"id": 0, "owner": 0, "x": 10.0, "y": 10.0, "radius": 2.0, "ships": 50, "production": 1}
    target = {"id": 1, "owner": -1, "x": 30.0, "y": 10.0, "radius": 2.0, "ships": 0, "production": 1}

    result = compute_intercept(source, target, 25, 0.0, [source, target])
    speed = result["fleet_speed"]
    expected_eta = math.ceil(max(0.0, 20.0 - 2.1 - 2.0) / speed)

    assert result["eta_steps"] == expected_eta
    assert result["will_hit"] is True
    assert result["blocked_by"] is None
    assert math.dist(result["path"][-1], result["impact"]) < target["radius"] + 1e-6


def test_predict_sun_blocks_shot() -> None:
    source = {"id": 0, "owner": 0, "x": 20.0, "y": 50.0, "radius": 2.0, "ships": 50, "production": 1}
    target = {"id": 1, "owner": -1, "x": 80.0, "y": 50.0, "radius": 2.0, "ships": 0, "production": 1}

    result = compute_intercept(source, target, 25, 0.0, [source, target])

    assert result["will_hit"] is False
    assert result["blocked_by"] == "sun"
    assert result["eta_steps"] == 0
    assert len(result["path"]) == 2


def test_predict_rotating_target_leads_angle() -> None:
    source = {"id": 0, "owner": 0, "x": 10.0, "y": 80.0, "radius": 2.0, "ships": 80, "production": 1}
    target = {"id": 1, "owner": -1, "x": 70.0, "y": 50.0, "radius": 2.0, "ships": 0, "production": 1}

    result = compute_intercept(source, target, 40, 0.04, [source, target])
    naive = math.atan2(target["y"] - source["y"], target["x"] - source["x"])
    final_path_point = result["path"][-1]

    assert abs(result["angle"] - naive) > 0.01
    assert result["will_hit"] is True
    assert math.dist(final_path_point, result["impact"]) < target["radius"] + result["fleet_speed"] + 0.2


def test_validate_moves_rejects_overspending_across_bucket() -> None:
    session = HumanGameSession(my_seat=0)
    session.current_obs = {
        "planets": [[0, 0, 10.0, 10.0, 2.0, 10, 1]],
        "fleets": [],
        "step": 0,
    }

    try:
        validate_moves(session, [[0, 0.0, 7], [0, 0.1, 7]])
    except ValueError as exc:
        assert "only has 3 ships" in str(exc)
    else:
        raise AssertionError("overspending should fail validation")


def test_round_trip_prediction_matches_python_interpreter_capture_after_preroll() -> None:
    source = {"id": 0, "owner": 0, "x": 10.0, "y": 10.0, "radius": 2.0, "ships": 50, "production": 0}
    target = {"id": 1, "owner": -1, "x": 30.0, "y": 10.0, "radius": 2.0, "ships": 0, "production": 0}
    obs, state, env = _make_interpreter_state(source, target)
    state = _pre_roll(state, env, 3)
    source_now = _planet_from_row(obs.planets[0])
    target_now = _planet_from_row(obs.planets[1])
    result = compute_intercept(source_now, target_now, 25, obs.angular_velocity, [source_now, target_now], list(obs.comets))
    state[0].action = [[0, result["angle"], 25]]

    for offset in range(result["eta_steps"] - 1):
        state = _advance_one_tick(state, env, 3 + offset)
        assert obs.fleets != []
        assert obs.planets[1][1] == -1

    state = _advance_one_tick(state, env, 3 + result["eta_steps"] - 1)

    assert obs.fleets == []
    assert obs.planets[1][1] == 0


def test_round_trip_prediction_matches_rotation_sweep_capture_after_preroll() -> None:
    source = {"id": 0, "owner": 0, "x": 5.0, "y": 15.0, "radius": 2.0, "ships": 80, "production": 0}
    target = {"id": 1, "owner": -1, "x": 40.0, "y": 66.0, "radius": 2.0, "ships": 0, "production": 0}
    obs, state, env = _make_interpreter_state(source, target, angular_velocity=0.05)
    state = _pre_roll(state, env, 5)
    source_now = _planet_from_row(obs.planets[0])
    target_now = _planet_from_row(obs.planets[1])
    result = compute_intercept(source_now, target_now, 40, obs.angular_velocity, [source_now, target_now], list(obs.comets), step=5)
    state[0].action = [[0, result["angle"], 40]]

    assert result["will_hit"] is True

    for offset in range(result["eta_steps"] - 1):
        state = _advance_one_tick(state, env, 5 + offset)
        assert obs.fleets != []
        assert obs.planets[1][1] == -1

    state = _advance_one_tick(state, env, 5 + result["eta_steps"] - 1)

    assert obs.fleets == []
    assert obs.planets[1][1] == 0


def test_predict_matches_packager_decode_for_rotating_target() -> None:
    source = {"id": 0, "owner": 0, "x": 5.0, "y": 15.0, "radius": 2.0, "ships": 80, "production": 0}
    target = {"id": 1, "owner": -1, "x": 40.0, "y": 66.0, "radius": 2.0, "ships": 0, "production": 0}
    obs, state, env = _make_interpreter_state(source, target, angular_velocity=0.05)
    state = _pre_roll(state, env, 6)
    source_now = _planet_from_row(obs.planets[0])
    target_now = _planet_from_row(obs.planets[1])

    canonical = _canonical_decode_intercept(source_now, target_now, 40, obs.angular_velocity, list(obs.comets))
    result = compute_intercept(source_now, target_now, 40, obs.angular_velocity, [source_now, target_now], list(obs.comets), step=6)
    state[0].action = [[0, result["angle"], 40]]

    assert canonical["sun_blocked"] is False
    assert math.isclose(result["angle"], canonical["angle"], abs_tol=1e-6)
    for offset in range(result["eta_steps"] - 1):
        state = _advance_one_tick(state, env, 6 + offset)
        assert obs.fleets != []
    state = _advance_one_tick(state, env, 6 + result["eta_steps"] - 1)
    assert obs.fleets == []
    assert obs.planets[1][1] == 0


def test_predict_handles_comet_target() -> None:
    source = {"id": 0, "owner": 0, "x": 10.0, "y": 20.0, "radius": 2.0, "ships": 80, "production": 0}
    target = {"id": 1, "owner": -1, "x": 45.0, "y": 40.0, "radius": 2.0, "ships": 0, "production": 0}
    comet_path = [[45.0, 40.0], [48.0, 42.0], [51.0, 44.0], [54.0, 46.0], [57.0, 48.0], [60.0, 50.0]]
    comets = [{"planet_ids": [1], "paths": [comet_path], "path_index": 0}]

    canonical = _canonical_decode_intercept(source, target, 40, 0.0, comets)
    result = compute_intercept(source, target, 40, 0.0, [source, target], comets, step=1)
    naive = math.atan2(target["y"] - source["y"], target["x"] - source["x"])

    assert math.isclose(result["angle"], canonical["angle"], abs_tol=1e-6)
    assert abs(result["angle"] - naive) > 0.01


def test_intercept_falls_back_when_target_outruns_fleet() -> None:
    source = {"id": 0, "owner": 0, "x": 10.0, "y": 10.0, "radius": 2.0, "ships": 1, "production": 0}
    target = {"id": 1, "owner": -1, "x": 30.0, "y": 10.0, "radius": 2.0, "ships": 0, "production": 0}
    comet_path = [[30.0 + 4.0 * i, 10.0] for i in range(260)]
    comets = [{"planet_ids": [1], "paths": [comet_path], "path_index": 0}]

    canonical = _canonical_decode_intercept(source, target, 1, 0.0, comets)
    result = compute_intercept(source, target, 1, 0.0, [source, target], comets)

    assert canonical["intercept_t"] == 0.0
    assert result["will_hit"] is False
    assert result["path"][0] == canonical["path"][0]
    assert len(result["path"]) > 2


def test_long_flight_sun_clearance_short_circuits() -> None:
    source = {"id": 0, "owner": 0, "x": 20.0, "y": 50.0, "radius": 2.0, "ships": 80, "production": 0}
    target = {"id": 1, "owner": -1, "x": 80.0, "y": 50.0, "radius": 2.0, "ships": 0, "production": 0}

    canonical = _canonical_decode_intercept(source, target, 80, 0.0, [])
    result = compute_intercept(source, target, 80, 0.0, [source, target], [])

    assert canonical["sun_blocked"] is True
    assert result["will_hit"] is False
    assert result["blocked_by"] == "sun"
    assert result["eta_steps"] == 0
    assert result["path"] == canonical["path"]


def test_predict_self_target_does_not_crash() -> None:
    source = {"id": 0, "owner": 0, "x": 10.0, "y": 10.0, "radius": 2.0, "ships": 50, "production": 0}

    result = compute_intercept(source, source, 10, 0.0, [source])

    assert result["blocked_by"] == "self"
    assert result["eta_steps"] == 0
    assert result["path"] == [[10.0, 10.0]]


def test_compute_intercept_transfer_to_owned_planet_lands_and_reinforces() -> None:
    source = {"id": 0, "owner": 0, "x": 10.0, "y": 10.0, "radius": 2.0, "ships": 50, "production": 0}
    target = {"id": 1, "owner": 0, "x": 30.0, "y": 10.0, "radius": 2.0, "ships": 10, "production": 0}
    result = compute_intercept(source, target, 25, 0.0, [source, target])
    obs, state, env = _make_interpreter_state(source, target)
    state[0].action = [[0, result["angle"], 25]]

    for tick in range(result["eta_steps"] - 1):
      state = _advance_one_tick(state, env, tick)
      assert obs.planets[1][5] == 10

    state = _advance_one_tick(state, env, result["eta_steps"] - 1)

    assert obs.fleets == []
    assert obs.planets[1][1] == 0
    assert obs.planets[1][5] == 35


def test_predict_inbound_identifies_target_for_inbound_enemy_fleet() -> None:
    source = {"id": 0, "owner": 1, "x": 10.0, "y": 10.0, "radius": 2.0, "ships": 50, "production": 0}
    target = {"id": 1, "owner": 0, "x": 30.0, "y": 10.0, "radius": 2.0, "ships": 10, "production": 0}
    planets = [source, target]
    sim = _simulate_fleet_path((20.0, 10.0), 0.0, 25, planets, 0.0, _build_comet_lookup([]), max_steps=250)
    obs, state, env = _make_interpreter_state(source, target)
    obs.fleets = [[0, 1, 20.0, 10.0, 0.0, 0, 25]]

    assert sim["target_id"] == 1
    assert sim["will_hit"] is True

    for tick in range(sim["eta_steps"] - 1):
        state = _advance_one_tick(state, env, tick)
        assert obs.fleets != []

    state = _advance_one_tick(state, env, sim["eta_steps"] - 1)

    assert obs.fleets == []
    assert obs.planets[1][1] == 1


def test_predict_inbound_marks_sun_blocked_for_grazing_fleet() -> None:
    source = {"id": 0, "owner": 1, "x": 20.0, "y": 50.0, "radius": 2.0, "ships": 50, "production": 0}
    target = {"id": 1, "owner": 0, "x": 80.0, "y": 50.0, "radius": 2.0, "ships": 10, "production": 0}
    sim = _simulate_fleet_path((22.1, 50.0), 0.0, 25, [source, target], 0.0, _build_comet_lookup([]), max_steps=250)

    assert sim["blocked_by"] == "sun"
    assert sim["target_id"] is None


def test_replay_view_inlines_saved_replay_into_v1_viewer_template() -> None:
    session = HumanGameSession()
    with TemporaryDirectory() as tmpdir:
        replay_path = Path(tmpdir) / "replay.json"
        replay_path.write_text('{"frames":[{"planets":[{"id":7}],"fleets":[{"id":11}]}]}', encoding="utf-8")
        session.replay_path = str(replay_path)
        server = start_http_server(session, host="127.0.0.1", port=0)
        try:
            url = f"http://{server.server_address[0]}:{server.server_address[1]}/replay-view"
            with urllib.request.urlopen(url) as response:
                body = response.read().decode("utf-8")
            assert "REPLAY_DATA = {" in body
            assert '"id":7' in body
            assert '"id":11' in body
        finally:
            server.shutdown()
            server.server_close()
