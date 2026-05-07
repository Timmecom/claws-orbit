from __future__ import annotations

import math
import os
import sys
from types import SimpleNamespace

import pytest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_RULE_AGENTS = os.path.join(_ROOT, "rule-agents")
if _RULE_AGENTS not in sys.path:
    sys.path.insert(0, _RULE_AGENTS)

from lib.physics import (  # noqa: E402
    PhysicsContext,
    WorldModel,
    fleet_speed,
    launch_point,
    plan_send,
    predict_planet_position,
    simulate_existing_fleet,
)
from lib.threat import net_threat, resolve_arrivals  # noqa: E402


def planet(pid, owner, x, y, radius=3.0, ships=10.0, production=0.0, is_comet=False):
    return SimpleNamespace(
        id=pid,
        owner=owner,
        x=float(x),
        y=float(y),
        radius=float(radius),
        ships=float(ships),
        production=float(production),
        is_comet=is_comet,
    )


def fleet(fid, owner, x, y, angle, from_planet_id, ships):
    return SimpleNamespace(
        id=fid,
        owner=owner,
        x=float(x),
        y=float(y),
        angle=float(angle),
        from_planet_id=from_planet_id,
        ships=float(ships),
    )


def view(planets, **kwargs):
    return SimpleNamespace(
        planets=planets,
        initial_planets=kwargs.get("initial_planets", planets),
        angular_velocity=kwargs.get("angular_velocity", 0.0),
        comet_ids=set(kwargs.get("comet_ids", set())),
        comets=kwargs.get("comets", []),
        turn=kwargs.get("turn", 0),
    )


@pytest.mark.parametrize("ships", [1, 2, 10, 100, 1000, 5000])
def test_fleet_speed_matches_engine_formula(ships):
    expected = min(6.0, max(1.0, 1.0 + 5.0 * (math.log(max(1, ships)) / math.log(1000.0)) ** 1.5))
    assert fleet_speed(ships) == pytest.approx(expected)


def test_static_route_uses_launch_offset_and_target_edge():
    src = planet(0, 0, 10, 10, radius=3)
    tgt = planet(1, -1, 30, 10, radius=2)
    amount = 1000

    route = plan_send(src, tgt, amount, view([src, tgt]), planets=[src, tgt])

    assert route.ok
    assert route.hit_id == tgt.id
    assert route.angle == pytest.approx(0.0)
    assert launch_point(src, route.angle) == pytest.approx((13.1, 10.0))
    assert route.impact_point == pytest.approx((31.1, 10.0))
    assert route.eta_turns == 3.0


def test_route_reports_sun_before_target_when_path_crosses_sun():
    src = planet(0, 0, 10, 50, radius=3)
    tgt = planet(1, -1, 90, 50, radius=3)

    route = plan_send(src, tgt, 1000, view([src, tgt]), planets=[src, tgt])

    assert not route.ok
    assert route.blocked_by == "sun"
    assert route.hit_kind == "sun"


def test_unintended_planet_blocks_intended_target():
    src = planet(0, 0, 10, 10, radius=3)
    blocker = planet(2, -1, 25, 10, radius=3)
    tgt = planet(1, -1, 40, 10, radius=3)

    route = plan_send(src, tgt, 1000, view([src, blocker, tgt]), planets=[src, blocker, tgt])

    assert not route.ok
    assert route.blocked_by == "planet"
    assert route.hit_id == blocker.id


def test_prediction_uses_initial_orbital_radius_when_available():
    current = planet(1, -1, 60, 50, radius=3)
    initial = planet(1, -1, 70, 50, radius=3)
    ctx = PhysicsContext(angular_velocity=math.pi / 2, initial_planets=[initial])

    assert predict_planet_position(current, math.pi / 2, 1, ctx) == pytest.approx((50.0, 70.0))


def test_comet_position_uses_path_index():
    comet = planet(10, -1, 0, 0, radius=1, is_comet=True)
    ctx_view = view(
        [comet],
        comet_ids={10},
        comets=[{"planet_ids": [10], "paths": [[(0, 0), (4, 0), (8, 0)]], "path_index": 1}],
    )

    assert predict_planet_position(comet, 0.0, 1, ctx_view) == pytest.approx((8.0, 0.0))


def test_world_model_is_shared_physics_context():
    p = planet(1, -1, 60, 50, radius=3)
    ctx = PhysicsContext(view([p], angular_velocity=0.1))

    assert isinstance(ctx, WorldModel)
    assert ctx.planets_by_id[p.id] is p
    assert ctx.owner_by_id[p.id] == -1


def test_existing_fleet_projection_uses_same_route_simulator():
    src = planet(0, 0, 10, 10, radius=3)
    tgt = planet(1, -1, 30, 10, radius=2)
    f = fleet(0, 0, 13.1, 10, 0.0, src.id, 1000)

    route = simulate_existing_fleet(f, [src, tgt], view([src, tgt]), max_turns=10)

    assert route.ok
    assert route.hit_id == tgt.id
    assert route.eta_turns == 3.0


def test_route_diagnostics_path_is_debug_only():
    src = planet(0, 0, 10, 10, radius=3)
    tgt = planet(1, -1, 30, 10, radius=2)

    normal = plan_send(src, tgt, 1000, view([src, tgt]), planets=[src, tgt])
    debug = plan_send(src, tgt, 1000, view([src, tgt]), planets=[src, tgt], debug=True)

    assert "path" not in normal.diagnostics
    assert "path" in debug.diagnostics


def test_resolve_arrivals_matches_four_player_pileup():
    owner, ships = resolve_arrivals(0, 20, {0: 100, 1: 90, 2: 80})

    assert owner == 0
    assert ships == 30


def test_net_threat_uses_grouped_arrival_resolver():
    p = planet(1, 0, 50, 20, ships=5, production=0)

    loss, deficit = net_threat(p, [(1, 0, 100), (1, 1, 90), (1, 2, 80)], player=0, horizon=1)

    assert loss is None
    assert deficit == 0
