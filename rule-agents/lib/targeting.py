"""Target selection heuristics."""

import math

from lib.physics import context_from, minimum_ships_for_capture, plan_send
from lib.threat import resolve_arrivals


def _incoming_events_for(view, target_id):
    incoming = getattr(view, "_incoming_cache", None)
    if incoming is None:
        return []
    return incoming.get(target_id, [])


def _capture_need(target, eta, player=None, incoming_events=None):
    owner = target.owner
    garrison = target.ships
    eta_int = max(0, int(math.ceil(eta)))
    by_turn = {}
    for arrival, fleet_owner, ships in incoming_events or []:
        turn = int(math.ceil(arrival))
        if 1 <= turn <= eta_int:
            by_turn.setdefault(turn, {})
            by_turn[turn][fleet_owner] = by_turn[turn].get(fleet_owner, 0) + ships

    for turn in range(1, eta_int + 1):
        if owner != -1:
            garrison += target.production
        if turn in by_turn:
            owner, garrison = resolve_arrivals(owner, garrison, by_turn[turn])

    if player is not None and owner == player:
        return 0
    return int(garrison) + 1


def _candidate_ship_counts(needed, available):
    counts = {
        max(1, int(math.ceil(needed))),
        max(1, int(math.ceil(needed * 1.15))),
        max(1, int(math.ceil(needed * 1.35))),
        max(1, int(math.ceil(needed * 1.75))),
    }
    if available >= needed * 1.75:
        counts.add(int(available))
    return sorted(c for c in counts if c <= available)


def plan_capture(source, target, view=None, min_launch=1, margin=1):
    """Fixed-point capture planning that accounts for ships changing speed."""
    ctx = context_from(view)
    planets = getattr(view, "planets", None) if view is not None else None
    player = getattr(view, "player", getattr(source, "owner", None))
    available = int(source.ships)
    incoming = _incoming_events_for(view, target.id) if view is not None else []
    ships = max(min_launch, _capture_need(target, 0, player=player, incoming_events=incoming) + margin)
    best = None

    for _ in range(3):
        if ships > available:
            return None, ships
        plan = plan_send(source, target, ships, ctx, planets=planets)
        if not plan.ok:
            break
        needed = max(min_launch, _capture_need(target, plan.eta_turns, player=player, incoming_events=incoming) + margin)
        best = (plan, needed)
        if needed == ships:
            break
        ships = needed

    if best is None:
        seed = min(max(min_launch, ships), available)
        candidate_counts = _candidate_ship_counts(seed, available)
    else:
        candidate_counts = _candidate_ship_counts(best[1], available)

    best_plan = None
    best_needed = None
    best_score = float("-inf")
    for count in candidate_counts:
        plan = plan_send(source, target, count, ctx, planets=planets)
        if not plan.ok:
            continue
        needed = max(min_launch, _capture_need(target, plan.eta_turns, player=player, incoming_events=incoming) + margin)
        if count < needed:
            continue
        score = -plan.eta_turns - 0.015 * count
        if score > best_score:
            best_plan = plan
            best_needed = count
            best_score = score

    return best_plan, best_needed


def target_value(
    source,
    target,
    turn,
    total_turns=500,
    angular_velocity=0.0,
    comet_ids=None,
    view=None,
):
    """Score a (source, target) capture with ETA-aware production value."""
    plan, ships = plan_capture(source, target, view=view)
    if plan is None or ships is None:
        return float("-inf")

    remaining_turns = max(0, total_turns - turn)
    eta = plan.eta_turns
    active_turns = max(0, remaining_turns - eta)
    ctx = context_from(view)

    is_comet = ctx.is_comet(target) or (comet_ids is not None and target.id in comet_ids)
    if is_comet:
        life = ctx.comet_remaining_life(target.id)
        active_turns = max(0, min(active_turns, life - eta if life else 0))
        production_value = target.production * active_turns * 0.35
        mobility_value = max(0.0, active_turns) * 0.4
        gross_value = production_value + mobility_value
    elif target.owner == -1:
        gross_value = target.production * active_turns
    else:
        denial_value = target.production * active_turns
        ship_swing = target.ships * 0.35
        gross_value = target.production * active_turns + denial_value + ship_swing

    cost = ships + eta * 0.5
    return gross_value / max(1.0, cost)


def best_target(source, candidates, turn, total_turns=500, angular_velocity=0.0, comet_ids=None, view=None):
    """Return (target, score) for the best candidate target, or (None, -inf)."""
    best = None
    best_score = float("-inf")
    for target in candidates:
        score = target_value(source, target, turn, total_turns, angular_velocity, comet_ids, view=view)
        if score > best_score:
            best_score = score
            best = target
    return best, best_score


def ships_to_launch(source, target, min_launch=5, keep_in_reserve=0, view=None):
    """Return the planned capture size after reserve constraints."""
    available = max(0, int(source.ships) - keep_in_reserve)
    if available < min_launch:
        return 0

    plan, ships = plan_capture(source, target, view=view, min_launch=min_launch)
    if plan is None or ships is None:
        return 0
    return ships if ships <= available else 0
