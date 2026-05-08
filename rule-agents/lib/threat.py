"""Threat analysis helpers."""

from collections import defaultdict

from lib.physics import PhysicsContext, simulate_existing_fleet


def resolve_arrivals(planet_owner, planet_ships, incoming_by_owner):
    """Resolve simultaneous fleet arrivals using engine-style owner groups."""
    grouped = [(owner, ships) for owner, ships in incoming_by_owner.items() if ships > 0]
    if not grouped:
        return planet_owner, planet_ships

    grouped.sort(key=lambda item: item[1], reverse=True)
    top_owner, top_ships = grouped[0]
    second_ships = grouped[1][1] if len(grouped) > 1 else 0
    if top_ships == second_ships:
        return planet_owner, planet_ships

    survivor = top_ships - second_ships
    if top_owner == planet_owner:
        return planet_owner, planet_ships + survivor

    remaining = planet_ships - survivor
    if remaining < 0:
        return top_owner, -remaining
    return planet_owner, remaining


def project_fleet_destination(fleet, planets, angular_velocity, max_turns=150, cache=None):
    """Figure out which planet a fleet will hit, and when."""
    context = cache if cache is not None else PhysicsContext(angular_velocity=angular_velocity)
    plan = simulate_existing_fleet(fleet, planets, context, max_turns=max_turns)
    if plan.hit_kind == "planet":
        if plan.eta_turns == 1 and plan.hit_id == fleet.from_planet_id:
            return None, None
        return plan.hit_id, plan.eta_turns
    return None, None


def incoming_fleets_by_planet(view, context=None):
    """Returns {planet_id: [(arrival_turn, owner, ships), ...]} for all fleets."""
    result = defaultdict(list)
    ctx = context or getattr(view, "_world_model", None) or view
    planets = view.planets if hasattr(view, "planets") else getattr(ctx, "planets", [])
    fleets = view.fleets if hasattr(view, "fleets") else []
    av = view.angular_velocity if hasattr(view, "angular_velocity") else getattr(ctx, "angular_velocity", 0.0)
    for fleet in fleets:
        planet_id, arrival = project_fleet_destination(
            fleet, planets, av, cache=ctx
        )
        if planet_id is not None:
            result[planet_id].append((arrival, fleet.owner, fleet.ships))
    return result


def net_threat(planet, incoming_list, player, horizon=50):
    """Return (earliest_loss_turn, worst_deficit) or (None, 0) if safe."""
    garrison = planet.ships
    owner = planet.owner

    by_turn = defaultdict(list)
    for arrival, fleet_owner, ships in incoming_list:
        by_turn[int(arrival)].append((fleet_owner, ships))

    earliest_loss = None
    worst_deficit = 0

    for t in range(1, horizon + 1):
        if owner != -1:
            garrison += planet.production

        if t in by_turn:
            by_owner = defaultdict(int)
            for fleet_owner, ships in by_turn[t]:
                by_owner[fleet_owner] += ships

            previous_owner = owner
            owner, garrison = resolve_arrivals(owner, garrison, by_owner)
            if previous_owner == player and owner != player:
                if earliest_loss is None:
                    earliest_loss = t
                worst_deficit = max(worst_deficit, garrison)

    return earliest_loss, worst_deficit
