from __future__ import annotations

from collections.abc import Sequence


def infer_num_agents_from_live_state(
    planets: Sequence[Sequence[float]],
    fleets: Sequence[Sequence[float]] = (),
    player_id: int | None = None,
    prior_num_agents: int | None = None,
) -> int:
    seen: set[int] = set()
    for planet in planets:
        owner = int(planet[1])
        if owner >= 0:
            seen.add(owner)
    for fleet in fleets:
        owner = int(fleet[1])
        if owner >= 0:
            seen.add(owner)

    if seen:
        inferred = max(seen) + 1
        if inferred >= 3:
            return 4
        if inferred == 2:
            return 2

    if player_id is not None and int(player_id) >= 2:
        return 4
    if prior_num_agents in (2, 4):
        return int(prior_num_agents)
    return 2


def infer_num_agents_from_initial_planets(initial_planets: Sequence[Sequence[float]]) -> int:
    return infer_num_agents_from_live_state(initial_planets, (), None, 2)


def seat_relative_owners(num_agents: int, player_id: int) -> tuple[int, int, int]:
    if num_agents == 2:
        if player_id == 0:
            return -1, -1, 1
        return -1, -1, 0
    table = {
        0: (2, 1, 3),
        1: (0, 3, 2),
        2: (3, 0, 1),
        3: (1, 2, 0),
    }
    return table.get(player_id, (-1, -1, -1))


def seat_canonical_transform(
    num_agents: int,
    player_id: int,
    board_size: float,
) -> tuple[float, float, float, float, float, float]:
    if num_agents == 2:
        if player_id == 0:
            return 1.0, 0.0, 0.0, 1.0, 0.0, 0.0
        return -1.0, 0.0, 0.0, -1.0, board_size, board_size
    table = {
        0: (1.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        1: (0.0, 1.0, -1.0, 0.0, 0.0, board_size),
        2: (0.0, -1.0, 1.0, 0.0, board_size, 0.0),
        3: (-1.0, 0.0, 0.0, -1.0, board_size, board_size),
    }
    return table.get(player_id, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0))


def enemy_owner_norm(
    num_agents: int,
    player_id: int,
    owner: int,
) -> float:
    if owner < 0:
        return -1.0
    cw_p, ccw_p, diag_p = seat_relative_owners(num_agents, player_id)
    if owner == cw_p:
        return -1.0 / 3.0
    if owner == ccw_p:
        return 1.0 / 3.0
    if owner == diag_p:
        return 1.0
    return -1.0


def seat_ordered_planet_indices(
    planets: Sequence[Sequence[float]],
    initial_planets: Sequence[Sequence[float]],
    player_id: int,
    num_agents: int,
    board_size: float,
) -> tuple[list[int], list[int]]:
    init_lookup = {
        int(planet[0]): (float(planet[2]), float(planet[3]))
        for planet in initial_planets
    }
    xx, xy, yx, yy, ox, oy = seat_canonical_transform(num_agents, player_id, board_size)

    def _key(index: int) -> tuple[float, float, int]:
        planet = planets[index]
        init_x, init_y = init_lookup.get(
            int(planet[0]),
            (float(planet[2]), float(planet[3])),
        )
        return (
            ox + xx * init_x + xy * init_y,
            oy + yx * init_x + yy * init_y,
            int(planet[0]),
        )

    mine = [idx for idx, planet in enumerate(planets) if int(planet[1]) == player_id]
    enemy = [idx for idx, planet in enumerate(planets) if int(planet[1]) != player_id]
    mine.sort(key=_key)
    enemy.sort(key=_key)
    return mine, enemy
