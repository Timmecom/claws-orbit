from __future__ import annotations

MAX_PLANETS = 44
PLANET_FEATS = 33
GLOBAL_OFFSET = 2904

PLANET_FEATURES = {
    0: "active slot flag",
    1: "comet flag",
    2: "neutral flag",
    3: "enemy owner class",
    4: "clockwise opponent flag",
    5: "counter-clockwise opponent flag",
    6: "diagonal opponent flag",
    7: "rotated x-position",
    8: "rotated y-position",
    9: "rotated x-velocity",
    10: "rotated y-velocity",
    11: "radius",
    12: "production",
    13: "raw ships",
    14: "log ships",
    15: "share of all ships",
    16: "share of max production",
    17: "x-offset from strategic centroid",
    18: "y-offset from strategic centroid",
    19: "inside centroid radius",
    20: "radial centroid strength",
    21: "line to centroid crosses sun",
    22: "friendly inbound fleet count",
    23: "enemy inbound fleet count",
    24: "nearby fleet density",
    25: "mid-range fleet density",
    26: "rotating flag",
    27: "orbital radius",
    28: "orbital angle component A",
    29: "orbital angle component B",
    30: "production minus mean",
    31: "targetability score",
    32: "path to nearest owned crosses sun",
}

GLOBAL_FEATURES = {
    0: "elapsed step fraction",
    1: "angular velocity magnitude",
    2: "steps until next comet event",
    3: "number of agents",
    4: "alive players",
    5: "strategic centroid x",
    6: "strategic centroid y",
    7: "centroid radius",
    8: "friendly share of ships",
    9: "friendly share of production",
    10: "friendly share of active fleets",
    11: "signed ship margin",
    12: "friendly ships divided by leader ships",
    13: "log friendly total ships",
    14: "log enemy total ships",
    15: "friendly planet count",
    16: "enemy planet count",
    17: "active launch pressure",
    18: "remaining steps",
    19: "reserved",
    20: "total planet count",
    21: "total production",
    22: "average production per planet",
    23: "planet-count-to-production ratio",
    24: "average production delta",
}


def obs_grid(obs: list[float]) -> dict:
    values = list(obs)
    my = values[:MAX_PLANETS * PLANET_FEATS]
    enemy = values[MAX_PLANETS * PLANET_FEATS:GLOBAL_OFFSET]
    globals_slice = values[GLOBAL_OFFSET:GLOBAL_OFFSET + 25]
    return {
        "my_planets": [my[i * PLANET_FEATS:(i + 1) * PLANET_FEATS] for i in range(MAX_PLANETS)],
        "enemy_planets": [enemy[i * PLANET_FEATS:(i + 1) * PLANET_FEATS] for i in range(MAX_PLANETS)],
        "globals": globals_slice,
    }


def decode_centroid(globals_slice: list[float], board_size: float = 100.0) -> dict:
    return {
        "x": float(globals_slice[5]) * board_size if len(globals_slice) > 5 else 50.0,
        "y": float(globals_slice[6]) * board_size if len(globals_slice) > 6 else 50.0,
        "radius": float(globals_slice[7]) * board_size if len(globals_slice) > 7 else 0.0,
    }


def slot_to_planet_id(replay, step_index: int, perspective_player: int = 0) -> dict[int, int]:
    step = replay.step_at(step_index)
    mine = sorted([p for p in step.planets if p.owner == perspective_player], key=lambda p: p.id)
    enemy = sorted([p for p in step.planets if p.owner != perspective_player], key=lambda p: p.id)
    ordered = (mine + enemy)[:MAX_PLANETS]
    return {idx: planet.id for idx, planet in enumerate(ordered)}


def label_for_index(index: int) -> str:
    if index >= GLOBAL_OFFSET:
        return f"global[{index - GLOBAL_OFFSET}] {GLOBAL_FEATURES.get(index - GLOBAL_OFFSET, 'unknown')}"
    block = "my" if index < 1452 else "enemy"
    local = index if block == "my" else index - 1452
    slot = local // PLANET_FEATS
    feat = local % PLANET_FEATS
    return f"{block}_planet[{slot}].{PLANET_FEATURES.get(feat, 'unknown')}"


def top_activations(obs: list[float], limit: int = 24) -> list[dict]:
    ranked = sorted(enumerate(obs), key=lambda item: abs(float(item[1])), reverse=True)[:limit]
    return [{"index": idx, "label": label_for_index(idx), "value": float(value)} for idx, value in ranked]
