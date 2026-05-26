from __future__ import annotations

import argparse
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PYTHON_VERSION = ROOT / "python_version"
TEST_AGENTS = ROOT / "test_agents_v1"
for path in (PYTHON_VERSION, TEST_AGENTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from orbit_wars_rs_bootstrap import ensure_orbit_wars_rs

orbit_wars_rs = ensure_orbit_wars_rs()

from arena_core import V3_ACTION_CHANNELS, V3_MAX_NORMAL_PLANETS, v2_actions_to_v3
from orbit_env import ACTION_CHANNELS, MAX_PLANETS
from orbit_env_v3 import v3_1_actions_to_v3
from arena_core import DEFAULT_REPLAY_DIR, save_replay, snapshot_env


@dataclass(frozen=True)
class ShotCase:
    seed: int
    mode: str
    player: int
    source_slot: int
    target_slot: int
    source_id: int
    target_id: int
    target_owner: int
    target_ships: float
    target_radius: float
    target_rotates: bool
    source_ships: float
    compiled_ships: int
    compiled_angle: float
    eta_est: float
    boosted_source_ships: float
    advance_steps: int


def canonical_xy(num_agents: int, player: int, x: float, y: float) -> tuple[float, float]:
    if num_agents == 2 and player == 1:
        return 100.0 - x, 100.0 - y
    if num_agents == 4:
        if player == 1:
            return y, 100.0 - x
        if player == 2:
            return 100.0 - x, 100.0 - y
        if player == 3:
            return 100.0 - y, x
    return x, y


def sorted_mine_enemy(planets: list[dict[str, Any]], player: int, num_agents: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    def key(p: dict[str, Any]) -> tuple[float, float, int]:
        x, y = canonical_xy(num_agents, player, float(p["init_x"]), float(p["init_y"]))
        return x, y, int(p["id"])

    non_comet = [p for p in planets if not p["is_comet"]]
    mine = sorted([p for p in non_comet if int(p["owner"]) == player], key=key)
    enemy = sorted([p for p in non_comet if int(p["owner"]) != player], key=key)
    return mine, enemy


def planet_dicts(raw_planets: list[Any]) -> list[dict[str, Any]]:
    out = []
    for p in raw_planets:
        if isinstance(p, dict):
            out.append(p)
        else:
            out.append(
                {
                    "id": int(p[0]),
                    "owner": int(p[1]),
                    "x": float(p[2]),
                    "y": float(p[3]),
                    "radius": float(p[4]),
                    "ships": float(p[5]),
                    "production": float(p[6]),
                    "init_x": float(p[7]) if len(p) > 7 else float(p[2]),
                    "init_y": float(p[8]) if len(p) > 8 else float(p[3]),
                    "is_comet": bool(p[9]) if len(p) > 9 else False,
                }
            )
    return out


def clone_state(env: Any, idx: int = 0) -> tuple[list[tuple], list[tuple], list[tuple], float, int, int, int]:
    planets = env.debug_get_planets(idx)
    fleets = env.debug_get_fleets(idx)
    comets = env.debug_get_comets(idx) if hasattr(env, "debug_get_comets") else []
    angular_velocity = float(env.debug_angular_velocity(idx)) if hasattr(env, "debug_angular_velocity") else 0.0
    step_count = int(env.debug_step_count(idx)) if hasattr(env, "debug_step_count") else 0
    next_fleet_id = int(env.debug_next_fleet_id(idx)) if hasattr(env, "debug_next_fleet_id") else len(fleets)
    next_planet_id = int(env.debug_next_planet_id(idx)) if hasattr(env, "debug_next_planet_id") else (max(int(p[0]) for p in planets) + 1)
    return planets, fleets, comets, angular_velocity, step_count, next_fleet_id, next_planet_id


def restore_state(env: Any, state: tuple, idx: int = 0) -> None:
    planets, fleets, comets, angular_velocity, step_count, next_fleet_id, next_planet_id = state
    env.debug_set_state(
        idx,
        planets=planets,
        fleets=fleets,
        comets=comets,
        angular_velocity=angular_velocity,
        step_count=step_count,
        next_fleet_id=next_fleet_id,
        next_planet_id=next_planet_id,
    )


def boost_source_planet(env: Any, source_id: int, player: int, ships: float, idx: int = 0) -> None:
    planets, fleets, comets, angular_velocity, step_count, next_fleet_id, next_planet_id = clone_state(env, idx)
    boosted = []
    for p in planets:
        if int(p[0]) == source_id:
            q = list(p)
            q[1] = player
            q[5] = float(ships)
            boosted.append(tuple(q))
        else:
            boosted.append(p)
    env.debug_set_state(
        idx,
        planets=boosted,
        fleets=fleets,
        comets=comets,
        angular_velocity=angular_velocity,
        step_count=step_count,
        next_fleet_id=next_fleet_id,
        next_planet_id=next_planet_id,
    )


def make_env(mode: str, seed: int):
    if mode == "v2":
        env = orbit_wars_rs.VectorizedOrbitWars(num_envs=1, num_agents=2, seed=seed, auto_reset=False)
    else:
        env = orbit_wars_rs.VectorizedOrbitWarsV3(num_envs=1, num_agents=2, seed=seed, auto_reset=False)
    env.reset_learner(0)
    return env


def make_action(mode: str, source_slot: int, target_slot: int) -> np.ndarray:
    if mode == "v2":
        action = np.zeros((MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)
        action[source_slot] = (1.0, float(target_slot), 3.0)
        return action
    if mode == "v3":
        action = np.zeros((V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS), dtype=np.float32)
        action[source_slot] = (2.0, float(target_slot), 4.0)
        return action
    if mode == "v3.1":
        action31 = np.zeros((V3_MAX_NORMAL_PLANETS, 2), dtype=np.float32)
        action31[source_slot] = (1.0, float(target_slot))
        return v3_1_actions_to_v3(action31)
    raise ValueError(mode)


def compile_action(env: Any, mode: str, player: int, action: np.ndarray) -> list[tuple[int, float, int]]:
    if mode == "v2":
        return [(int(src), float(angle), int(ships)) for src, angle, ships in env.debug_compile_nn_action_row(0, player, action)]
    return [(int(src), float(angle), int(ships)) for src, angle, ships in env.debug_compile_v3_action_row(0, player, action)]


def step_single_action(env: Any, mode: str, player: int, action: np.ndarray) -> None:
    if mode == "v2":
        actions = np.zeros((1, 2, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)
        actions[0, player] = action
        env.step_compile(actions, learner_idx=0)
        return
    actions = np.zeros((1, 2, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS), dtype=np.float32)
    actions[0, player] = action
    env.step_compile(actions, learner_idx=0)


def step_noop(env: Any, mode: str) -> None:
    if mode == "v2":
        env.step_compile(np.zeros((1, 2, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32), learner_idx=0)
    else:
        env.step_compile(np.zeros((1, 2, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS), dtype=np.float32), learner_idx=0)


def target_slot_for_enemy(enemy_slot: int) -> int:
    return V3_MAX_NORMAL_PLANETS + enemy_slot


def estimate_eta(src: dict[str, Any], tgt: dict[str, Any], ships: int) -> float:
    speed = 1.0 + (float(orbit_wars_rs.SHIP_SPEED) - 1.0) * (math.log(max(ships, 1.0)) / math.log(1000.0)) ** 1.5
    speed = max(1.0, min(float(orbit_wars_rs.SHIP_SPEED), speed))
    return math.hypot(float(src["x"]) - float(tgt["x"]), float(src["y"]) - float(tgt["y"])) / speed


def rotates(p: dict[str, Any]) -> bool:
    r = math.hypot(float(p["init_x"]) - 50.0, float(p["init_y"]) - 50.0)
    return (not bool(p["is_comet"])) and r + float(p["radius"]) < float(orbit_wars_rs.ROTATION_RADIUS_LIMIT)


def advance_game(env: Any, mode: str, num_steps: int) -> None:
    """Advance the game by num_steps with no-op actions."""
    for _ in range(num_steps):
        step_noop(env, mode)


def build_cases_for_seed(mode: str, seed: int, max_cases_per_seed: int, source_ships: float, advance_steps: int = 0) -> list[ShotCase]:
    env = make_env(mode, seed)
    if advance_steps > 0:
        advance_game(env, mode, advance_steps)
    base_state = clone_state(env)
    planets = planet_dicts(env.debug_get_planets(0))
    cases: list[ShotCase] = []
    for player in (0, 1):
        mine, enemy = sorted_mine_enemy(planets, player, 2)
        for source_slot, src in enumerate(mine):
            if source_slot >= V3_MAX_NORMAL_PLANETS:
                continue
            for enemy_slot, tgt in enumerate(enemy):
                target_slot = target_slot_for_enemy(enemy_slot)
                action = make_action(mode, source_slot, target_slot)
                restore_state(env, base_state)
                boost_source_planet(env, int(src["id"]), player, source_ships)
                compiled = compile_action(env, mode, player, action)
                src_moves = [m for m in compiled if m[0] == int(src["id"])]
                if len(src_moves) != 1:
                    continue
                _, angle, ships = src_moves[0]
                cases.append(
                    ShotCase(
                        seed=seed,
                        mode=mode,
                        player=player,
                        source_slot=source_slot,
                        target_slot=target_slot,
                        source_id=int(src["id"]),
                        target_id=int(tgt["id"]),
                        target_owner=int(tgt["owner"]),
                        target_ships=float(tgt["ships"]),
                        target_radius=float(tgt["radius"]),
                        target_rotates=rotates(tgt),
                        source_ships=float(src["ships"]),
                        compiled_ships=ships,
                        compiled_angle=angle,
                        eta_est=estimate_eta(src, tgt, ships),
                        boosted_source_ships=source_ships,
                        advance_steps=advance_steps,
                    )
                )
                if len(cases) >= max_cases_per_seed:
                    env.close() if hasattr(env, "close") else None
                    return cases
    env.close() if hasattr(env, "close") else None
    return cases


def fleet_speed(ships: float) -> float:
    s = max(ships, 1.0)
    raw = 1.0 + (float(orbit_wars_rs.SHIP_SPEED) - 1.0) * (math.log(s) / math.log(1000.0)) ** 1.5
    return max(1.0, min(float(orbit_wars_rs.SHIP_SPEED), raw))


def point_segment_dist_sq(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    if dx == 0.0 and dy == 0.0:
        return (px - ax) ** 2 + (py - ay) ** 2
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    cx, cy = ax + t * dx, ay + t * dy
    return (px - cx) ** 2 + (py - cy) ** 2


def classify_fleet_death(
    fleet_x: float, fleet_y: float, fleet_angle: float, fleet_ships: float,
    planets: list[dict[str, Any]], target_id: int,
) -> str:
    """Classify why a fleet was removed.

    The engine checks in order: planet collision → OOB → sun.
    We replicate the same priority: if any planet is plausibly close
    to the fleet's path, it's a planet hit.  Only if NO planet is
    nearby do we check bounds / sun.
    """
    speed = fleet_speed(fleet_ships)
    nx = fleet_x + math.cos(fleet_angle) * speed
    ny = fleet_y + math.sin(fleet_angle) * speed
    board = float(orbit_wars_rs.BOARD_SIZE)
    center = float(orbit_wars_rs.CENTER)
    sun_r = float(orbit_wars_rs.SUN_RADIUS)

    goes_oob = nx < 0.0 or nx > board or ny < 0.0 or ny > board
    sun_d2 = point_segment_dist_sq(center, center, fleet_x, fleet_y, nx, ny)
    hits_sun = sun_d2 < sun_r * sun_r

    # Check every planet.  The engine uses swept_pair_hit which
    # accounts for both fleet AND planet motion within the tick.
    # We approximate: distance from (static) planet center to the
    # fleet's movement segment.  A planet that moves ≤ v_planet per
    # tick could have been up to v_planet closer during the sweep.
    # For orbiting planets v_planet ≈ r_orbit * ω ≤ 2.5, for comets
    # higher but we keep a generous margin.
    hit_target = False
    hit_other = False
    for p in planets:
        pid = int(p["id"])
        px, py_ = float(p["x"]), float(p["y"])
        pr = float(p["radius"])
        d2 = point_segment_dist_sq(px, py_, fleet_x, fleet_y, nx, ny)
        # Tight threshold: planet radius.  We're checking against the
        # planet's POST-step position; the planet moved ≤ ~2.5 units
        # this tick, so the real swept distance could be up to ~2.5
        # smaller.  Use pr + 3.0 as a safe bound.
        threshold = pr + 3.0
        if d2 < threshold * threshold:
            if pid == target_id:
                hit_target = True
            else:
                hit_other = True

    # Engine priority: planet check first, then OOB, then sun.
    # If a planet is nearby, the engine would have resolved combat
    # there, even if the fleet also would have gone OOB.
    if hit_target:
        return "target_combat_loss"
    if hit_other:
        return "other_planet_combat"
    # No planet near the path — true geometric miss.
    if goes_oob:
        return "bounds_miss"
    if hits_sun:
        return "sun_miss"
    return "unknown_loss"


def strip_env_to_pair(env: Any, source_id: int, target_id: int, player: int, ships: float, idx: int = 0) -> None:
    """Remove all planets except source and target, boost source ships."""
    planets, fleets, comets, angular_velocity, step_count, next_fleet_id, next_planet_id = clone_state(env, idx)
    kept = []
    for p in planets:
        pid = int(p[0])
        if pid == source_id:
            q = list(p)
            q[1] = player
            q[5] = float(ships)
            kept.append(tuple(q))
        elif pid == target_id:
            kept.append(p)
    env.debug_set_state(
        idx,
        planets=kept,
        fleets=[],
        comets=[],
        angular_velocity=angular_velocity,
        step_count=step_count,
        next_fleet_id=next_fleet_id,
        next_planet_id=next_planet_id,
    )


def identify_hit_planet(
    prev_planets: list[dict[str, Any]],
    curr_planets: list[dict[str, Any]],
    fleet_owner: int,
) -> int | None:
    """Identify which planet a fleet hit by diffing planet states across a step.

    Returns the planet id that shows abnormal ship/owner change, or None if the
    fleet went OOB or hit the sun (no planet interaction).
    """
    prev_map = {int(p["id"]): p for p in prev_planets}
    for p in curr_planets:
        pid = int(p["id"])
        prev = prev_map.get(pid)
        if prev is None:
            continue
        prev_owner = int(prev["owner"])
        curr_owner = int(p["owner"])
        if curr_owner != prev_owner:
            return pid
        prod = float(prev["production"]) if prev_owner != -1 else 0.0
        expected = float(prev["ships"]) + prod
        delta = float(p["ships"]) - expected
        if abs(delta) > 0.5:
            return pid
    return None


def classify_miss(fx: float, fy: float, angle: float, ships: float) -> str:
    """Classify a geometric miss (no planet interaction) as bounds or sun."""
    speed = fleet_speed(ships)
    nx = fx + math.cos(angle) * speed
    ny = fy + math.sin(angle) * speed
    board = float(orbit_wars_rs.BOARD_SIZE)
    center = float(orbit_wars_rs.CENTER)
    sun_r = float(orbit_wars_rs.SUN_RADIUS)
    if nx < 0.0 or nx > board or ny < 0.0 or ny > board:
        return "bounds_miss"
    sun_d2 = point_segment_dist_sq(center, center, fx, fy, nx, ny)
    if sun_d2 < sun_r * sun_r:
        return "sun_miss"
    return "unknown_miss"


def run_case(case: ShotCase, max_steps: int) -> dict[str, Any]:
    env = make_env(case.mode, case.seed)
    if case.advance_steps > 0:
        advance_game(env, case.mode, case.advance_steps)
    boost_source_planet(env, case.source_id, case.player, case.boosted_source_ships)
    action = make_action(case.mode, case.source_slot, case.target_slot)

    # Fire the shot (compile + step atomically).
    step_single_action(env, case.mode, case.player, action)

    best_distance = None
    last_fleet_x = last_fleet_y = last_fleet_angle = last_fleet_ships = 0.0

    for step in range(1, max_steps + 1):
        # Snapshot state BEFORE stepping.
        prev_planets = planet_dicts(env.debug_get_planets(0))
        fleets_raw = env.debug_get_fleets(0)
        fleet = next(
            (f for f in fleets_raw if int(f[5]) == case.source_id and int(f[1]) == case.player),
            None,
        )
        if fleet is not None:
            last_fleet_x = float(fleet[2])
            last_fleet_y = float(fleet[3])
            last_fleet_angle = float(fleet[4])
            last_fleet_ships = float(fleet[6])
            tgt = next((p for p in prev_planets if int(p["id"]) == case.target_id), None)
            if tgt:
                d = math.hypot(last_fleet_x - float(tgt["x"]), last_fleet_y - float(tgt["y"]))
                best_distance = d if best_distance is None else min(best_distance, d)

        # Check if target already captured (from previous step's combat).
        tgt_prev = next((p for p in prev_planets if int(p["id"]) == case.target_id), None)
        if tgt_prev is not None and int(tgt_prev["owner"]) == case.player:
            return {
                "outcome": "target_captured",
                "steps": step,
                "best_distance": best_distance,
                "hit_planet_id": case.target_id,
            }

        if fleet is None:
            # Fleet already gone before we stepped — it was removed last step.
            # (Shouldn't happen on step 1 because we read state after fire step.)
            return {
                "outcome": "fleet_gone_early",
                "steps": step,
                "best_distance": best_distance,
                "hit_planet_id": None,
            }

        # Step with no actions.
        step_noop(env, case.mode)

        # Read state AFTER stepping.
        curr_planets = planet_dicts(env.debug_get_planets(0))
        fleets_after = env.debug_get_fleets(0)
        fleet_after = next(
            (f for f in fleets_after if int(f[5]) == case.source_id and int(f[1]) == case.player),
            None,
        )

        if fleet_after is None:
            # Fleet disappeared this step. Classify by planet diff.
            hit_pid = identify_hit_planet(prev_planets, curr_planets, case.player)
            if hit_pid is not None:
                if hit_pid == case.target_id:
                    tgt_now = next((p for p in curr_planets if int(p["id"]) == case.target_id), None)
                    if tgt_now and int(tgt_now["owner"]) == case.player:
                        outcome = "target_captured"
                    else:
                        outcome = "target_combat_loss"
                else:
                    outcome = "other_planet_hit"
                return {
                    "outcome": outcome,
                    "steps": step,
                    "best_distance": best_distance,
                    "hit_planet_id": hit_pid,
                }
            # No planet interaction — geometric miss.
            miss_type = classify_miss(
                last_fleet_x, last_fleet_y, last_fleet_angle, last_fleet_ships,
            )
            return {
                "outcome": miss_type,
                "steps": step,
                "best_distance": best_distance,
                "hit_planet_id": None,
            }

    return {
        "outcome": "timeout",
        "steps": max_steps,
        "best_distance": best_distance,
        "hit_planet_id": None,
    }


def make_replay(case: ShotCase, max_steps: int, replay_dir: Path) -> tuple[str, Path]:
    env = make_env(case.mode, case.seed)
    boost_source_planet(env, case.source_id, case.player, case.boosted_source_ships)
    initial_planets = planet_dicts(env.debug_get_planets(0))
    initial_owner = {int(p["id"]): int(p["owner"]) for p in initial_planets}
    labels = [f"bench-{case.mode}-p0", f"bench-{case.mode}-p1"]
    role_map = ["A", "B"]
    frames = [snapshot_env(env, 0, 2, role_map, labels)]
    action = make_action(case.mode, case.source_slot, case.target_slot)
    step_single_action(env, case.mode, case.player, action)
    frames.append(snapshot_env(env, 0, 2, role_map, labels))

    outcome = "timeout"
    for step in range(1, max_steps + 1):
        planets = planet_dicts(env.debug_get_planets(0))
        target = next((p for p in planets if int(p["id"]) == case.target_id), None)
        fleets = env.debug_get_fleets(0)
        fleet = next((f for f in fleets if int(f[5]) == case.source_id and int(f[1]) == case.player), None)
        if target is not None and int(target["owner"]) == case.player:
            outcome = "target_hit"
            break
        if fleet is None:
            hit_planets = [
                p for p in planets
                if int(p["id"]) != case.target_id
                and initial_owner.get(int(p["id"])) != case.player
                and int(p["owner"]) == case.player
            ]
            outcome = f"other_planet_hit_{int(hit_planets[0]['id'])}" if hit_planets else "missed_outright"
            break
        step_noop(env, case.mode)
        frames.append(snapshot_env(env, 0, 2, role_map, labels))

    replay = {
        "config": {
            "boardSize": float(orbit_wars_rs.BOARD_SIZE),
            "sunX": float(orbit_wars_rs.CENTER),
            "sunY": float(orbit_wars_rs.CENTER),
            "sunRadius": float(orbit_wars_rs.SUN_RADIUS),
            "totalSteps": int(orbit_wars_rs.EPISODE_STEPS),
            "shipSpeed": float(orbit_wars_rs.SHIP_SPEED),
        },
        "frames": frames,
        "numPlayers": 2,
        "agentNames": labels,
        "match": {
            "seed": case.seed,
            "winnerSeats": [],
            "winnerRoles": [],
            "winnerLabels": [],
            "roleMap": role_map,
            "specs": [case.mode, case.mode],
            "kinds": ["shooting_benchmark", "shooting_benchmark"],
            "createdAt": "shooting-benchmark",
            "benchmarkCase": case.__dict__,
            "benchmarkOutcome": outcome,
        },
    }
    name = (
        f"shooting_{case.mode.replace('.', '_')}_seed{case.seed}_p{case.player}_"
        f"src{case.source_id}_tgt{case.target_id}_{outcome}"
    )
    return outcome, save_replay(replay, replay_dir, replay_name=name)


def summarize(rows: list[dict[str, Any]]) -> None:
    by_mode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_mode[row["mode"]].append(row)
    for mode in sorted(by_mode):
        items = by_mode[mode]
        total = len(items)
        outcome_counts = Counter(row["outcome"] for row in items)

        miss_outcomes = ("bounds_miss", "sun_miss", "unknown_miss")
        misses = [r for r in items if r["outcome"] in miss_outcomes]
        target_hits = sum(1 for r in items if r["outcome"] in ("target_captured", "target_combat_loss"))
        other_hits = sum(1 for r in items if r["outcome"] == "other_planet_hit")

        print(f"\n{'='*60}")
        print(f"{mode}: {total} shots  ({int(items[0]['boosted_source_ships'])} ships)")
        print(f"{'='*60}")
        print(f"  Outcome breakdown:")
        for key, value in outcome_counts.most_common():
            print(f"    {key:24s} {value:5d}  {value / total:7.2%}")
        print(f"  ---")
        print(f"  Target hit rate:      {target_hits:5d}/{total}  {target_hits / total:7.2%}")
        print(f"  Other planet hit:     {other_hits:5d}/{total}  {other_hits / total:7.2%}")
        print(f"  TRUE MISSES (OOB/sun):{len(misses):5d}/{total}  {len(misses) / total:7.2%}")

        for rot in (True, False):
            group = [r for r in items if bool(r["target_rotates"]) == rot]
            if not group:
                continue
            label = "rotating" if rot else "static"
            g_miss = sum(1 for r in group if r["outcome"] in miss_outcomes)
            g_hit = sum(1 for r in group if r["outcome"] in ("target_captured", "target_combat_loss"))
            g_total = len(group)
            print(f"  {label:10s} target_hit: {g_hit:3d}/{g_total:4d}  {g_hit / g_total:7.2%}   miss: {g_miss:3d}/{g_total:4d}  {g_miss / g_total:7.2%}")

        if misses:
            print(f"  --- miss details (first 20) ---")
            for row in misses[:20]:
                print(
                    f"   seed={row['seed']} p={row['player']} "
                    f"src={row['source_id']} tgt={row['target_id']} "
                    f"ships={row['compiled_ships']} tgt_ships={row['target_ships']:.0f} "
                    f"tgt_r={row['target_radius']:.2f} tgt_rot={'Y' if row['target_rotates'] else 'N'} "
                    f"eta={row['eta_est']:.1f} best_d={row['best_distance']} "
                    f"step={row['steps']} hit_pid={row['hit_planet_id']}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark target-pointer shooting accuracy for V2/V3/V3.1 compile paths.")
    parser.add_argument("--seeds", type=int, default=25)
    parser.add_argument("--cases-per-seed", type=int, default=12)
    parser.add_argument("--max-steps", type=int, default=160)
    parser.add_argument("--modes", nargs="+", default=["v2", "v3", "v3.1"], choices=["v2", "v3", "v3.1"])
    parser.add_argument("--source-ships", type=float, default=1000.0, help="Ships placed on the selected source before compiling/firing.")
    parser.add_argument("--advance-steps", type=int, default=0, help="Advance game by this many steps before firing (0 = fire at step 0).")
    parser.add_argument("--write-replays", type=int, default=0, help="Write this many outright-miss benchmark cases as viewer replays.")
    parser.add_argument("--replay-dir", type=Path, default=DEFAULT_REPLAY_DIR / "shooting_benchmark")
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    replay_cases: list[ShotCase] = []
    for mode in args.modes:
        for seed in range(args.seeds):
            cases = build_cases_for_seed(mode, seed, args.cases_per_seed, args.source_ships, args.advance_steps)
            for case in cases:
                result = run_case(case, args.max_steps)
                miss_outcomes = ("bounds_miss", "sun_miss", "unknown_miss")
                if args.write_replays and result["outcome"] in miss_outcomes and len(replay_cases) < args.write_replays:
                    replay_cases.append(case)
                bd = result["best_distance"]
                rows.append(
                    {
                        **case.__dict__,
                        "outcome": result["outcome"],
                        "steps": result["steps"],
                        "best_distance": None if bd is None else round(bd, 4),
                        "hit_planet_id": result["hit_planet_id"],
                    }
                )
    summarize(rows)
    if replay_cases:
        print("\nWrote benchmark replays:")
        for case in replay_cases:
            outcome, path = make_replay(case, args.max_steps, args.replay_dir)
            print(f"  {outcome:16s} {path}")


if __name__ == "__main__":
    main()
