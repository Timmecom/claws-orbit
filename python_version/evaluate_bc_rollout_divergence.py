"""Evaluate V3.1 BC rollout divergence from recorded replay states.

The evaluated seat is controlled by a deterministic V3.1 policy. Every other
seat uses the action recorded in the replay, passed to the engine as raw Kaggle
move triples so partial and duplicate-source opponent launches are preserved.

Replay timing follows the offline extractor contract:
    state row i (pre-action) + action row i+1 -> state row i+1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np
import torch

import orbit_wars as py_orbit
from orbit_wars_rs_bootstrap import ensure_orbit_wars_rs

orbit_wars_rs = ensure_orbit_wars_rs()

from offline.extract_transitions import _load_replay
from offline.replay_codec import (
    BOARD_SIZE,
    FleetIndex,
    MAX_PLANETS,
    ReplayDecoder,
    StepState,
    decode_state_from_obs,
    obs_validity,
)
from orbit_contract import seat_ordered_planet_indices
from orbit_env_v3 import v3_1_actions_to_v3
from train_bc_v31 import build_policy


STEP_BUCKETS = (
    ("0-9", 0, 10),
    ("10-29", 10, 30),
    ("30-59", 30, 60),
    ("60-89", 60, 90),
    ("90-119", 90, 120),
)


@dataclass(frozen=True)
class SemanticMove:
    source: int
    target: int | None
    amount: int


@dataclass
class StateDiff:
    equal: bool
    planet_owner_mismatches: int
    planet_missing: int
    planet_numeric_l1: float
    planet_numeric_max: float
    fleet_unmatched: int
    fleet_numeric_l1: float
    fleet_numeric_max: float
    comet_mismatches: int
    step_mismatch: bool
    next_planet_id_mismatch: bool
    next_fleet_id_mismatch: bool


class PythonReplayRollout:
    """Raw-action rollout using the original reference interpreter."""

    def __init__(self, state: StepState, episode_seed: int):
        self.num_agents = state.num_agents
        self.initial_state = state
        self.env = SimpleNamespace(
            configuration=SimpleNamespace(
                episodeSteps=500,
                shipSpeed=6.0,
                cometSpeed=4.0,
            ),
            done=False,
            info={"seed": int(episode_seed)},
        )
        self.state = self._build_state(state)

    def _build_state(self, state: StepState):
        planets = [[x for x in p[:7]] for p in state.planets]
        fleets = [[x for x in f] for f in state.fleets]
        initial_planets = [[x for x in p[:7]] for p in state.initial_planets]
        comets = [
            {
                "planet_ids": [int(x) for x in comet[0]],
                "paths": [
                    [[float(x), float(y)] for x, y in path]
                    for path in comet[1]
                ],
                "path_index": int(comet[2]),
            }
            for comet in state.comets
        ]
        comet_ids = sorted(int(x) for x in state.comet_ids)
        cells = []
        for seat in range(self.num_agents):
            obs = SimpleNamespace(
                planets=planets,
                fleets=fleets,
                initial_planets=initial_planets,
                angular_velocity=state.angular_velocity,
                step=state.step_count,
                next_fleet_id=state.next_fleet_id,
                comets=comets,
                comet_planet_ids=comet_ids,
                player=seat,
            )
            cells.append(
                SimpleNamespace(
                    observation=obs,
                    action=[],
                    status="ACTIVE",
                    reward=0,
                )
            )
        return cells

    def step(self, actions: list[list]) -> None:
        for seat, moves in enumerate(_engine_actions(actions)):
            self.state[seat].action = [
                [int(source), float(angle), float(ships)]
                for source, angle, ships in moves
            ]
        py_orbit.interpreter(self.state, self.env)
        next_step = int(self.state[0].observation.step) + 1
        for cell in self.state:
            cell.observation.step = next_step

    def snapshot(self) -> StepState:
        obs = self.state[0].observation
        comet_ids = set(int(x) for x in obs.comet_planet_ids)
        initial_by_id = {
            int(p[0]): p for p in obs.initial_planets
        }
        planets = []
        planet_rows = []
        for p in obs.planets:
            pid = int(p[0])
            initial = initial_by_id.get(pid, p)
            planets.append(
                (
                    pid,
                    int(p[1]),
                    float(p[2]),
                    float(p[3]),
                    float(p[4]),
                    float(p[5]),
                    float(p[6]),
                    float(initial[2]),
                    float(initial[3]),
                    pid in comet_ids,
                )
            )
            if pid not in comet_ids:
                planet_rows.append([float(x) for x in p[:7]])
        initial_planets = [
            (
                int(p[0]),
                int(p[1]),
                float(p[2]),
                float(p[3]),
                float(p[4]),
                float(p[5]),
                float(p[6]),
                float(p[2]),
                float(p[3]),
                False,
            )
            for p in obs.initial_planets
        ]
        initial_planet_rows = [
            [float(x) for x in p[:7]]
            for p in obs.initial_planets
            if int(p[0]) not in comet_ids
        ]
        comets = [
            (
                [int(x) for x in comet["planet_ids"]],
                [
                    [(float(x), float(y)) for x, y in path]
                    for path in comet["paths"]
                ],
                int(comet["path_index"]),
            )
            for comet in obs.comets
        ]
        fleets = [
            (
                int(f[0]),
                int(f[1]),
                float(f[2]),
                float(f[3]),
                float(f[4]),
                int(f[5]),
                float(f[6]),
            )
            for f in obs.fleets
        ]
        return StepState(
            planets=planets,
            initial_planets=initial_planets,
            fleets=fleets,
            comets=comets,
            angular_velocity=float(obs.angular_velocity),
            step_count=int(obs.step),
            next_fleet_id=int(obs.next_fleet_id),
            next_planet_id=max((int(p[0]) for p in obs.planets), default=-1) + 1,
            num_agents=self.num_agents,
            comet_ids=comet_ids,
            planet_rows=planet_rows,
            initial_planet_rows=initial_planet_rows,
        )


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _global_obs(step_cells: list[dict]) -> dict:
    for cell in step_cells:
        obs = cell.get("observation") or {}
        if obs.get("planets"):
            return obs
    return {}


def _step_bucket(step: int) -> str | None:
    for name, lo, hi in STEP_BUCKETS:
        if lo <= step < hi:
            return name
    return None


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _load_manifest(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _group_manifest(rows: Iterable[dict]) -> list[dict]:
    grouped: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for row in rows:
        episode_id = int(row["episode_id"])
        grouped[(episode_id, os.path.abspath(row["file"]))].append(row)
    episodes = []
    for (episode_id, file_path), group in grouped.items():
        winners = sorted(int(r["seat"]) for r in group if r.get("won"))
        if not winners:
            continue
        episodes.append(
            {
                "episode_id": episode_id,
                "file": file_path,
                "num_agents": int(group[0]["num_agents"]),
                "n_steps": int(group[0]["n_steps"]),
                "winning_seats": winners,
            }
        )
    return sorted(episodes, key=lambda x: (x["episode_id"], x["file"]))


def _split_accept(episode_id: int, split: str, val_mod: int) -> bool:
    is_val = abs(int(episode_id)) % 10 < val_mod
    if split == "validation":
        return is_val
    if split == "training":
        return not is_val
    return True


def sample_branches(
    episodes: list[dict],
    *,
    split: str,
    val_mod: int,
    max_step: int,
    samples_per_stratum: int,
    seed: int,
) -> list[dict]:
    strata: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for episode in episodes:
        if not _split_accept(episode["episode_id"], split, val_mod):
            continue
        upper = min(max_step, episode["n_steps"] - 1)
        if upper <= 0:
            continue
        for seat in episode["winning_seats"]:
            for bucket, lo, hi in STEP_BUCKETS:
                candidates = list(range(lo, min(hi, upper)))
                for step in candidates:
                    strata[(episode["num_agents"], bucket)].append(
                        {
                            **episode,
                            "seat": seat,
                            "step": step,
                            "bucket": bucket,
                            "split_residue": abs(episode["episode_id"]) % 10,
                        }
                    )

    rng = random.Random(seed)
    selected = []
    for players in (2, 4):
        for bucket, _lo, _hi in STEP_BUCKETS:
            candidates = strata.get((players, bucket), [])
            rng.shuffle(candidates)
            selected.extend(candidates[:samples_per_stratum])
    return selected


def _load_policy(checkpoint: str, device: torch.device):
    meta_path = checkpoint + ".meta.json"
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"checkpoint metadata is required: {meta_path}")
    with open(meta_path, encoding="utf-8") as fh:
        meta = json.load(fh)
    policy = build_policy(meta["policy_kwargs"], 0.0, device)
    try:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(checkpoint, map_location=device)
    policy.load_state_dict(state, strict=True)
    policy.eval()
    return policy, meta


def _policy_action(policy, obs: np.ndarray, device: torch.device) -> np.ndarray:
    tensor = torch.as_tensor(obs[None, :], dtype=torch.float32, device=device)
    with torch.inference_mode():
        actions, _values, _log_prob = policy(tensor, deterministic=True)
    return actions.detach().cpu().numpy().reshape(MAX_PLANETS, 2)


def _state_from_raw_env(raw_env, initial_state: StepState) -> StepState:
    planets = [tuple(p) for p in raw_env.debug_get_planets(0)]
    fleets = [tuple(f) for f in raw_env.debug_get_fleets(0)]
    comets = [tuple(c) for c in raw_env.debug_get_comets(0)]
    planet_rows = [[float(x) for x in p[:7]] for p in planets if not bool(p[9])]
    next_planet_id = max((int(p[0]) for p in planets), default=-1) + 1
    return StepState(
        planets=planets,
        initial_planets=list(initial_state.initial_planets),
        fleets=fleets,
        comets=comets,
        angular_velocity=float(raw_env.debug_angular_velocity(0)),
        step_count=int(raw_env.debug_step_count(0)),
        next_fleet_id=int(raw_env.debug_next_fleet_id(0)),
        next_planet_id=next_planet_id,
        num_agents=initial_state.num_agents,
        comet_ids={int(p[0]) for p in planets if bool(p[9])},
        planet_rows=planet_rows,
        initial_planet_rows=list(initial_state.initial_planet_rows),
    )


def _load_raw_state(raw_env, state: StepState) -> None:
    raw_env.debug_set_state(
        0,
        state.planets,
        state.fleets,
        state.comets,
        state.angular_velocity,
        state.step_count,
        state.next_fleet_id,
        state.next_planet_id,
    )


def _target_slot_to_pid(state: StepState, seat: int) -> dict[int, int]:
    mine, enemy = seat_ordered_planet_indices(
        state.planet_rows,
        state.initial_planet_rows,
        seat,
        state.num_agents,
        BOARD_SIZE,
    )
    result = {}
    for slot, idx in enumerate(mine[:MAX_PLANETS]):
        result[slot] = int(state.planet_rows[idx][0])
    for slot, idx in enumerate(enemy[:MAX_PLANETS]):
        result[MAX_PLANETS + slot] = int(state.planet_rows[idx][0])
    return result


def _model_semantic_moves(
    action_v31: np.ndarray,
    compiled_moves: list,
    state: StepState,
    seat: int,
) -> list[SemanticMove]:
    slot_to_target = _target_slot_to_pid(state, seat)
    mine, _enemy = seat_ordered_planet_indices(
        state.planet_rows,
        state.initial_planet_rows,
        seat,
        state.num_agents,
        BOARD_SIZE,
    )
    source_to_target: dict[int, int] = {}
    for source_slot, idx in enumerate(mine[:MAX_PLANETS]):
        if action_v31[source_slot, 0] <= 0.5:
            continue
        source_pid = int(state.planet_rows[idx][0])
        target_pid = slot_to_target.get(int(action_v31[source_slot, 1]))
        if target_pid is not None:
            source_to_target[source_pid] = target_pid
    return sorted(
        (
            SemanticMove(
                source=int(move[0]),
                target=source_to_target.get(int(move[0])),
                amount=int(round(float(move[2]))),
            )
            for move in compiled_moves
        ),
        key=lambda m: (m.source, -1 if m.target is None else m.target, m.amount),
    )


def _replay_semantic_moves(
    moves: list,
    fleet_index: FleetIndex,
    launch_row: int,
) -> list[SemanticMove]:
    result = []
    for move in moves:
        if not move or len(move) < 3:
            continue
        source, angle, amount = int(move[0]), float(move[1]), float(move[2])
        target = fleet_index.dest(launch_row, source, angle, amount)
        result.append(SemanticMove(source, target, int(round(amount))))
    return sorted(
        result,
        key=lambda m: (m.source, -1 if m.target is None else m.target, m.amount),
    )


def classify_action_difference(
    expected: list[SemanticMove], actual: list[SemanticMove]
) -> dict[str, int]:
    expected_counter = Counter(expected)
    actual_counter = Counter(actual)
    exact_missing = list((expected_counter - actual_counter).elements())
    exact_extra = list((actual_counter - expected_counter).elements())

    missing_by_source = Counter(m.source for m in exact_missing)
    extra_by_source = Counter(m.source for m in exact_extra)
    paired_sources = missing_by_source & extra_by_source
    wrong_target = 0
    amount_mismatch = 0
    for source, count in paired_sources.items():
        exp = [m for m in exact_missing if m.source == source]
        act = [m for m in exact_extra if m.source == source]
        for e, a in zip(exp[:count], act[:count], strict=False):
            if e.target != a.target:
                wrong_target += 1
            elif e.amount != a.amount:
                amount_mismatch += 1
    paired = sum(paired_sources.values())
    return {
        "launch_omission": len(exact_missing) - paired,
        "extra_launch": len(exact_extra) - paired,
        "wrong_target": wrong_target,
        "amount_mismatch": amount_mismatch,
        "unresolved_target": sum(m.target is None for m in expected + actual),
    }


def compiled_actions_equal(expected: list, actual: list, angle_atol: float = 1e-9) -> bool:
    def normalize(moves: list) -> list[tuple[int, float, int]]:
        return sorted(
            (
                int(move[0]),
                float(move[1]),
                int(round(float(move[2]))),
            )
            for move in moves
            if move and len(move) >= 3
        )

    left = normalize(expected)
    right = normalize(actual)
    if len(left) != len(right):
        return False
    for expected_move, actual_move in zip(left, right, strict=True):
        if expected_move[0] != actual_move[0] or expected_move[2] != actual_move[2]:
            return False
        angle_delta = (
            expected_move[1] - actual_move[1] + math.pi
        ) % (2.0 * math.pi) - math.pi
        if abs(angle_delta) > angle_atol:
            return False
    return True


def _fleet_group_key(fleet: tuple, digits: int = 6) -> tuple:
    return (
        int(fleet[1]),
        int(fleet[5]),
        round(float(fleet[6]), digits),
        round(float(fleet[4]), digits),
    )


def compare_states(
    actual: StepState,
    expected: StepState,
    *,
    atol: float,
    fleet_id_aware: bool,
) -> StateDiff:
    actual_planets = {int(p[0]): p for p in actual.planets}
    expected_planets = {int(p[0]): p for p in expected.planets}
    planet_missing = len(set(actual_planets) ^ set(expected_planets))
    owner_mismatches = 0
    planet_l1 = 0.0
    planet_max = 0.0
    for pid in set(actual_planets) & set(expected_planets):
        a, e = actual_planets[pid], expected_planets[pid]
        owner_mismatches += int(int(a[1]) != int(e[1]) or bool(a[9]) != bool(e[9]))
        for idx in (2, 3, 4, 5, 6, 7, 8):
            delta = abs(float(a[idx]) - float(e[idx]))
            planet_l1 += delta
            planet_max = max(planet_max, delta)

    fleet_unmatched = 0
    fleet_l1 = 0.0
    fleet_max = 0.0
    if fleet_id_aware:
        actual_fleets = {int(f[0]): f for f in actual.fleets}
        expected_fleets = {int(f[0]): f for f in expected.fleets}
        fleet_unmatched = len(set(actual_fleets) ^ set(expected_fleets))
        fleet_pairs = [
            (actual_fleets[fid], expected_fleets[fid])
            for fid in set(actual_fleets) & set(expected_fleets)
        ]
    else:
        actual_groups: dict[tuple, list[tuple]] = defaultdict(list)
        expected_groups: dict[tuple, list[tuple]] = defaultdict(list)
        for fleet in actual.fleets:
            actual_groups[_fleet_group_key(fleet)].append(fleet)
        for fleet in expected.fleets:
            expected_groups[_fleet_group_key(fleet)].append(fleet)
        fleet_pairs = []
        for key in set(actual_groups) | set(expected_groups):
            left = sorted(actual_groups.get(key, []), key=lambda f: (f[2], f[3], f[0]))
            right = sorted(expected_groups.get(key, []), key=lambda f: (f[2], f[3], f[0]))
            fleet_unmatched += abs(len(left) - len(right))
            fleet_pairs.extend(zip(left, right, strict=False))

    for a, e in fleet_pairs:
        if int(a[1]) != int(e[1]) or int(a[5]) != int(e[5]):
            fleet_unmatched += 1
        for idx in (2, 3, 4, 6):
            delta = abs(float(a[idx]) - float(e[idx]))
            fleet_l1 += delta
            fleet_max = max(fleet_max, delta)

    def comet_key(c: tuple) -> tuple:
        return tuple(int(x) for x in c[0]), int(c[2])

    comet_mismatches = len(
        Counter(comet_key(c) for c in actual.comets)
        - Counter(comet_key(c) for c in expected.comets)
    ) + len(
        Counter(comet_key(c) for c in expected.comets)
        - Counter(comet_key(c) for c in actual.comets)
    )
    step_mismatch = actual.step_count != expected.step_count
    next_planet_id_mismatch = actual.next_planet_id != expected.next_planet_id
    next_fleet_id_mismatch = actual.next_fleet_id != expected.next_fleet_id
    equal = (
        planet_missing == 0
        and owner_mismatches == 0
        and planet_max <= atol
        and fleet_unmatched == 0
        and fleet_max <= atol
        and comet_mismatches == 0
        and not step_mismatch
        and not next_planet_id_mismatch
        and (not fleet_id_aware or not next_fleet_id_mismatch)
    )
    return StateDiff(
        equal=equal,
        planet_owner_mismatches=owner_mismatches,
        planet_missing=planet_missing,
        planet_numeric_l1=planet_l1,
        planet_numeric_max=planet_max,
        fleet_unmatched=fleet_unmatched,
        fleet_numeric_l1=fleet_l1,
        fleet_numeric_max=fleet_max,
        comet_mismatches=comet_mismatches,
        step_mismatch=step_mismatch,
        next_planet_id_mismatch=next_planet_id_mismatch,
        next_fleet_id_mismatch=next_fleet_id_mismatch,
    )


def _representability(
    decoder: ReplayDecoder,
    state: StepState,
    seat: int,
    replay_moves: list,
    replay_semantics: list[SemanticMove],
    obs: np.ndarray,
    action_v31: np.ndarray,
) -> dict[str, Any]:
    overrides = {
        move.source: move.target
        for move in replay_semantics
        if move.target is not None
    }
    labels = decoder.invert_seat_action(
        state,
        seat,
        replay_moves,
        target_overrides=overrides,
        validity=obs_validity(obs),
    )
    unresolved = sum(move.target is None for move in replay_semantics)
    unrepresentable = (
        labels.n_masked_partial
        + labels.n_masked_insufficient
        + labels.n_masked_unrepresentable
        + labels.n_masked_duplicate
    )
    launch_mask = labels.slot_mask.astype(bool)
    target_mask = labels.target_mask.astype(bool)
    launch_exact = np.array_equal(
        action_v31[launch_mask, 0].astype(int),
        labels.launch_label[launch_mask].astype(int),
    )
    target_exact = np.array_equal(
        action_v31[target_mask, 1].astype(int),
        labels.target_label[target_mask].astype(int),
    )
    representable = unrepresentable == 0 and unresolved == 0
    return {
        "representable": representable,
        "policy_space_exact": representable and launch_exact and target_exact,
        "supervised_launch_exact": launch_exact,
        "supervised_target_exact": target_exact,
        "recorded_moves": labels.n_recorded_moves,
        "clean": labels.n_clean,
        "launch_only": labels.n_launch_only,
        "partial": labels.n_masked_partial,
        "insufficient": labels.n_masked_insufficient,
        "unrepresentable_target": labels.n_masked_unrepresentable,
        "duplicate_source": labels.n_masked_duplicate,
        "unresolved_target": unresolved,
    }


def _recorded_actions(steps: list, action_row: int, num_agents: int) -> list[list]:
    cells = steps[action_row]
    result = []
    for seat in range(num_agents):
        cell = cells[seat] if seat < len(cells) else {}
        result.append(cell.get("action") or [])
    return result


def _engine_actions(actions: list[list]) -> list[list[tuple[float, float, float]]]:
    return [
        [
            (float(move[0]), float(move[1]), float(move[2]))
            for move in seat_moves
            if move and len(move) >= 3
        ]
        for seat_moves in actions
    ]


def verify_replay_trajectory(
    rollout: PythonReplayRollout,
    steps: list,
    start: int,
    initial_state: StepState,
    num_agents: int,
    max_horizon: int,
    atol: float,
) -> tuple[StateDiff, int | None]:
    last_diff = compare_states(
        initial_state, initial_state, atol=atol, fleet_id_aware=True
    )
    for offset in range(max_horizon):
        action_row = start + offset + 1
        if action_row >= len(steps):
            break
        next_obs = _global_obs(steps[action_row])
        if not next_obs.get("planets"):
            break
        expected = decode_state_from_obs(next_obs, prior_num_agents=num_agents)
        expected.num_agents = num_agents
        rollout.step(_recorded_actions(steps, action_row, num_agents))
        actual = rollout.snapshot()
        last_diff = compare_states(
            actual, expected, atol=atol, fleet_id_aware=True
        )
        if not last_diff.equal:
            return last_diff, offset + 1
    return last_diff, None


def evaluate_branch(
    branch: dict,
    *,
    policy,
    device: torch.device,
    horizons: list[int],
    max_horizon: int,
    cache_dir: str | None,
    atol: float,
    continue_after_divergence: bool,
) -> dict:
    replay = _load_replay(branch["file"], cache_dir)
    steps = replay.get("steps") or []
    start = int(branch["step"])
    seat = int(branch["seat"])
    num_agents = int(branch["num_agents"])
    initial_obs = _global_obs(steps[start])
    initial_state = decode_state_from_obs(initial_obs, prior_num_agents=num_agents)
    initial_state.num_agents = num_agents

    decoder = ReplayDecoder(num_agents)
    fleet_index = FleetIndex(steps)
    episode_seed = int((replay.get("info") or {}).get("seed", 0) or 0)
    fidelity_rollout = PythonReplayRollout(initial_state, episode_seed)

    baseline, baseline_failure_offset = verify_replay_trajectory(
        fidelity_rollout,
        steps,
        start,
        initial_state,
        num_agents,
        max_horizon,
        atol,
    )
    if not baseline.equal:
        return {
            **branch,
            "status": "replay_fidelity_failure",
            "baseline_failure_offset": baseline_failure_offset,
            "baseline_diff": asdict(baseline),
        }

    branch_rollout = PythonReplayRollout(initial_state, episode_seed)
    current = initial_state
    first_action_divergence = None
    first_state_divergence = None
    first_unrepresentable = None
    action_errors = Counter()
    representability_counts = Counter()
    steps_out = []
    survived = {h: False for h in horizons}
    horizon_available = {h: False for h in horizons}
    representable_eligible = {h: True for h in horizons}
    representable_survived = {h: False for h in horizons}

    for offset in range(max_horizon):
        state_row = start + offset
        action_row = state_row + 1
        if action_row >= len(steps):
            break
        expected_next_obs = _global_obs(steps[action_row])
        if not expected_next_obs.get("planets"):
            break
        expected_next = decode_state_from_obs(
            expected_next_obs, prior_num_agents=num_agents
        )
        expected_next.num_agents = num_agents

        decoder.load_state(current)
        obs = decoder.observation(seat)
        first_action = _policy_action(policy, obs, device)
        repeat_action = _policy_action(policy, obs, device)
        if not np.array_equal(first_action, repeat_action):
            raise RuntimeError("deterministic inference produced different actions")
        v3_action = v3_1_actions_to_v3(first_action)
        compiled = list(decoder.env.debug_compile_v3_action_row(0, seat, v3_action))
        actual_semantic = _model_semantic_moves(
            first_action, compiled, current, seat
        )

        recorded = _recorded_actions(steps, action_row, num_agents)
        expected_semantic = _replay_semantic_moves(
            recorded[seat], fleet_index, action_row
        )
        rep = _representability(
            decoder,
            current,
            seat,
            recorded[seat],
            expected_semantic,
            obs,
            first_action,
        )
        for key, value in rep.items():
            if key != "representable":
                representability_counts[key] += int(value)
        if not rep["representable"] and first_unrepresentable is None:
            first_unrepresentable = offset + 1
        for horizon in horizons:
            if offset + 1 <= horizon and not rep["representable"]:
                representable_eligible[horizon] = False

        errors = classify_action_difference(expected_semantic, actual_semantic)
        compiled_equal = compiled_actions_equal(recorded[seat], compiled)
        action_equal = expected_semantic == actual_semantic
        action_errors.update(errors)
        if not action_equal and first_action_divergence is None:
            first_action_divergence = offset + 1

        recorded[seat] = list(compiled)
        branch_rollout.step(recorded)
        actual_next = branch_rollout.snapshot()
        state_diff = compare_states(
            actual_next,
            expected_next,
            atol=atol,
            fleet_id_aware=(first_action_divergence is None),
        )
        if not state_diff.equal and first_state_divergence is None:
            first_state_divergence = offset + 1

        diverged = first_action_divergence is not None or first_state_divergence is not None
        steps_out.append(
            {
                "offset": offset + 1,
                "replay_state_row": state_row,
                "replay_action_row": action_row,
                "representability": rep,
                "expected_moves": [asdict(m) for m in expected_semantic],
                "actual_moves": [asdict(m) for m in actual_semantic],
                "compiled_action_equal": compiled_equal,
                "action_equal": action_equal,
                "action_errors": errors,
                "state_diff": asdict(state_diff),
            }
        )
        for horizon in horizons:
            if offset + 1 == horizon:
                horizon_available[horizon] = True
                survived[horizon] = not diverged
                representable_survived[horizon] = (
                    representable_eligible[horizon] and not diverged
                )
        current = actual_next
        if diverged and not continue_after_divergence:
            break

    first_divergence = min(
        x
        for x in (first_action_divergence, first_state_divergence, math.inf)
        if x is not None
    )
    if math.isinf(first_divergence):
        first_divergence = len(steps_out) + 1
    return {
        **branch,
        "status": "ok",
        "baseline_diff": asdict(baseline),
        "first_action_divergence": first_action_divergence,
        "first_state_divergence": first_state_divergence,
        "first_divergence": first_divergence,
        "first_unrepresentable": first_unrepresentable,
        "survived": survived,
        "horizon_available": horizon_available,
        "representable_eligible": representable_eligible,
        "representable_survived": representable_survived,
        "action_errors": dict(action_errors),
        "representability_counts": dict(representability_counts),
        "steps_evaluated": len(steps_out),
        "trace": steps_out,
    }


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def summarize(results: list[dict], horizons: list[int]) -> dict:
    valid = [r for r in results if r["status"] == "ok"]
    failures = [r for r in results if r["status"] != "ok"]

    def group_summary(rows: list[dict]) -> dict:
        if not rows:
            return {"branches": 0}
        first = [int(r["first_divergence"]) for r in rows]
        survival = {}
        representable_survival = {}
        for horizon in horizons:
            available = [
                r for r in rows
                if bool(r["horizon_available"].get(horizon, False))
            ]
            survival[str(horizon)] = {
                "eligible": len(available),
                "probability": _rate(
                    sum(bool(r["survived"].get(horizon, False)) for r in available),
                    len(available),
                ),
            }
            eligible = [
                r for r in rows
                if bool(r["horizon_available"].get(horizon, False))
                and bool(r["representable_eligible"].get(horizon, False))
            ]
            representable_survival[str(horizon)] = {
                "eligible": len(eligible),
                "probability": _rate(
                    sum(
                        bool(r["representable_survived"].get(horizon, False))
                        for r in eligible
                    ),
                    len(eligible),
                ),
            }
        one_step = [r for r in rows if r.get("trace")]
        semantic_one_step = _rate(
            sum(bool(r["trace"][0]["action_equal"]) for r in one_step),
            len(one_step),
        )
        exact_one_step = _rate(
            sum(
                bool(r["trace"][0]["representability"]["policy_space_exact"])
                for r in one_step
            ),
            len(one_step),
        )
        exact_compiled_one_step = _rate(
            sum(bool(r["trace"][0]["compiled_action_equal"]) for r in one_step),
            len(one_step),
        )
        error_counts = Counter()
        rep_counts = Counter()
        for row in rows:
            error_counts.update(row["action_errors"])
            rep_counts.update(row["representability_counts"])
        return {
            "branches": len(rows),
            "one_step_exact_compiled_action_agreement": exact_compiled_one_step,
            "one_step_exact_policy_action_agreement": exact_one_step,
            "one_step_semantic_action_agreement": semantic_one_step,
            "survival_probability": survival,
            "representable_only_survival": representable_survival,
            "mean_steps_to_first_divergence": statistics.fmean(first),
            "median_steps_to_first_divergence": statistics.median(first),
            "action_error_counts": dict(error_counts),
            "action_error_rates_per_recorded_move": {
                key: _rate(int(error_counts.get(key, 0)), int(rep_counts.get("recorded_moves", 0)))
                for key in (
                    "launch_omission",
                    "wrong_target",
                    "amount_mismatch",
                )
            },
            "representability_counts": dict(rep_counts),
        }

    by_bucket = {}
    by_players = {}
    for bucket, _lo, _hi in STEP_BUCKETS:
        by_bucket[bucket] = group_summary([r for r in valid if r["bucket"] == bucket])
    for players in (2, 4):
        by_players[str(players)] = group_summary(
            [r for r in valid if int(r["num_agents"]) == players]
        )

    distance_growth: dict[str, list[float]] = defaultdict(list)
    for result in valid:
        divergence = int(result["first_divergence"])
        for step in result["trace"]:
            if step["offset"] < divergence:
                continue
            diff = step["state_diff"]
            distance_growth[str(step["offset"] - divergence)].append(
                float(diff["planet_numeric_l1"])
                + float(diff["fleet_numeric_l1"])
                + float(diff["planet_owner_mismatches"])
                + float(diff["planet_missing"])
                + float(diff["fleet_unmatched"])
            )
    return {
        "overall": group_summary(valid),
        "by_step_bucket": by_bucket,
        "by_player_count": by_players,
        "state_distance_growth_after_divergence": {
            offset: {
                "n": len(values),
                "mean": statistics.fmean(values),
                "median": statistics.median(values),
            }
            for offset, values in sorted(distance_growth.items(), key=lambda kv: int(kv[0]))
        },
        "replay_fidelity_failures": len(failures),
        "failure_examples": failures[:10],
    }


def evaluate_memorization_shard(
    checkpoint: str,
    shard: str,
    device: torch.device,
) -> dict:
    policy, meta = _load_policy(checkpoint, device)
    data = np.load(shard)
    obs = data["obs"]
    launch = data["launch_label"]
    target = data["target_label"]
    slot_mask = data["slot_mask"].astype(bool)
    target_mask = data["target_mask"].astype(bool)
    exact_rows = 0
    launch_correct = launch_total = 0
    target_correct = target_total = 0
    batch_size = 512
    for start in range(0, len(obs), batch_size):
        tensor = torch.as_tensor(
            obs[start:start + batch_size], dtype=torch.float32, device=device
        )
        with torch.inference_mode():
            actions, _values, _log_prob = policy(tensor, deterministic=True)
        pred = actions.detach().cpu().numpy().reshape(-1, MAX_PLANETS, 2).astype(int)
        for local in range(len(pred)):
            idx = start + local
            lmask = slot_mask[idx]
            tmask = target_mask[idx]
            launch_ok = np.array_equal(pred[local, lmask, 0], launch[idx, lmask])
            target_ok = np.array_equal(pred[local, tmask, 1], target[idx, tmask])
            exact_rows += int(launch_ok and target_ok)
            launch_correct += int((pred[local, lmask, 0] == launch[idx, lmask]).sum())
            launch_total += int(lmask.sum())
            target_correct += int((pred[local, tmask, 1] == target[idx, tmask]).sum())
            target_total += int(tmask.sum())
    return {
        "checkpoint": os.path.abspath(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "checkpoint_meta": meta,
        "shard": os.path.abspath(shard),
        "shard_sha256": _sha256(shard),
        "rows": len(obs),
        "exact_row_accuracy": _rate(exact_rows, len(obs)),
        "launch_accuracy": _rate(launch_correct, launch_total),
        "target_accuracy": _rate(target_correct, target_total),
        "rollout_status": "raw source replays required for multi-step control",
    }


def _write_new_json(path: Path, payload: Any) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {path}")
    with open(path, "x", encoding="utf-8") as fh:
        json.dump(_jsonable(payload), fh, indent=2, sort_keys=True)


def _write_new_jsonl(path: Path, rows: Iterable[Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {path}")
    with open(path, "x", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(_jsonable(row), sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--control-checkpoint")
    parser.add_argument("--control-shard")
    parser.add_argument("--cache-dir")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--split", choices=("validation", "training", "all"), default="validation")
    parser.add_argument("--val-mod", type=int, default=1)
    parser.add_argument("--max-step", type=int, default=120)
    parser.add_argument("--horizons", default="1,2,5,10,20")
    parser.add_argument("--samples-per-stratum", type=int, default=50)
    parser.add_argument("--seed", type=int, default=3106)
    parser.add_argument("--state-atol", type=float, default=1e-6)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--continue-after-divergence",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--deterministic", action="store_true", default=True)
    parser.add_argument("--representable-report", choices=("both", "all", "representable"), default="both")
    args = parser.parse_args()

    if args.val_mod < 0 or args.val_mod > 10:
        raise SystemExit("--val-mod must be in [0, 10]")
    horizons = sorted({int(x) for x in args.horizons.split(",") if x.strip()})
    if not horizons or min(horizons) <= 0:
        raise SystemExit("--horizons must contain positive integers")
    max_horizon = max(horizons)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _load_manifest(args.manifest)
    episodes = _group_manifest(rows)
    branches = sample_branches(
        episodes,
        split=args.split,
        val_mod=args.val_mod,
        max_step=args.max_step,
        samples_per_stratum=args.samples_per_stratum,
        seed=args.seed,
    )
    if not branches:
        raise SystemExit("no branches matched the requested split and strata")

    device = torch.device(args.device)
    combined = {
        "experiment": "bc_v31_rollout_divergence",
        "manifest": os.path.abspath(args.manifest),
        "manifest_sha256": _sha256(args.manifest),
        "split": args.split,
        "split_definition": f"abs(episode_id) % 10 < {args.val_mod} is validation",
        "horizons": horizons,
        "samples_per_stratum": args.samples_per_stratum,
        "sampled_branches": len(branches),
        "seed": args.seed,
        "state_atol": args.state_atol,
        "device": str(device),
        "checkpoints": [],
    }
    all_trace_rows = []
    for checkpoint in args.checkpoint:
        policy, meta = _load_policy(checkpoint, device)
        results = []
        for index, branch in enumerate(branches, 1):
            print(
                f"[{index}/{len(branches)}] {Path(checkpoint).name} "
                f"ep={branch['episode_id']} seat={branch['seat']} step={branch['step']}"
            )
            result = evaluate_branch(
                branch,
                policy=policy,
                device=device,
                horizons=horizons,
                max_horizon=max_horizon,
                cache_dir=args.cache_dir,
                atol=args.state_atol,
                continue_after_divergence=args.continue_after_divergence,
            )
            results.append(result)
            if result["status"] == "ok" and (
                result["first_action_divergence"] is not None
                or result["first_state_divergence"] is not None
            ):
                all_trace_rows.append(
                    {
                        "checkpoint": os.path.abspath(checkpoint),
                        **result,
                    }
                )
        payload = {
            "checkpoint": os.path.abspath(checkpoint),
            "checkpoint_sha256": _sha256(checkpoint),
            "checkpoint_meta": meta,
            "config": vars(args),
            "summary": summarize(results, horizons),
            "branches": results,
        }
        output_name = Path(checkpoint).name.replace(".pt", "") + ".json"
        _write_new_json(out_dir / output_name, payload)
        combined["checkpoints"].append(
            {
                "checkpoint": os.path.abspath(checkpoint),
                "checkpoint_sha256": _sha256(checkpoint),
                "summary": payload["summary"],
            }
        )

    if args.control_checkpoint or args.control_shard:
        if not args.control_checkpoint or not args.control_shard:
            raise SystemExit("--control-checkpoint and --control-shard must be supplied together")
        combined["memorization_control"] = evaluate_memorization_shard(
            args.control_checkpoint,
            args.control_shard,
            device,
        )
        _write_new_json(
            out_dir / "bc_v31_memorization_primary_4000.json",
            combined["memorization_control"],
        )

    _write_new_jsonl(out_dir / "traces.jsonl", all_trace_rows)
    _write_new_json(out_dir / "summary.json", combined)
    print(json.dumps(_jsonable(combined), indent=2))


if __name__ == "__main__":
    sys.exit(main())
