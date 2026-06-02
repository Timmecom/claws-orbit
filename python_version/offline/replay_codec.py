"""Replay -> V3.1 policy-space transitions.

The single source of truth for converting a recorded Kaggle game state + move
into the V3.1 policy's observation and ``(launch, target_index)`` per-planet
labels. Every label is derived by round-tripping through the Rust engine
(``orbit_wars_rs.VectorizedOrbitWarsV3``) so it matches exactly what the policy
would produce; the action space's limits (binary "send-all" launches, a fixed
set of valid targets) fall out of the engine and drive per-slot *masking*.

Why masking: V3.1 can only "launch everything from a planet at a target planet"
or "do nothing". Real players often send *partial* fleets. Such moves are not
representable, so we mask that planet-slot (no BC gradient) rather than mislabel
it. See archive memory ``offline-rl-pipeline`` for the rationale.

Slot/ordering parity with Rust (verified):
- mine/enemy partition uses *current* ownership (env.rs::compute_step_caches).
- sort key = seat-canonical (init_x, init_y) then planet id -- identical to
  ``orbit_contract.seat_ordered_planet_indices``.
- comet planets are excluded from the mine/enemy slots (env_v3.rs).
- target_index in [0,44) -> seat-ordered mine, [44,88) -> seat-ordered enemy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

import orbit_wars_rs

from orbit_contract import (
    infer_num_agents_from_live_state,
    seat_ordered_planet_indices,
)

# --- constants pulled straight from the compiled engine -----------------------
MAX_PLANETS: int = int(orbit_wars_rs.V3_MAX_NORMAL_PLANETS)          # 44
TARGET_INDEX_DIM: int = int(orbit_wars_rs.V3_TARGET_INDEX_DIM)        # 88
OBS_DIM: int = int(orbit_wars_rs.V3_OBS_DIM)
BOARD_SIZE: float = 100.0

# V3.1 "send all" encoding (mirrors orbit_env_v3.v3_1_actions_to_v3):
#   launch -> v3 launch-mode 2.0 (source-pct), ship-bucket code 4.0 (== 100%).
_V3_LAUNCH_MODE_ON = 2.0
_V3_SHIP_CODE_ALL = 4.0


def _angle_diff(a: float, b: float) -> float:
    """Smallest absolute difference between two angles (radians)."""
    d = (a - b + math.pi) % (2.0 * math.pi) - math.pi
    return abs(d)


@dataclass
class StepState:
    """A single replay step decoded into engine-ready form."""

    # planet tuples for debug_set_state: (id, owner, x, y, radius, ships,
    # production, init_x, init_y, is_comet)
    planets: list[tuple]
    # initial (frozen) planet tuples used to compute the board spec at step 0
    initial_planets: list[tuple]
    fleets: list[tuple]            # (id, owner, x, y, angle, from_planet_id, ships)
    comets: list[tuple]           # (planet_ids, paths, path_index)
    angular_velocity: float
    step_count: int
    next_fleet_id: int
    next_planet_id: int
    num_agents: int
    comet_ids: set[int]
    # raw (non-comet) planet rows in Kaggle obs schema, for seat ordering
    planet_rows: list[list[float]]
    initial_planet_rows: list[list[float]]


@dataclass
class SeatLabels:
    """V3.1 per-slot supervision targets for one seat at one step."""

    launch_label: np.ndarray          # (MAX_PLANETS,) int8  {0,1}
    target_label: np.ndarray          # (MAX_PLANETS,) int16 [0, TARGET_INDEX_DIM)
    slot_mask: np.ndarray             # (MAX_PLANETS,) int8  1 == supervise
    # diagnostics
    n_recorded_moves: int = 0
    n_clean: int = 0
    n_masked_partial: int = 0
    n_masked_ambiguous: int = 0
    n_masked_no_target: int = 0          # off_angle + insufficient (sum)
    n_masked_off_angle: int = 0          # aimed away from any engine target
    n_masked_insufficient: int = 0       # source owned but no legal target
    n_masked_duplicate: int = 0
    angle_deltas: list[float] = field(default_factory=list)


def _as_float(v: Any) -> float:
    return float(v)


def decode_state_from_obs(obs: dict, prior_num_agents: Optional[int] = None) -> StepState:
    """Turn a Kaggle per-seat ``observation`` dict into engine-ready tuples.

    The observation carries the *global* game state (absolute coordinates); the
    ``player`` field only selects the seat. So a single decode serves every
    seat at that step.
    """
    raw_planets = obs["planets"]
    raw_initial = obs.get("initial_planets", raw_planets)
    comet_ids = set(int(c) for c in obs.get("comet_planet_ids", []) or [])

    # init position lookup by planet id (frozen initial snapshot)
    init_xy: dict[int, tuple[float, float]] = {}
    for p in raw_initial:
        init_xy[int(p[0])] = (_as_float(p[2]), _as_float(p[3]))

    planets: list[tuple] = []
    planet_rows: list[list[float]] = []
    max_id = -1
    for p in raw_planets:
        pid = int(p[0])
        max_id = max(max_id, pid)
        ix, iy = init_xy.get(pid, (_as_float(p[2]), _as_float(p[3])))
        is_comet = pid in comet_ids
        planets.append(
            (
                pid,
                int(p[1]),
                _as_float(p[2]),
                _as_float(p[3]),
                _as_float(p[4]),
                _as_float(p[5]),
                _as_float(p[6]),
                ix,
                iy,
                bool(is_comet),
            )
        )
        if not is_comet:
            planet_rows.append([float(x) for x in p[:7]])

    # initial planet tuples: init == current position, never comets
    initial_planets: list[tuple] = []
    initial_planet_rows: list[list[float]] = []
    for p in raw_initial:
        pid = int(p[0])
        row = [
            pid,
            int(p[1]),
            _as_float(p[2]),
            _as_float(p[3]),
            _as_float(p[4]),
            _as_float(p[5]),
            _as_float(p[6]),
        ]
        initial_planets.append(
            (row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[2], row[3], False)
        )
        initial_planet_rows.append([float(x) for x in row])
        max_id = max(max_id, pid)

    fleets: list[tuple] = []
    for f in obs.get("fleets", []) or []:
        fleets.append(
            (
                int(f[0]),
                int(f[1]),
                _as_float(f[2]),
                _as_float(f[3]),
                _as_float(f[4]),
                int(f[5]),
                _as_float(f[6]),
            )
        )

    comets: list[tuple] = []
    for g in obs.get("comets", []) or []:
        pids = [int(x) for x in g.get("planet_ids", [])]
        paths = [
            [(_as_float(pt[0]), _as_float(pt[1])) for pt in path]
            for path in g.get("paths", [])
        ]
        comets.append((pids, paths, int(g.get("path_index", 0))))

    num_agents = infer_num_agents_from_live_state(
        raw_planets, obs.get("fleets", []) or [],
        obs.get("player"), prior_num_agents,
    )

    return StepState(
        planets=planets,
        initial_planets=initial_planets,
        fleets=fleets,
        comets=comets,
        angular_velocity=_as_float(obs.get("angular_velocity", 0.0)),
        step_count=int(obs.get("step", 0)),
        next_fleet_id=int(obs.get("next_fleet_id", len(fleets))),
        next_planet_id=max_id + 1,
        num_agents=int(num_agents),
        comet_ids=comet_ids,
        planet_rows=planet_rows,
        initial_planet_rows=initial_planet_rows,
    )


class ReplayDecoder:
    """Drives a single Rust env to produce obs + V3.1 labels from replay steps.

    One decoder instance per ``num_agents`` (2 or 4): the obs encoding and seat
    transforms depend on the agent count, which is fixed at env construction.
    """

    def __init__(
        self,
        num_agents: int,
        seed: int = 0,
        angle_tol: float = 0.20,
        ambiguity_margin: float = 0.08,
        exact_eps: float = 0.05,
        ship_rel_tol: float = 0.10,
        ship_abs_tol: float = 1.0,
    ):
        self.num_agents = int(num_agents)
        self.env = orbit_wars_rs.VectorizedOrbitWarsV3(
            1, self.num_agents, int(seed), False  # auto_reset=False
        )
        self.angle_tol = float(angle_tol)
        self.ambiguity_margin = float(ambiguity_margin)
        # A best match at or below this angle error (radians) identifies the
        # target planet unambiguously, so the ambiguity guard is skipped. The
        # guard only matters when the best match is itself uncertain.
        self.exact_eps = float(exact_eps)
        self.ship_rel_tol = float(ship_rel_tol)
        self.ship_abs_tol = float(ship_abs_tol)

    # -- state loading ---------------------------------------------------------
    def load_state(self, state: StepState) -> None:
        """Two-phase set: compute the correct board spec, then the real state.

        ``debug_set_state`` only (re)computes the board spec when
        ``step_count == 0``. So we first install the frozen initial planets at
        step 0 (correct board spec), then overwrite with the real step state,
        which keeps that board spec.
        """
        # phase 1: board spec from initial layout
        self.env.debug_set_state(
            0,
            state.initial_planets,
            [],
            [],
            state.angular_velocity,
            0,
            0,
            len(state.initial_planets),
        )
        # phase 2: real state (board spec retained)
        self.env.debug_set_state(
            0,
            state.planets,
            state.fleets,
            state.comets,
            state.angular_velocity,
            state.step_count,
            state.next_fleet_id,
            state.next_planet_id,
        )

    def observation(self, seat: int) -> np.ndarray:
        return np.asarray(self.env.debug_observation(0, int(seat)), dtype=np.float32)

    # -- the inversion ---------------------------------------------------------
    def _build_angle_table(self, seat: int) -> dict[int, list[tuple[float, float]]]:
        """For each legal source planet id, the engine's (angle, send-all ships)
        for every target slot it can reach.

        Probes one target slot at a time across *all* source slots at once
        (every source row set to "send-all at target t"); the engine returns a
        move only for legal (source, target=t) pairs. ``TARGET_INDEX_DIM``
        compiles per (step, seat), independent of move count.
        """
        table: dict[int, list[tuple[float, float]]] = {}
        nn_row = np.zeros((MAX_PLANETS, 3), dtype=np.float32)
        for t in range(TARGET_INDEX_DIM):
            nn_row[:, 0] = _V3_LAUNCH_MODE_ON
            nn_row[:, 1] = float(t)
            nn_row[:, 2] = _V3_SHIP_CODE_ALL
            moves = self.env.debug_compile_v3_action_row(0, int(seat), nn_row)
            for mv in moves:
                from_id = int(mv[0])
                angle = float(mv[1])
                ships = float(mv[2])
                slot_list = table.get(from_id)
                if slot_list is None:
                    slot_list = [None] * TARGET_INDEX_DIM  # type: ignore[list-item]
                    table[from_id] = slot_list
                # keep only the first (a source maps each target slot to one move)
                if slot_list[t] is None:
                    slot_list[t] = (angle, ships)
        return table

    def invert_seat_action(
        self, state: StepState, seat: int, moves: list
    ) -> SeatLabels:
        """Produce V3.1 per-slot labels for ``seat`` given its recorded moves."""
        # seat-canonical slot -> planet id (mine block), comets excluded
        mine_idx, _enemy_idx = seat_ordered_planet_indices(
            state.planet_rows,
            state.initial_planet_rows,
            int(seat),
            state.num_agents,
            BOARD_SIZE,
        )
        slot_to_pid: dict[int, int] = {}
        pid_to_slot: dict[int, int] = {}
        for slot, idx in enumerate(mine_idx[:MAX_PLANETS]):
            pid = int(state.planet_rows[idx][0])
            slot_to_pid[slot] = pid
            pid_to_slot[pid] = slot

        table = self._build_angle_table(seat)
        valid_sources = set(table.keys())

        launch = np.zeros((MAX_PLANETS,), dtype=np.int8)
        target = np.zeros((MAX_PLANETS,), dtype=np.int16)
        slot_mask = np.zeros((MAX_PLANETS,), dtype=np.int8)

        # supervise every owned planet that *can* launch (engine-derived)
        for slot, pid in slot_to_pid.items():
            if pid in valid_sources:
                slot_mask[slot] = 1

        labels = SeatLabels(launch, target, slot_mask)

        # detect duplicate launches from one planet (unrepresentable: one
        # launch decision per slot per step)
        from_counts: dict[int, int] = {}
        for mv in moves:
            if mv and len(mv) >= 3:
                from_counts[int(mv[0])] = from_counts.get(int(mv[0]), 0) + 1

        for mv in moves:
            if not mv or len(mv) < 3:
                continue
            labels.n_recorded_moves += 1
            from_id = int(mv[0])
            rec_angle = float(mv[1])
            rec_ships = float(mv[2])

            slot = pid_to_slot.get(from_id)
            if slot is None:
                # launched from a planet not in this seat's mine block -> skip
                continue
            if from_counts.get(from_id, 0) > 1:
                slot_mask[slot] = 0
                labels.n_masked_duplicate += 1
                continue
            slot_list = table.get(from_id)
            if slot_list is None:
                # owned source the engine offers no legal target for
                slot_mask[slot] = 0
                labels.n_masked_no_target += 1
                labels.n_masked_insufficient += 1
                continue

            best_t = -1
            best_d = math.inf
            second_d = math.inf
            best_ships = 0.0
            for t, entry in enumerate(slot_list):
                if entry is None:
                    continue
                d = _angle_diff(entry[0], rec_angle)
                if d < best_d:
                    second_d = best_d
                    best_d = d
                    best_t = t
                    best_ships = entry[1]
                elif d < second_d:
                    second_d = d

            if best_t < 0 or best_d > self.angle_tol:
                # aimed away from any engine target (off-target shot)
                slot_mask[slot] = 0
                labels.n_masked_no_target += 1
                labels.n_masked_off_angle += 1
                continue
            # Ambiguity only matters when the best match is uncertain; a
            # near-exact hit pins the target even if another planet is at a
            # similar bearing.
            if best_d > self.exact_eps and (second_d - best_d) < self.ambiguity_margin:
                slot_mask[slot] = 0
                labels.n_masked_ambiguous += 1
                continue

            labels.angle_deltas.append(best_d)

            # representable launch == demonstrator sent ~ what "send all" sends
            ship_tol = max(self.ship_abs_tol, self.ship_rel_tol * best_ships)
            if abs(rec_ships - best_ships) > ship_tol:
                slot_mask[slot] = 0
                labels.n_masked_partial += 1
                continue

            launch[slot] = 1
            target[slot] = best_t
            labels.n_clean += 1

        return labels

    def round_trip_moves(self, seat: int, labels: SeatLabels) -> list:
        """Recompile the produced labels back into Kaggle moves (diagnostic)."""
        nn_row = np.zeros((MAX_PLANETS, 3), dtype=np.float32)
        for slot in range(MAX_PLANETS):
            if labels.slot_mask[slot] and labels.launch_label[slot]:
                nn_row[slot, 0] = _V3_LAUNCH_MODE_ON
                nn_row[slot, 1] = float(labels.target_label[slot])
                nn_row[slot, 2] = _V3_SHIP_CODE_ALL
        return self.env.debug_compile_v3_action_row(0, int(seat), nn_row)
