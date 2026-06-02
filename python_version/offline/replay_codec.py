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

# --- observation layout (mirrors orbit_env_v3; verified byte-identical to the
# engine-compile validity via offline.verify_mask, 0 mismatches on subset_10).
# The trailing target-mask block + the mine/enemy "active" flags fully determine
# V3.1 (source, target) representability, so reading them from the obs replaces
# the 88 per-step engine compiles in _build_angle_table.
_PLANET_FEATS: int = int(orbit_wars_rs.V3_PLANET_FEATS)
_MY_BLOCK: int = MAX_PLANETS * _PLANET_FEATS
_TARGET_MASK_OFFSET: int = (
    2 * _MY_BLOCK
    + 4 * int(orbit_wars_rs.V3_PLAYER_FEATS)
    + 4 * int(orbit_wars_rs.V3_QUADRANT_FEATS)
    + int(orbit_wars_rs.V3_BOARDSPEC_FEATS)
    + int(orbit_wars_rs.V3_MAX_EXPANSION_CANDIDATES) * int(orbit_wars_rs.V3_EXPANSION_FEATS)
    + int(orbit_wars_rs.V3_GLOBAL_FEATS)
)
_TARGET_MASK_END: int = _TARGET_MASK_OFFSET + MAX_PLANETS * TARGET_INDEX_DIM
assert _TARGET_MASK_END == OBS_DIM, (_TARGET_MASK_END, OBS_DIM)
_EYE = np.arange(MAX_PLANETS)


def obs_validity(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """V3.1 launch/target validity read directly from one observation.

    Returns ``(can_launch[MAX_PLANETS] bool, target_valid[MAX_PLANETS,
    TARGET_INDEX_DIM] bool)`` -- identical to what the policy's action mask
    (``apply_action_masks_torch_v3_1``) and the engine compile produce, but with
    no extra engine calls. Replicates that masking exactly:
    src/target "active" = planet-block feature 0 > 0; a (source, target) is
    valid iff the obs target-mask bit is set AND the target slot is active; the
    self-target diagonal is cleared; a source can launch iff it has any valid
    target.
    """
    obs = np.asarray(obs)
    mine = obs[:_MY_BLOCK].reshape(MAX_PLANETS, _PLANET_FEATS)
    enemy = obs[_MY_BLOCK:2 * _MY_BLOCK].reshape(MAX_PLANETS, _PLANET_FEATS)
    src_active = mine[:, 0] > 0
    tgt_active = np.concatenate([mine[:, 0] > 0, enemy[:, 0] > 0])
    mblock = obs[_TARGET_MASK_OFFSET:_TARGET_MASK_END].reshape(MAX_PLANETS, TARGET_INDEX_DIM) > 0.0
    target_valid = mblock & tgt_active[None, :]
    target_valid[_EYE, _EYE] = False  # can't target self (mine slot == source slot)
    can_launch = src_active & target_valid.any(axis=1)
    return can_launch, target_valid


def _angle_diff(a: float, b: float) -> float:
    """Smallest absolute difference between two angles (radians)."""
    d = (a - b + math.pi) % (2.0 * math.pi) - math.pi
    return abs(d)


def _global_obs(step_cells) -> dict:
    """The global game state at a step. Every seat's observation carries the
    same absolute-coordinate state; return the first cell that has one (some
    seats go INACTIVE late-game and stop emitting a full observation)."""
    for cell in step_cells:
        obs = cell.get("observation")
        if obs and obs.get("planets"):
            return obs
    return {}


def trace_launched_fleet(
    steps,
    launch_row: int,
    from_id: int,
    angle: float,
    ships: float,
    *,
    fleet_angle_tol: float = 0.05,
    fleet_ship_tol: float = 1.0,
    max_arrival_dist: float = 8.0,
    max_rows: int = 600,
) -> Optional[int]:
    """Ground-truth target id: follow the fleet a move launched until it
    arrives at a planet, and return that planet's id.

    The action at ``launch_row`` was decided on ``obs[launch_row-1]`` and its
    fleet first appears in ``obs[launch_row]`` (post-action). We identify that
    fleet by (from_planet, ships, angle), trace it by id until it disappears
    (arrival), then take the planet nearest the fleet's extrapolated arrival
    position. Returns ``None`` if the fleet can't be uniquely identified or
    never arrives within the replay (caller falls back to angle-matching).
    """
    if launch_row <= 0 or launch_row >= len(steps):
        return None
    prev_obs = _global_obs(steps[launch_row - 1])
    cur_obs = _global_obs(steps[launch_row])
    prev_ids = {int(f[0]) for f in (prev_obs.get("fleets") or [])}

    cands = []
    for f in cur_obs.get("fleets") or []:
        if int(f[5]) != int(from_id) or int(f[0]) in prev_ids:
            continue
        if abs(float(f[6]) - ships) <= fleet_ship_tol and \
                _angle_diff(float(f[4]), angle) <= fleet_angle_tol:
            cands.append(f)
    if len(cands) != 1:
        return None  # couldn't pin the launched fleet uniquely
    fid = int(cands[0][0])

    traj: list[tuple[float, float]] = []
    arrival = None
    for j in range(launch_row, min(len(steps), launch_row + max_rows)):
        obs = _global_obs(steps[j])
        fl = next((f for f in (obs.get("fleets") or []) if int(f[0]) == fid), None)
        if fl is None:
            arrival = j
            break
        traj.append((float(fl[2]), float(fl[3])))
    if arrival is None or not traj:
        return None  # still in flight at episode end

    last = traj[-1]
    if len(traj) >= 2:
        pred = (2.0 * last[0] - traj[-2][0], 2.0 * last[1] - traj[-2][1])
    else:
        pred = last

    arr_planets = _global_obs(steps[arrival]).get("planets") or []
    best_pid = None
    best_d2 = math.inf
    for p in arr_planets:
        dx = float(p[2]) - pred[0]
        dy = float(p[3]) - pred[1]
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
            best_pid = int(p[0])
    if best_pid is None or best_d2 > max_arrival_dist * max_arrival_dist:
        return None  # no planet near the arrival point -> untrustworthy
    return best_pid


class FleetIndex:
    """One forward pass over an episode -> O(1) fleet trajectory lookups.

    ``trace_launched_fleet`` re-scans every fleet at every trace step for every
    launch: O(launches * trace_len * fleets). Since each fleet id is unique and
    present contiguously from launch to arrival, a single pass records, per
    fleet: first-seen step (= launch), last-present step (arrival = last+1), the
    last two positions (for the same linear extrapolation), and its launch
    ``(from_id, ships, angle)``; plus the new fleets per step and the planet
    positions per step. ``dest()`` is then O(planets) -- byte-identical results
    to ``trace_launched_fleet`` (verified), but with no per-step fleet scans.

    Build cost: O(sum_j (fleets_j + planets_j)) once per episode.
    """

    __slots__ = (
        "n", "first_seen", "last_present", "last_xy", "prev_xy",
        "lship", "langle", "src", "new_at",
        "_steps", "_planet_cache", "_dest_cache",
        "fleet_angle_tol", "fleet_ship_tol", "max_arrival_dist2", "max_rows",
    )

    def __init__(self, steps, *, fleet_angle_tol=0.05, fleet_ship_tol=1.0,
                 max_arrival_dist=8.0, max_rows=600):
        n = len(steps)
        self.n = n
        self.first_seen: dict[int, int] = {}
        self.last_present: dict[int, int] = {}
        self.last_xy: dict[int, tuple[float, float]] = {}
        self.prev_xy: dict[int, tuple[float, float]] = {}
        self.lship: dict[int, float] = {}
        self.langle: dict[int, float] = {}
        self.src: dict[int, int] = {}
        self.new_at: dict[int, dict[int, list[int]]] = {}
        # planets are parsed lazily per arrival step (only ~unique arrival
        # steps are ever queried), not eagerly for every step.
        self._steps = steps
        self._planet_cache: dict[int, list] = {}
        self._dest_cache: dict[int, Optional[int]] = {}
        self.fleet_angle_tol = float(fleet_angle_tol)
        self.fleet_ship_tol = float(fleet_ship_tol)
        self.max_arrival_dist2 = float(max_arrival_dist) ** 2
        self.max_rows = int(max_rows)

        # single pass over fleets only -- this is the work scan repeats per launch
        for j in range(n):
            for f in _global_obs(steps[j]).get("fleets") or []:
                fid = int(f[0])
                last = self.last_xy.get(fid)
                if last is None:
                    # first appearance == launch step
                    self.first_seen[fid] = j
                    self.lship[fid] = float(f[6])
                    self.langle[fid] = float(f[4])
                    from_id = int(f[5])
                    self.src[fid] = from_id
                    self.new_at.setdefault(j, {}).setdefault(from_id, []).append(fid)
                else:
                    # carry the previous step's position for extrapolation
                    self.prev_xy[fid] = last
                self.last_xy[fid] = (float(f[2]), float(f[3]))
                self.last_present[fid] = j

    def _planets(self, step: int):
        cached = self._planet_cache.get(step)
        if cached is None:
            pl = _global_obs(self._steps[step]).get("planets") or []
            cached = [(int(p[0]), float(p[2]), float(p[3])) for p in pl]
            self._planet_cache[step] = cached
        return cached

    def dest(self, launch_row: int, from_id: int, angle: float,
             ships: float) -> Optional[int]:
        """Destination planet id for a move launched at ``launch_row`` -- same
        contract as ``trace_launched_fleet`` (None if not uniquely traceable or
        the fleet never arrives)."""
        if launch_row <= 0 or launch_row >= self.n:
            return None
        from_id = int(from_id)
        match = -1
        for fid in self.new_at.get(launch_row, {}).get(from_id, ()):
            if abs(self.lship[fid] - ships) <= self.fleet_ship_tol and \
                    _angle_diff(self.langle[fid], angle) <= self.fleet_angle_tol:
                if match >= 0:
                    return None  # ambiguous -> can't pin uniquely
                match = fid
        if match < 0:
            return None
        cached = self._dest_cache.get(match)
        if match in self._dest_cache:
            return cached
        lp = self.last_present[match]
        if lp >= self.n - 1 or lp + 1 >= launch_row + self.max_rows:
            self._dest_cache[match] = None
            return None  # still in flight at episode end
        arrival = lp + 1
        lx, ly = self.last_xy[match]
        prev = self.prev_xy.get(match)
        if prev is None:
            px, py = lx, ly
        else:
            px, py = 2.0 * lx - prev[0], 2.0 * ly - prev[1]
        best_pid = None
        best_d2 = math.inf
        for pid, x, y in self._planets(arrival):
            dx = x - px
            dy = y - py
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_pid = pid
        if best_pid is None or best_d2 > self.max_arrival_dist2:
            self._dest_cache[match] = None
            return None
        self._dest_cache[match] = best_pid
        return best_pid


RustFleetIndex = getattr(orbit_wars_rs, "OfflineFleetIndex", None)
RustInvertSeatAction = getattr(orbit_wars_rs, "offline_invert_seat_action", None)
RustExtractEpisodeV31 = getattr(orbit_wars_rs, "offline_extract_episode_v31", None)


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
    """V3.1 per-slot supervision targets for one seat at one step.

    Two independent masks:
    - ``slot_mask``   = supervise the launch (fire/hold) decision for this slot.
    - ``target_mask`` = supervise the target index for this slot (only set when
      the target is known with certainty, i.e. ground-truth fleet trajectory).

    This lets a full-send launch whose fleet we couldn't trace still teach
    "fire from here" without fabricating a target.
    """

    launch_label: np.ndarray          # (MAX_PLANETS,) int8  {0,1}
    target_label: np.ndarray          # (MAX_PLANETS,) int16 [0, TARGET_INDEX_DIM)
    slot_mask: np.ndarray             # (MAX_PLANETS,) int8  1 == supervise launch
    target_mask: np.ndarray           # (MAX_PLANETS,) int8  1 == supervise target
    # diagnostics
    n_recorded_moves: int = 0
    n_clean: int = 0                     # full-send + trajectory target + representable
    n_launch_only: int = 0               # full-send, target untraceable (launch supervised)
    n_masked_partial: int = 0            # partial fleet (V3.1 can't represent)
    n_masked_insufficient: int = 0       # source owned but engine offers no target
    n_masked_unrepresentable: int = 0    # true target known but not an engine slot
    n_masked_duplicate: int = 0          # >1 launch from one planet this step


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

    def observations_all(self) -> np.ndarray:
        """All seats' observations in one cache computation: (num_agents,
        V3_OBS_DIM). Row ``s`` is identical to ``observation(s)`` but the step
        caches are computed once instead of once per seat."""
        return np.asarray(self.env.debug_all_v3_observations(0), dtype=np.float32)

    def traceable_full_send_sources(self, state: StepState, seat: int, moves: list) -> set[int]:
        """Cheap prefilter for trajectory lookup.

        Only full-send, single-launch moves from planets in this seat's source
        block can produce a supervised V3.1 target. Partial/duplicate/off-seat
        moves are masked later by ``invert_seat_action`` anyway, so tracing them
        only wastes work.
        """
        mine_idx, _enemy_idx = seat_ordered_planet_indices(
            state.planet_rows,
            state.initial_planet_rows,
            int(seat),
            state.num_agents,
            BOARD_SIZE,
        )
        mine_pids = {
            int(state.planet_rows[idx][0])
            for idx in mine_idx[:MAX_PLANETS]
        }
        source_ships = {int(r[0]): float(r[5]) for r in state.planet_rows}
        from_counts: dict[int, int] = {}
        for mv in moves:
            if mv and len(mv) >= 3:
                from_id = int(mv[0])
                from_counts[from_id] = from_counts.get(from_id, 0) + 1

        out: set[int] = set()
        for mv in moves:
            if not mv or len(mv) < 3:
                continue
            from_id = int(mv[0])
            if from_counts.get(from_id, 0) != 1 or from_id not in mine_pids:
                continue
            send_all = source_ships.get(from_id, 0.0)
            ship_tol = max(self.ship_abs_tol, self.ship_rel_tol * send_all)
            if abs(float(mv[2]) - send_all) <= ship_tol:
                out.add(from_id)
        return out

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
        self,
        state: StepState,
        seat: int,
        moves: list,
        target_overrides: Optional[dict[int, int]] = None,
        validity: Optional[tuple[np.ndarray, np.ndarray]] = None,
    ) -> SeatLabels:
        """Produce V3.1 per-slot labels for ``seat`` given its recorded moves.

        ``target_overrides`` maps ``from_planet_id -> destination planet id`` as
        determined by ground-truth fleet trajectory (``trace_launched_fleet``);
        the destination pins the target slot exactly.

        ``validity`` is the ``(can_launch, target_valid)`` pair from
        ``obs_validity(obs)``. If given, it determines which sources can launch
        and which targets are representable -- no engine compiles. If None, it is
        derived from ``_build_angle_table`` (88 compiles; kept for verification).
        """
        overrides = target_overrides or {}
        # seat-canonical ordering: mine slots 0..43, enemy slots 44..87.
        mine_idx, enemy_idx = seat_ordered_planet_indices(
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
        # planet id -> target index in the unified [mine ++ enemy] table
        pid_to_target_index: dict[int, int] = {}
        for k, idx in enumerate(mine_idx[:MAX_PLANETS]):
            pid_to_target_index[int(state.planet_rows[idx][0])] = k
        for k, idx in enumerate(enemy_idx[:MAX_PLANETS]):
            pid_to_target_index[int(state.planet_rows[idx][0])] = MAX_PLANETS + k

        if validity is None:
            # fall back to the engine compile table (verification / no-obs path)
            table = self._build_angle_table(seat)
            can_launch = np.zeros((MAX_PLANETS,), dtype=bool)
            target_valid = np.zeros((MAX_PLANETS, TARGET_INDEX_DIM), dtype=bool)
            for slot, pid in slot_to_pid.items():
                slot_list = table.get(pid)
                if slot_list is None:
                    continue
                can_launch[slot] = True
                for t, entry in enumerate(slot_list):
                    if entry is not None:
                        target_valid[slot, t] = True
        else:
            can_launch, target_valid = validity
        # send-all == the source planet's current ship count (engine 100%
        # bucket; verified target-independent), so the partial check needs no
        # target.
        source_ships = {int(r[0]): float(r[5]) for r in state.planet_rows}

        launch = np.zeros((MAX_PLANETS,), dtype=np.int8)
        target = np.zeros((MAX_PLANETS,), dtype=np.int16)
        slot_mask = np.zeros((MAX_PLANETS,), dtype=np.int8)
        target_mask = np.zeros((MAX_PLANETS,), dtype=np.int8)

        # supervise the launch (fire/hold) decision for every owned planet that
        # *can* launch. Target supervision is added per move only when the target
        # is known with certainty.
        for slot, pid in slot_to_pid.items():
            if can_launch[slot]:
                slot_mask[slot] = 1

        labels = SeatLabels(launch, target, slot_mask, target_mask)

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
            rec_ships = float(mv[2])

            slot = pid_to_slot.get(from_id)
            if slot is None:
                # launched from a planet not in this seat's mine block -> skip
                continue
            if from_counts.get(from_id, 0) > 1:
                # can't represent two launches from one slot; don't supervise it
                slot_mask[slot] = 0
                labels.n_masked_duplicate += 1
                continue
            if not can_launch[slot]:
                # owned source the engine offers no legal target for
                slot_mask[slot] = 0
                labels.n_masked_insufficient += 1
                continue

            # full-send vs partial (target-independent: send-all == source ships)
            send_all = source_ships.get(from_id, 0.0)
            ship_tol = max(self.ship_abs_tol, self.ship_rel_tol * send_all)
            if abs(rec_ships - send_all) > ship_tol:
                # partial fleet: V3.1 can only "send all", so its fire intent is
                # not representable -> don't supervise this slot at all.
                slot_mask[slot] = 0
                labels.n_masked_partial += 1
                continue

            # full send. Target is taken ONLY from ground-truth trajectory.
            launch[slot] = 1  # certain: a full-send launch happened here
            dest_pid = overrides.get(from_id)
            if dest_pid is None:
                # fleet untraceable (still in flight at episode end): supervise
                # the fire decision, leave the target unsupervised.
                labels.n_launch_only += 1
                continue
            t_traj = pid_to_target_index.get(int(dest_pid))
            if t_traj is None or not target_valid[slot, t_traj]:
                # true destination not an emittable V3.1 target for this source
                slot_mask[slot] = 0
                launch[slot] = 0
                labels.n_masked_unrepresentable += 1
                continue
            target[slot] = t_traj
            target_mask[slot] = 1
            labels.n_clean += 1

        return labels

    def invert_seat_action_rust(
        self,
        state: StepState,
        seat: int,
        moves: list,
        target_overrides: Optional[dict[int, int]],
        obs: np.ndarray,
        planet_rows_np: Optional[np.ndarray] = None,
        initial_planet_rows_np: Optional[np.ndarray] = None,
    ) -> SeatLabels:
        """Rust implementation of ``invert_seat_action`` for the fast path.

        It intentionally only supports obs-derived validity. The Python method
        remains the compile-path oracle for verification.
        """
        if RustInvertSeatAction is None:
            raise RuntimeError("orbit_wars_rs.offline_invert_seat_action is unavailable")
        out = RustInvertSeatAction(
            planet_rows_np if planet_rows_np is not None else np.asarray(state.planet_rows, dtype=np.float64),
            initial_planet_rows_np if initial_planet_rows_np is not None else np.asarray(state.initial_planet_rows, dtype=np.float64),
            np.asarray(obs, dtype=np.float32),
            int(seat),
            int(state.num_agents),
            moves,
            target_overrides or {},
            self.ship_rel_tol,
            self.ship_abs_tol,
        )
        return SeatLabels(
            np.asarray(out["launch_label"], dtype=np.int8),
            np.asarray(out["target_label"], dtype=np.int16),
            np.asarray(out["slot_mask"], dtype=np.int8),
            np.asarray(out["target_mask"], dtype=np.int8),
            n_recorded_moves=int(out["n_recorded_moves"]),
            n_clean=int(out["n_clean"]),
            n_launch_only=int(out["n_launch_only"]),
            n_masked_partial=int(out["n_masked_partial"]),
            n_masked_insufficient=int(out["n_masked_insufficient"]),
            n_masked_unrepresentable=int(out["n_masked_unrepresentable"]),
            n_masked_duplicate=int(out["n_masked_duplicate"]),
        )

    def round_trip_moves(self, seat: int, labels: SeatLabels) -> list:
        """Recompile target-supervised labels back into Kaggle moves (diagnostic)."""
        nn_row = np.zeros((MAX_PLANETS, 3), dtype=np.float32)
        for slot in range(MAX_PLANETS):
            if labels.target_mask[slot] and labels.launch_label[slot]:
                nn_row[slot, 0] = _V3_LAUNCH_MODE_ON
                nn_row[slot, 1] = float(labels.target_label[slot])
                nn_row[slot, 2] = _V3_SHIP_CODE_ALL
        return self.env.debug_compile_v3_action_row(0, int(seat), nn_row)
