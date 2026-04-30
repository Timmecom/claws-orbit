"""
Generic adapter for Kaggle-style orbit_wars rule-based scripts.

Lets a script written against the Kaggle `orbit_wars` environment plug into
the Rust-native arena (`tournament.py`, `run_match.py`, etc.) with **no
edits to the script or its lib/**. The script keeps its single-obs
`agent(obs) -> [[source_id, angle, ships], ...]` contract; this adapter:

  1. Stubs `kaggle_environments.envs.orbit_wars.orbit_wars` so the lib's
     `from kaggle_environments... import Planet, Fleet` succeeds without
     pip-installing the package.
  2. Builds a Kaggle-style structured obs per env from the Rust env's
     debug helpers (`debug_get_planets`, `debug_get_fleets`, etc.).
  3. Translates each move `(source_id, angle, ships_raw)` into the
     pipeline's per-source-slot tensor `(launch, target_slot, bucket)`.

Detection happens in `arena_core._load_python_agent`: a `.py` agent that
defines a top-level `agent(obs)` and none of `act`/`opponent`/`OPPONENT`
is treated as Kaggle-style and routed through `wrap_kaggle_agent` here.
"""
from __future__ import annotations

import atexit
import math
import os
import pickle
import struct
import subprocess
import sys
import threading
import time
import types
from collections import namedtuple
from typing import Any, Callable

import numpy as np

import orbit_wars_rs
from orbit_contract import infer_num_agents_from_live_state, seat_ordered_planet_indices
from orbit_env import ACTION_CHANNELS, MAX_PLANETS, SHIP_BUCKETS

_SUN_CX = float(orbit_wars_rs.CENTER)
_SUN_CY = float(orbit_wars_rs.CENTER)
_SUN_R = float(orbit_wars_rs.SUN_RADIUS)


def _segment_min_dist_sq_to_sun(x1: float, y1: float, x2: float, y2: float) -> float:
    """Squared min distance from the sun center to the segment (x1,y1)-(x2,y2)."""
    dx, dy = x2 - x1, y2 - y1
    length_sq = dx * dx + dy * dy
    if length_sq <= 0.0:
        ddx, ddy = _SUN_CX - x1, _SUN_CY - y1
        return ddx * ddx + ddy * ddy
    t = ((_SUN_CX - x1) * dx + (_SUN_CY - y1) * dy) / length_sq
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    px, py = x1 + t * dx, y1 + t * dy
    ddx, ddy = _SUN_CX - px, _SUN_CY - py
    return ddx * ddx + ddy * ddy


# ---------------------------------------------------------------------------
# Kaggle stub: Planet / Fleet namedtuples
# ---------------------------------------------------------------------------
# Field order matches the tuples returned by `env.debug_get_planets(idx)` and
# `env.debug_get_fleets(idx)` on the Rust side, so the lib can do
# `Planet(*raw_tuple)` directly without re-mapping.
_KAGGLE_MODULE_NAME = "kaggle_environments.envs.orbit_wars.orbit_wars"

# Match the real Kaggle Planet layout exactly: 7 fields. Kaggle-style scripts
# (e.g. rule-agents/lb-001.py) define their *own* `Planet` namedtuple with
# these 7 fields and then call `Planet(*p)` on each entry of `obs.planets` —
# so anything we put on the obs has to be a 7-tuple, not a 10-tuple. The
# Rust-side extras (`init_x`, `init_y`, `is_comet`) are surfaced separately
# via `obs["initial_planets"]` and `obs["comet_planet_ids"]`, which is how
# Kaggle scripts expect to read them.
KagglePlanet = namedtuple(
    "Planet",
    ["id", "owner", "x", "y", "radius", "ships", "production"],
)
KaggleFleet = namedtuple(
    "Fleet",
    ["id", "owner", "x", "y", "angle", "from_planet_id", "ships"],
)


def install_kaggle_stub() -> None:
    """Insert a stub for `kaggle_environments.envs.orbit_wars.orbit_wars`
    into `sys.modules` so the lib's import succeeds. Idempotent."""
    if _KAGGLE_MODULE_NAME in sys.modules:
        return

    # Build the package chain so `kaggle_environments.envs.orbit_wars.orbit_wars`
    # resolves cleanly. Each parent package is a namespace-style module.
    parts = _KAGGLE_MODULE_NAME.split(".")
    accum: list[str] = []
    for part in parts:
        accum.append(part)
        name = ".".join(accum)
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = []  # mark as package-like so submodule imports work
            sys.modules[name] = mod

    leaf = sys.modules[_KAGGLE_MODULE_NAME]
    leaf.Planet = KagglePlanet
    leaf.Fleet = KaggleFleet


# ---------------------------------------------------------------------------
# Sidecar Kaggle-style obs builder
# ---------------------------------------------------------------------------
# Bucket → ship-fraction map mirrors src/env.rs:1633-1638.
_BUCKET_FRACTIONS = (0.25, 0.50, 0.75, 1.0)
assert len(_BUCKET_FRACTIONS) == SHIP_BUCKETS, "bucket map out of sync with env"


def _build_kaggle_obs(env: Any, env_idx: int, seat: int) -> dict[str, Any]:
    """Build a Kaggle-style obs dict for one env from the Rust env's debug
    helpers. We pass the raw tuples through — `lib.observation` will wrap
    them as `Planet(*p)` / `Fleet(*f)` itself."""
    raw_planets = env.debug_get_planets(env_idx)
    raw_initial_planets = env.debug_get_initial_planets(env_idx)
    raw_fleets = env.debug_get_fleets(env_idx)
    raw_comets = env.debug_get_comets(env_idx)

    # `step` injection bypasses the lib's module-global _TURN_COUNTER
    # heuristic, which would otherwise corrupt across our parallel envs.
    step = int(env.debug_step_count(env_idx))
    angular_velocity = float(env.debug_angular_velocity(env_idx))
    next_fleet_id = int(env.debug_next_fleet_id(env_idx))

    # The Rust env yields 10-tuples (id, owner, x, y, radius, ships,
    # production, init_x, init_y, is_comet); Kaggle scripts expect the
    # 7-field shape (no init_*, no is_comet). Slice down for the obs's
    # `planets` list, and route the extras through dedicated fields.
    planets_7 = [
        (int(p[0]), int(p[1]), float(p[2]), float(p[3]),
         float(p[4]), float(p[5]), float(p[6]))
        for p in raw_planets
    ]
    fleets_7 = [
        (int(f[0]), int(f[1]), float(f[2]), float(f[3]),
         float(f[4]), int(f[5]), float(f[6]))
        for f in raw_fleets
    ]

    # `initial_planets` is a frozen startup snapshot from before home
    # assignment, matching the live Kaggle contract.
    initial_7 = [
        (int(p[0]), int(p[1]), float(p[2]), float(p[3]),
         float(p[4]), float(p[5]), float(p[6]))
        for p in raw_initial_planets
    ]

    # `comet_planet_ids`: read off the is_comet flag (column 9) since it's
    # no longer carried in the planet tuple itself.
    comet_ids = [int(p[0]) for p in raw_planets if bool(p[9])]
    comets = [
        {
            "planet_ids": [int(pid) for pid in planet_ids],
            "paths": [[[float(x), float(y)] for (x, y) in path] for path in paths],
            "path_index": int(path_index),
        }
        for planet_ids, paths, path_index in raw_comets
    ]

    return {
        "player": int(seat),
        "step": step,
        "planets": planets_7,
        "fleets": fleets_7,
        "initial_planets": initial_7,
        "next_fleet_id": next_fleet_id,
        "comet_planet_ids": comet_ids,
        "comets": comets,
        "angular_velocity": angular_velocity,
        "remainingOverageTime": 60.0,
    }


# ---------------------------------------------------------------------------
# Move list → action tensor
# ---------------------------------------------------------------------------
def _angular_distance(a: float, b: float) -> float:
    d = (a - b + math.pi) % (2 * math.pi) - math.pi
    return abs(d)


def _quantize_ships_to_bucket(ships_raw: float, source_ships: float) -> int:
    if source_ships <= 0:
        return 0
    frac = float(ships_raw) / float(source_ships)
    # Largest bucket with fraction ≤ requested, so we never overshoot the
    # script's intent. If even bucket 0 is too big, fall back to 0 (25 %).
    chosen = 0
    for idx, f in enumerate(_BUCKET_FRACTIONS):
        if frac + 1e-6 >= f:
            chosen = idx
    return chosen


def _moves_to_action_row(
    moves: list[Any],
    kaggle_obs: dict[str, Any],
    seat: int,
    angular_velocity: float,
) -> np.ndarray:
    """Convert a script's move list into a (MAX_PLANETS, ACTION_CHANNELS) row.

    Slot order must match the training pipeline exactly: mine/enemy partitions
    are sorted in the seat-canonical order derived from each planet's initial
    coordinates, then tied by planet id. This mirrors Rust
    `compute_step_caches()` and the packaged submission builder.
    """
    out = np.zeros((MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)
    raw_planets = list(kaggle_obs.get("planets", []) or [])
    initial_planets = list(kaggle_obs.get("initial_planets", []) or [])
    effective_initial_planets = [list(p) for p in initial_planets]
    comet_init_by_id: dict[int, tuple[float, float]] = {}
    for cg in kaggle_obs.get("comets", []) or []:
        ids = cg.get("planet_ids", []) or []
        paths = cg.get("paths", []) or []
        for j, pid in enumerate(ids):
            if j < len(paths) and paths[j]:
                comet_init_by_id[int(pid)] = (float(paths[j][0][0]), float(paths[j][0][1]))
    for planet in effective_initial_planets:
        entry = comet_init_by_id.get(int(planet[0]))
        if entry is not None:
            planet[2] = entry[0]
            planet[3] = entry[1]
    num_agents = infer_num_agents_from_live_state(
        raw_planets,
        kaggle_obs.get("fleets", []) or [],
        seat,
        None,
    )

    mine_indices, enemy_indices = seat_ordered_planet_indices(
        raw_planets,
        effective_initial_planets,
        seat,
        num_agents,
        float(orbit_wars_rs.BOARD_SIZE),
    )
    mine = [raw_planets[idx] for idx in mine_indices]
    enemy = [raw_planets[idx] for idx in enemy_indices]

    if not mine or not moves:
        return out

    mine_slot_of_id: dict[int, int] = {int(p[0]): idx for idx, p in enumerate(mine)}

    # Pre-compute candidate target slots in the unified 80-wide table:
    # mine occupies slots [0, len(mine)), enemy occupies [MAX_PLANETS,
    # MAX_PLANETS + len(enemy)).
    candidates: list[tuple[int, tuple]] = []  # (unified_slot, planet_tuple)
    for idx, p in enumerate(enemy):
        if idx >= MAX_PLANETS:
            break
        candidates.append((MAX_PLANETS + idx, p))

    if not candidates:
        return out

    for move in moves:
        if not move or len(move) < 3:
            continue
        try:
            source_id = int(move[0])
            angle = float(move[1])
            ships_raw = float(move[2])
        except (TypeError, ValueError):
            continue

        src_slot = mine_slot_of_id.get(source_id)
        if src_slot is None or src_slot >= MAX_PLANETS:
            continue
        src = mine[src_slot]
        sx, sy, src_ships = float(src[2]), float(src[3]), float(src[5])
        if src_ships < 1.0:
            continue

        # Pick the candidate whose direction-from-source is angularly closest
        # to the move's angle. We don't predict orbital position here: the
        # script's lead_target already chose the angle to hit a future
        # position, and at the same flight time the candidate planets
        # themselves are also rotated, so the angle from the source to the
        # *candidate's current position* is a reasonable proxy when targets
        # are well-separated. (Comets, which break orbital symmetry, are
        # the one wobble — but they stay angularly distinct from orbital
        # planets in practice.)
        best_slot = -1
        best_delta = math.pi
        for slot, p in candidates:
            tx, ty = float(p[2]), float(p[3])
            cand_angle = math.atan2(ty - sy, tx - sx)
            delta = _angular_distance(angle, cand_angle)
            if delta < best_delta:
                best_delta = delta
                best_slot = slot
        # If no candidate matches well (>30° off the requested angle), the
        # script's intent doesn't map cleanly to any reachable target. Per
        # user request, route the ships toward the sun instead — pick the
        # target whose direct path from the source comes closest to the
        # sun center. The intercept solver will then aim into the sun zone
        # and the fleet will be destroyed crossing it (orbit_wars rule).
        if best_slot < 0 or best_delta > math.radians(30.0):
            sun_slot = -1
            best_sun_dist_sq = _SUN_R * _SUN_R  # require segment-grazes-sun
            for slot, p in candidates:
                d2 = _segment_min_dist_sq_to_sun(sx, sy, float(p[2]), float(p[3]))
                if d2 < best_sun_dist_sq:
                    best_sun_dist_sq = d2
                    sun_slot = slot
            if sun_slot < 0:
                # No candidate's path crosses the sun either → drop the move.
                continue
            best_slot = sun_slot

        bucket = _quantize_ships_to_bucket(ships_raw, src_ships)
        out[src_slot, 0] = 1.0
        out[src_slot, 1] = float(best_slot)
        out[src_slot, 2] = float(bucket)

    return out


# ---------------------------------------------------------------------------
# Subprocess-based worker pool for slow Kaggle-style scripts
# ---------------------------------------------------------------------------
# Kaggle-style scripts run as Python in a single thread per env. Slow scripts
# (e.g. lb-001.py at ~10 ms/call) become the bottleneck of the whole tournament
# when `parallel_envs` is high: 500 envs × 500 steps × 10 ms = ~42 min/pairing.
#
# We fan out per-env `agent(obs)` calls across **subprocesses** (NOT
# `multiprocessing.Pool`). The reason: on Windows, multiprocessing's `spawn`
# start method re-imports the parent's `__main__` module in every worker,
# which here pulls in `arena_core` → `orbit_env` → `torch` (with CUDA DLLs).
# 16 workers each loading 6 GB of CUDA mappings exhausted the paging file
# and froze the system. Plain `subprocess.Popen` of a minimal worker script
# (`_kaggle_worker.py`) imports nothing heavy — just the rule-script and its
# lib/ — so RSS stays small and start-up is fast.
#
# Tunables (env vars):
#   KAGGLE_ADAPTER_WORKERS — "auto" (default), "0" to disable, or an int.
#   KAGGLE_ADAPTER_THRESHOLD — minimum env count to engage the pool (default 16).

_WORKER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_kaggle_worker.py")


def _resolve_worker_count(env_count: int) -> int:
    raw = os.environ.get("KAGGLE_ADAPTER_WORKERS", "auto").strip().lower()
    if raw == "0":
        return 0
    if raw in ("", "auto"):
        cpu = os.cpu_count() or 1
        # Leave a core free; cap at env_count and at 16 to keep IPC sane.
        return max(1, min(env_count, cpu - 1, 16))
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def _resolve_threshold() -> int:
    try:
        return max(1, int(os.environ.get("KAGGLE_ADAPTER_THRESHOLD", "16")))
    except ValueError:
        return 16


def _read_exact(stream, n: int) -> bytes | None:
    buf = b""
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


class _SubprocessPool:
    """Persistent pool of worker subprocesses for one Kaggle-style script.

    Each worker is a separate Python process running `_kaggle_worker.py`,
    which imports ONLY the rule-script and its lib/ (no torch, no arena_core).
    Communication is length-prefixed pickle frames over stdin/stdout.

    `map(obs_list)` distributes obs round-robin across workers, runs them in
    parallel via threads (one thread per worker, each thread owns its
    subprocess pipes exclusively), and returns a list aligned with
    `obs_list`. Each result is `(ok: bool, payload)` — payload is the move
    list on ok=True, or an error string on ok=False.
    """

    def __init__(self, workers: int, script_path: str) -> None:
        env = os.environ.copy()
        # Worker doesn't need CUDA — keep the env clean and prevent any
        # accidental torch GPU-init if the script itself imports torch.
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env["CUDA_VISIBLE_DEVICES"] = "-1"

        creationflags = 0
        if sys.platform == "win32":
            # Detach from parent console so a Ctrl-C in the parent doesn't
            # propagate as ENTER-key noise into worker stdin.
            creationflags = subprocess.CREATE_NO_WINDOW

        self.script_path = script_path
        self.procs: list[subprocess.Popen] = []
        for _ in range(workers):
            proc = subprocess.Popen(
                [
                    sys.executable,
                    _WORKER_SCRIPT,
                    "--script", script_path,
                    "--script-dir", os.path.dirname(os.path.abspath(script_path)),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=sys.stderr,  # surface worker errors directly
                bufsize=0,           # unbuffered binary pipes
                env=env,
                creationflags=creationflags,
            )
            self.procs.append(proc)

    def map(self, obs_list: list[dict]) -> list[tuple[bool, Any]]:
        n = len(obs_list)
        results: list[Any] = [None] * n
        W = len(self.procs)

        # Round-robin slice assignment so contiguous "fast" envs don't all
        # land on one worker.
        per_worker_indices: list[list[int]] = [list(range(w, n, W)) for w in range(W)]

        def run_worker(worker_idx: int, indices: list[int]) -> None:
            proc = self.procs[worker_idx]
            for i in indices:
                payload = pickle.dumps(obs_list[i], protocol=pickle.HIGHEST_PROTOCOL)
                try:
                    proc.stdin.write(struct.pack(">I", len(payload)))
                    proc.stdin.write(payload)
                    proc.stdin.flush()
                    header = _read_exact(proc.stdout, 4)
                    if header is None:
                        results[i] = (False, f"worker {worker_idx} closed pipe")
                        return
                    size = struct.unpack(">I", header)[0]
                    resp_bytes = _read_exact(proc.stdout, size)
                    if resp_bytes is None:
                        results[i] = (False, f"worker {worker_idx} truncated response")
                        return
                    results[i] = pickle.loads(resp_bytes)
                except (BrokenPipeError, OSError) as exc:
                    results[i] = (False, f"worker {worker_idx} pipe error: {exc}")
                    return

        threads: list[threading.Thread] = []
        for w, indices in enumerate(per_worker_indices):
            if not indices:
                continue
            t = threading.Thread(target=run_worker, args=(w, indices), daemon=True)
            t.start()
            threads.append(t)
        for t in threads:
            t.join()

        # Any None remaining means the worker died before answering.
        for i in range(n):
            if results[i] is None:
                results[i] = (False, "worker did not return")
        return results

    def shutdown(self) -> None:
        # Send the explicit length=0 shutdown frame, then close stdin.
        for proc in self.procs:
            try:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.write(struct.pack(">I", 0))
                    proc.stdin.flush()
                    proc.stdin.close()
            except Exception:  # noqa: BLE001
                pass
        for proc in self.procs:
            try:
                proc.wait(timeout=2.0)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass


_REGISTERED_POOLS: list[_SubprocessPool] = []


def _shutdown_pools() -> None:
    for pool in _REGISTERED_POOLS:
        pool.shutdown()


atexit.register(_shutdown_pools)


# ---------------------------------------------------------------------------
# Public: wrap a Kaggle-style `agent(obs)` for the structured-state actor
# protocol used in `_run_game_chunk`.
# ---------------------------------------------------------------------------

def wrap_kaggle_agent(
    inner_fn: Callable[[Any], list[Any]],
    script_path: str | None = None,
) -> Callable:
    """Returns the structured-state actor closure consumed by `Competitor`
    when `needs_structured_state=True`. If `script_path` is given and the
    env-var configuration permits, slow scripts get a persistent subprocess
    pool that fans out the per-env calls across CPU cores."""

    pool_state: dict[str, Any] = {"pool": None, "tried": False, "warned_slow": False}
    threshold = _resolve_threshold()
    label = os.path.basename(script_path) if script_path else "<inline>"

    def _ensure_pool(env_count: int) -> _SubprocessPool | None:
        if pool_state["pool"] is not None:
            return pool_state["pool"]
        if pool_state["tried"]:
            return None
        pool_state["tried"] = True
        if script_path is None:
            return None
        workers = _resolve_worker_count(env_count)
        if workers <= 1:
            return None
        try:
            pool = _SubprocessPool(workers=workers, script_path=script_path)
        except Exception as exc:  # noqa: BLE001
            print(
                f"[kaggle_script_adapter] {label}: pool init failed ({exc!r}); "
                "falling back to single-thread"
            )
            return None
        _REGISTERED_POOLS.append(pool)
        pool_state["pool"] = pool
        print(f"[kaggle_script_adapter] {label}: spawned {workers}-worker subprocess pool")
        return pool

    timing = {"obs_s": 0.0, "pool_s": 0.0, "post_s": 0.0, "calls": 0, "last_print": time.perf_counter()}

    def actor(env: Any, env_indices: list[int], seat: int) -> np.ndarray:
        out = np.zeros((len(env_indices), MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)

        ta = time.perf_counter()
        obs_list = [_build_kaggle_obs(env, env_idx, seat) for env_idx in env_indices]
        tb = time.perf_counter()

        pool = _ensure_pool(len(env_indices)) if len(env_indices) >= threshold else None

        if pool is not None:
            results = pool.map(obs_list)
        else:
            t0 = time.perf_counter()
            results = []
            for obs in obs_list:
                try:
                    results.append((True, list(inner_fn(obs) or [])))
                except Exception as exc:  # noqa: BLE001
                    results.append((False, f"{type(exc).__name__}: {exc}"))
            dt = time.perf_counter() - t0
            if (
                not pool_state["warned_slow"]
                and len(env_indices) >= threshold
                and dt > 1.0
                and script_path is not None
            ):
                pool_state["warned_slow"] = True
                print(
                    f"[kaggle_script_adapter] {label}: sequential batch of "
                    f"{len(env_indices)} took {dt:.1f}s. "
                    "Set KAGGLE_ADAPTER_WORKERS=auto (default) to enable the pool."
                )

        tc = time.perf_counter()
        for local_i, (env_idx, result) in enumerate(zip(env_indices, results, strict=False)):
            ok, payload = result
            if not ok:
                print(f"[kaggle_script_adapter] {label} on env {env_idx}: {payload}")
                continue
            out[local_i] = _moves_to_action_row(
                payload or [],
                obs_list[local_i],
                seat,
                obs_list[local_i]["angular_velocity"],
            )
        td = time.perf_counter()

        timing["obs_s"] += tb - ta
        timing["pool_s"] += tc - tb
        timing["post_s"] += td - tc
        timing["calls"] += 1
        if td - timing["last_print"] > 30.0:
            print(
                f"[kaggle_script_adapter] {label} cumulative: "
                f"obs_build={timing['obs_s']:.1f}s pool={timing['pool_s']:.1f}s "
                f"post={timing['post_s']:.1f}s calls={timing['calls']}"
            )
            timing["last_print"] = td
        return out

    return actor
