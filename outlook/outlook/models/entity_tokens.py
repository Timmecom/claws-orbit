"""Torch-free entity tokeniser + cache builder for the entity transformer.

Split out of ``entity.py`` so the parallel cache-build workers do NOT import
torch. Tokenisation only needs numpy + the (torch-free) feature/replay modules,
so each spawned worker starts fast and stays small (no ~500 MB torch per
process). ``entity.py`` re-exports everything here for backward compatibility.
"""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from functools import partial

import numpy as np

from ..config import (
    CENTER, HORIZON, NEUTRAL_OWNER, RANDOM_SEED, VAL_FRACTION, MIN_DECISION_STEP,
    SCALE_SHIPS, SCALE_PLANETS, SCALE_PRODUCTION,
    TARGET_OWN, TARGET_NEUTRAL, TARGET_ENEMY,
)
from ..data.replays import load_replay
from ..datasets import EPISODES_DIR, CACHE_DIR
from ..features.geometry import (
    assign_seats, fleet_speed, planet_motion, infer_target, target_type, is_rotating,
)
from ..features.rollout import rollout_projection
from ..targets import target_vector

TOKEN_DIM = 24
SEAT_FEAT_DIM = 7
P_CAP = 32          # max planet tokens
F_CAP = 64          # max fleet tokens (keep the largest by ships)
N_CAP = P_CAP + F_CAP
_TTYPE_IDX = {TARGET_OWN: 19, TARGET_NEUTRAL: 20, TARGET_ENEMY: 21, None: 22}
_KIND_BASE = (SCALE_SHIPS, SCALE_PLANETS, SCALE_PRODUCTION)

# --- Phase-1 launch-targeting auxiliary supervision -------------------------
# Per planet token, the near-term (next K_LAUNCH steps) ships that will be
# *launched at* it, split friendly (reinforcement) / enemy (attack). This is the
# targeting signal the analysis says drives ship-delta -- "where fleets are aimed
# and what they hit" -- which volume-only features (group J) could not capture.
K_LAUNCH = 5
AUX_DIM = 2         # [incoming friendly ships, incoming enemy ships]
AUX_SCALE = 100.0


def _owner_slot(owner: int, owner2slot: dict) -> int:
    return 0 if owner == NEUTRAL_OWNER else owner2slot.get(owner, -1) + 1


def _step_tokens(step, seats, owner2slot, incoming=None):
    """Return (tokens (N,24), n, seat_feats (S,7), aux (N,AUX_DIM)).

    ``incoming`` (optional) maps planet_id -> [friendly_ships, enemy_ships] to be
    launched at that planet over the next K_LAUNCH steps; it fills the per-planet
    auxiliary target, aligned to the planet token order. Fleet/pad rows stay 0.
    """
    motion = planet_motion(step.planets, step.angular_velocity)
    aux = np.zeros((N_CAP, AUX_DIM), dtype=np.float32)
    toks = []
    for p in step.planets:
        slot = _owner_slot(p.owner, owner2slot)
        oh = [0.0] * 5
        if 0 <= slot < 5:
            oh[slot] = 1.0
        t = [0.0] * TOKEN_DIM
        t[0] = 1.0                                   # is_planet
        t[2:7] = oh
        t[7] = (p.x - CENTER) / 50.0
        t[8] = (p.y - CENTER) / 50.0
        t[9] = p.ships / 100.0
        t[10] = p.production / 10.0
        t[11] = p.radius / 10.0
        t[12] = 1.0 if is_rotating(p) else 0.0
        t[13] = math.hypot(p.x - CENTER, p.y - CENTER) / 50.0
        t[14] = 1.0 if p.is_comet else 0.0
        j = len(toks)
        if incoming is not None and j < N_CAP:
            inc = incoming.get(p.id)
            if inc is not None:
                aux[j, 0] = inc[0] / AUX_SCALE
                aux[j, 1] = inc[1] / AUX_SCALE
        toks.append(t)
    fl = []
    for f in step.fleets:
        tgt, eta, _kind = infer_target(f, step.planets, step.angular_velocity, motion=motion)
        tt = target_type(f.owner, tgt) if tgt is not None else None
        slot = _owner_slot(f.owner, owner2slot)
        oh = [0.0] * 5
        if 0 <= slot < 5:
            oh[slot] = 1.0
        t = [0.0] * TOKEN_DIM
        t[1] = 1.0                                   # is_fleet
        t[2:7] = oh
        t[7] = (f.x - CENTER) / 50.0
        t[8] = (f.y - CENTER) / 50.0
        t[9] = f.ships / 100.0
        t[15] = fleet_speed(f.ships) / 6.0
        t[16] = math.cos(f.angle)
        t[17] = math.sin(f.angle)
        t[18] = min(eta, 30.0) / 15.0
        t[_TTYPE_IDX[tt]] = 1.0
        if tgt is not None:
            t[23] = math.hypot(tgt.x - f.x, tgt.y - f.y) / 100.0
        fl.append((f.ships, t))
    # cap fleets: keep the largest by ships
    fl.sort(key=lambda kv: kv[0], reverse=True)
    toks += [t for _s, t in fl[:F_CAP]]
    toks = toks[:N_CAP]
    tok_arr = np.zeros((N_CAP, TOKEN_DIM), dtype=np.float32)
    n = len(toks)
    if n:
        tok_arr[:n] = np.asarray(toks, dtype=np.float32)

    # group-I per-seat physics prior
    proj_ships, proj_plan, proj_prod = rollout_projection(step, seats, HORIZON)
    cur_s = {o: 0.0 for o in seats}; cur_p = {o: 0.0 for o in seats}; cur_pr = {o: 0.0 for o in seats}
    for p in step.planets:
        if p.owner in cur_s:
            cur_s[p.owner] += p.ships; cur_p[p.owner] += 1.0; cur_pr[p.owner] += p.production
    for f in step.fleets:
        if f.owner in cur_s:
            cur_s[f.owner] += f.ships
    sf = np.zeros((len(seats), SEAT_FEAT_DIM), dtype=np.float32)
    for slot, o in enumerate(seats):
        sf[slot] = [cur_s[o] / 100.0, cur_pr[o] / 10.0, cur_p[o] / 10.0,
                    (proj_ships[o] - cur_s[o]) / 100.0, (proj_plan[o] - cur_p[o]) / 5.0,
                    (proj_prod[o] - cur_pr[o]) / 10.0, proj_ships[o] / 100.0]
    return tok_arr, n, sf, aux


@dataclass
class EntityData:
    tok_tr: np.ndarray; n_tr: np.ndarray; sf_tr: np.ndarray; y_tr: np.ndarray
    tok_va: np.ndarray; n_va: np.ndarray; sf_va: np.ndarray; y_va: np.ndarray
    aux_tr: np.ndarray = None; aux_va: np.ndarray = None  # per-planet launch labels


def _cache(mode, n_files, with_aux=False):
    tag = "_aux" if with_aux else ""
    return CACHE_DIR / f"entity_{mode}_{n_files}{tag}.npz"


def _seats_for_mode(mode: str) -> int:
    """Number of seats (=output groups) for a mode: 2 for 2p, else 4."""
    return 2 if str(mode).startswith("2") else 4


def _launch_targets(replay):
    """Per step t (>=1), the fleets *launched* at t as (target_planet_id, owner,
    ships). A launch is a fleet id present at t but not at t-1; its destination
    is the engine-faithful forward-sim target on the step-t board."""
    out = [[] for _ in range(replay.num_steps)]
    prev_ids = set()
    for t, step in enumerate(replay.steps):
        ids = {f.id for f in step.fleets}
        if t > 0:
            motion = planet_motion(step.planets, step.angular_velocity)
            for f in step.fleets:
                if f.id in prev_ids:
                    continue
                tgt, _eta, _kind = infer_target(f, step.planets,
                                                step.angular_velocity, motion=motion)
                if tgt is not None:
                    out[t].append((tgt.id, f.owner, f.ships))
        prev_ids = ids
    return out


def _incoming_at(events, i, owner_at_i, K):
    """Aggregate launches in (i, i+K] into {planet_id: [friendly, enemy]} ships,
    classified against each target planet's owner at the present step i."""
    inc = {}
    hi = min(i + K, len(events) - 1)
    for t in range(i + 1, hi + 1):
        for tgt_id, owner, ships in events[t]:
            o_i = owner_at_i.get(tgt_id)
            if o_i is None:
                continue
            slot = inc.get(tgt_id)
            if slot is None:
                slot = inc[tgt_id] = [0.0, 0.0]
            slot[0 if owner == o_i else 1] += ships
    return inc


def _build_one_game(path, n_seats=4, with_aux=False):
    """Tokenise one replay into (tok, n, seat_feat, y[, aux]) arrays, or None.

    Module-level + side-effect-free so it (or a functools.partial binding
    ``n_seats``/``with_aux``) is picklable for ProcessPoolExecutor (Windows
    spawn). The per-game work is independent, so the build parallelises across
    games; the parent keeps input order, so the by-game split is identical to the
    serial build regardless of worker count. With ``with_aux`` it also emits the
    per-planet near-term launch-targeting labels (Phase-1 supervision)."""
    replay = load_replay(path)
    seats = assign_seats(replay)
    if len(seats) < n_seats:
        return None
    seats = seats[:n_seats]
    owner2slot = {o: i for i, o in enumerate(seats)}
    last = replay.num_steps - 1 - HORIZON
    if last < MIN_DECISION_STEP:
        return None
    events = _launch_targets(replay) if with_aux else None
    toks, ns, sfs, ys, auxs = [], [], [], [], []
    for i in range(MIN_DECISION_STEP, last + 1):
        incoming = None
        if with_aux:
            owner_at_i = {p.id: p.owner for p in replay.steps[i].planets}
            incoming = _incoming_at(events, i, owner_at_i, K_LAUNCH)
        ta, n, sf, aux = _step_tokens(replay.steps[i], seats, owner2slot, incoming)
        toks.append(ta); ns.append(n); sfs.append(sf); auxs.append(aux)
        ys.append(target_vector(replay.steps[i], replay.steps[i + HORIZON], seats))
    if not toks:
        return None
    out = [np.asarray(toks), np.asarray(ns, np.int64),
           np.asarray(sfs), np.asarray(ys, np.float32)]
    if with_aux:
        out.append(np.asarray(auxs, np.float32))
    return tuple(out)


def _default_workers() -> int:
    """Process count for the cache build: OUTLOOK_WORKERS env, else cores-1."""
    env = os.environ.get("OUTLOOK_WORKERS")
    if env is not None:
        return max(1, int(env))
    return max(1, (os.cpu_count() or 2) - 1)


def build_entity_dataset(mode="4p", limit=None, use_cache=True, workers=None,
                         n_seats=None, with_aux=False) -> EntityData:
    if n_seats is None:
        n_seats = _seats_for_mode(mode)
    files = sorted((EPISODES_DIR / mode).glob("episode-*.json"))
    if limit:
        files = files[:limit]
    cache = _cache(mode, len(files), with_aux)
    if use_cache and cache.exists():
        d = np.load(cache)
        return EntityData(d["tok_tr"], d["n_tr"], d["sf_tr"], d["y_tr"],
                          d["tok_va"], d["n_va"], d["sf_va"], d["y_va"],
                          d["aux_tr"] if with_aux else None,
                          d["aux_va"] if with_aux else None)

    if workers is None:
        workers = _default_workers()
    paths = [str(f) for f in files]
    proc = partial(_build_one_game, n_seats=n_seats, with_aux=with_aux)  # picklable for spawn

    def _serial():
        out = []
        for p in paths:
            res = proc(p)
            if res is not None:
                out.append(res)
        return out

    per_game = None
    if workers > 1 and len(paths) > 1:
        t0 = time.time()
        print(f"building entity cache: {len(paths)} games ({mode}, {n_seats} seats) "
              f"on {workers} workers", flush=True)
        try:
            acc = []
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for res in ex.map(proc, paths, chunksize=8):
                    if res is not None:
                        acc.append(res)
            per_game = acc
            print(f"  tokenised {len(per_game)} games in {time.time()-t0:.0f}s", flush=True)
        except (BrokenProcessPool, OSError) as e:
            # e.g. spawn can't re-import the main module (stdin/-c, frozen).
            # Fall back to a serial build so the run still completes.
            print(f"  parallel build unavailable ({type(e).__name__}); "
                  f"falling back to serial", flush=True)
            per_game = None
    if per_game is None:
        per_game = _serial()

    rng = np.random.default_rng(RANDOM_SEED)
    idx = rng.permutation(len(per_game))
    n_val = max(1, int(round(len(per_game) * VAL_FRACTION)))
    val = set(idx[:n_val].tolist())
    nk = 5 if with_aux else 4
    tr, va = [[] for _ in range(nk)], [[] for _ in range(nk)]
    for gi, g in enumerate(per_game):
        dst = va if gi in val else tr
        for k in range(nk):
            dst[k].append(g[k])
    cat = lambda L: np.concatenate(L)
    data = EntityData(cat(tr[0]), cat(tr[1]), cat(tr[2]), cat(tr[3]),
                      cat(va[0]), cat(va[1]), cat(va[2]), cat(va[3]),
                      cat(tr[4]) if with_aux else None,
                      cat(va[4]) if with_aux else None)
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        arrs = dict(tok_tr=data.tok_tr, n_tr=data.n_tr, sf_tr=data.sf_tr, y_tr=data.y_tr,
                    tok_va=data.tok_va, n_va=data.n_va, sf_va=data.sf_va, y_va=data.y_va)
        if with_aux:
            arrs["aux_tr"] = data.aux_tr; arrs["aux_va"] = data.aux_va
        np.savez(cache, **arrs)
    return data
