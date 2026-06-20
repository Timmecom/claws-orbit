"""Entity-set transformer over present-step planets + fleets.

Motivation. Every prior model ate hand-aggregated PER-SEAT summary vectors, which
destroy the per-planet / per-fleet structure that combat is computed from -- which
is why GRU/LSTM/MLP all lost to GBDT. Combat resolution is a set of pairwise
planet<->fleet interactions, so the right inductive bias is attention over the raw
entities. This model tokenises each planet and each in-flight fleet of the PRESENT
step (one model call, no 15-step rollout chain), runs a transformer encoder, and
reads out 4 learnable seat-query tokens into the 12 targets.

The in-flight fleets (with inferred target + ETA) encode the near-future combat
setup; the deterministic group-I rollout projection is offered as an optional
per-seat prior the model can correct, NOT an iterative predict-then-simulate
pipeline. Toggle it with use_phys to test whether attention learns the physics.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..config import (
    CENTER, HORIZON, NEUTRAL_OWNER, ROTATION_RADIUS_LIMIT, RANDOM_SEED,
    VAL_FRACTION, MIN_DECISION_STEP, SCALE_SHIPS, SCALE_PLANETS, SCALE_PRODUCTION,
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
SHIPS_JOINT = 600.0


def _owner_slot(owner: int, owner2slot: dict) -> int:
    return 0 if owner == NEUTRAL_OWNER else owner2slot.get(owner, -1) + 1


def _step_tokens(step, seats, owner2slot):
    """Return (tokens (N,24), seat_feats (4,7)) for one present step."""
    motion = planet_motion(step.planets, step.angular_velocity)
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
    sf = np.zeros((4, SEAT_FEAT_DIM), dtype=np.float32)
    for slot, o in enumerate(seats):
        sf[slot] = [cur_s[o] / 100.0, cur_pr[o] / 10.0, cur_p[o] / 10.0,
                    (proj_ships[o] - cur_s[o]) / 100.0, (proj_plan[o] - cur_p[o]) / 5.0,
                    (proj_prod[o] - cur_pr[o]) / 10.0, proj_ships[o] / 100.0]
    return tok_arr, n, sf


@dataclass
class EntityData:
    tok_tr: np.ndarray; n_tr: np.ndarray; sf_tr: np.ndarray; y_tr: np.ndarray
    tok_va: np.ndarray; n_va: np.ndarray; sf_va: np.ndarray; y_va: np.ndarray


def _cache(mode, n_files):
    return CACHE_DIR / f"entity_{mode}_{n_files}.npz"


def build_entity_dataset(mode="4p", limit=None, use_cache=True) -> EntityData:
    files = sorted((EPISODES_DIR / mode).glob("episode-*.json"))
    if limit:
        files = files[:limit]
    cache = _cache(mode, len(files))
    if use_cache and cache.exists():
        d = np.load(cache)
        return EntityData(d["tok_tr"], d["n_tr"], d["sf_tr"], d["y_tr"],
                          d["tok_va"], d["n_va"], d["sf_va"], d["y_va"])

    per_game = []
    for f in files:
        replay = load_replay(f)
        seats = assign_seats(replay)
        if len(seats) < 4:
            continue
        owner2slot = {o: i for i, o in enumerate(seats)}
        n_steps = replay.num_steps
        last = n_steps - 1 - HORIZON
        if last < MIN_DECISION_STEP:
            continue
        toks, ns, sfs, ys = [], [], [], []
        for i in range(MIN_DECISION_STEP, last + 1):
            ta, n, sf = _step_tokens(replay.steps[i], seats, owner2slot)
            toks.append(ta); ns.append(n); sfs.append(sf)
            ys.append(target_vector(replay.steps[i], replay.steps[i + HORIZON], seats))
        if toks:
            per_game.append((np.asarray(toks), np.asarray(ns, np.int64),
                             np.asarray(sfs), np.asarray(ys, np.float32)))

    rng = np.random.default_rng(RANDOM_SEED)
    idx = rng.permutation(len(per_game))
    n_val = max(1, int(round(len(per_game) * VAL_FRACTION)))
    val = set(idx[:n_val].tolist())
    tr, va = [[], [], [], []], [[], [], [], []]
    for gi, g in enumerate(per_game):
        dst = va if gi in val else tr
        for k in range(4):
            dst[k].append(g[k])
    cat = lambda L: np.concatenate(L)
    data = EntityData(cat(tr[0]), cat(tr[1]), cat(tr[2]), cat(tr[3]),
                      cat(va[0]), cat(va[1]), cat(va[2]), cat(va[3]))
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(cache, tok_tr=data.tok_tr, n_tr=data.n_tr, sf_tr=data.sf_tr, y_tr=data.y_tr,
                 tok_va=data.tok_va, n_va=data.n_va, sf_va=data.sf_va, y_va=data.y_va)
    return data


class EntityTransformer(nn.Module):
    def __init__(self, d_model=128, nhead=8, layers=3, ff=256, use_phys=True):
        super().__init__()
        self.use_phys = use_phys
        self.embed = nn.Linear(TOKEN_DIM, d_model)
        self.seat_q = nn.Parameter(torch.randn(4, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model, nhead, ff, dropout=0.1,
                                         batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(enc, layers)
        head_in = d_model + (SEAT_FEAT_DIM if use_phys else 0)
        self.head = nn.Sequential(nn.Linear(head_in, d_model), nn.GELU(),
                                  nn.Dropout(0.1), nn.Linear(d_model, 3))

    def forward(self, tok, n, sf):
        B = tok.shape[0]
        x = self.embed(tok)                                   # (B,N,d)
        seat = self.seat_q.unsqueeze(0).expand(B, -1, -1)     # (B,4,d)
        h = torch.cat([seat, x], dim=1)                       # (B,4+N,d)
        ar = torch.arange(tok.shape[1], device=tok.device).unsqueeze(0)
        ent_pad = ar >= n.unsqueeze(1)                        # True = pad
        seat_pad = torch.zeros(B, 4, dtype=torch.bool, device=tok.device)
        mask = torch.cat([seat_pad, ent_pad], dim=1)
        h = self.enc(h, src_key_padding_mask=mask)
        seat_out = h[:, :4, :]                                # (B,4,d)
        if self.use_phys:
            seat_out = torch.cat([seat_out, sf], dim=-1)
        return self.head(seat_out).reshape(B, 12)             # (B,4,3)->(B,12)


def _raw_scales():
    return np.array([_KIND_BASE[t % 3] for t in range(12)], dtype=np.float32)


def train_entity(data: EntityData, epochs=80, batch=256, lr=1e-3, wd=1e-5,
                 patience=10, d_model=128, layers=3, nhead=8, use_phys=True, seed=0,
                 verbose=True, train_stride=1):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    raw = _raw_scales()                                  # base-scaled -> raw deltas

    # --- targets in RAW units, then standardise each of the 12 columns to unit
    #     variance so ships/planets/production contribute equally to the loss
    #     (the /600 ships scaling starved the ship gradient and froze it at 168).
    y_tr_raw = data.y_tr * raw
    y_va_raw = data.y_va * raw
    mu = y_tr_raw.mean(axis=0)
    sd = y_tr_raw.std(axis=0); sd[sd < 1e-6] = 1.0
    mu_t = torch.tensor(mu, dtype=torch.float32, device=dev)
    sd_t = torch.tensor(sd, dtype=torch.float32, device=dev)

    def T(a): return torch.tensor(a, dtype=torch.float32, device=dev)
    # subsample heavily-overlapping training windows for speed
    sl = slice(None, None, train_stride)
    tok_tr, sf_tr = T(data.tok_tr[sl]), T(data.sf_tr[sl])
    n_tr = torch.tensor(data.n_tr[sl], device=dev)
    y_tr = T((y_tr_raw[sl] - mu) / sd)
    tok_va, sf_va = T(data.tok_va), T(data.sf_va)
    n_va = torch.tensor(data.n_va, device=dev)

    model = EntityTransformer(d_model, nhead, layers, use_phys=use_phys).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.HuberLoss(delta=1.0)
    N = tok_tr.shape[0]
    best, best_pred, since = float("inf"), None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, batch):
            idx = perm[s:s + batch]
            opt.zero_grad()
            out = model(tok_tr[idx], n_tr[idx], sf_tr[idx])
            loss = loss_fn(out, y_tr[idx])
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            # batched eval: a single forward over all val rows materialises an
            # O(B * heads * N^2) attention tensor and OOMs on larger configs.
            outs = []
            for s in range(0, tok_va.shape[0], batch):
                outs.append(model(tok_va[s:s + batch], n_va[s:s + batch], sf_va[s:s + batch]))
            pred = torch.cat(outs, dim=0)
            pred_raw = (pred * sd_t + mu_t).cpu().numpy()
        mae = np.abs(pred_raw - y_va_raw).mean()
        ship = float(np.mean(np.abs(pred_raw - y_va_raw)[:, 0::3]))
        if mae < best - 1e-4:
            best, since, best_pred = mae, 0, pred_raw
        else:
            since += 1
        if verbose:
            import time as _t
            print(f"    ep{ep:02d} ship_mae={ship:7.2f} (best_all={best:.4f}) "
                  f"t={_t.strftime('%H:%M:%S')}", flush=True)
        if since >= patience:
            break
    return best_pred, y_va_raw
