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

The torch-free tokeniser + parallel cache builder live in ``entity_tokens.py``
(re-exported below) so the build workers never import torch.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .entity_tokens import (  # re-exported: torch-free tokeniser + cache builder
    TOKEN_DIM, SEAT_FEAT_DIM, AUX_DIM, _KIND_BASE, EntityData,
    build_entity_dataset, _step_tokens, _build_one_game, _default_workers,
)

SHIPS_JOINT = 600.0
GEO_DIM = 9         # pairwise-geometry features fed into the attention-bias MLP


def _aux_head(d_model, aux_dim):
    return nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(),
                         nn.Linear(d_model // 2, aux_dim))


class EntityTransformer(nn.Module):
    def __init__(self, d_model=128, nhead=8, layers=3, ff=256, use_phys=True,
                 n_seats=4, aux_dim=0):
        super().__init__()
        self.use_phys = use_phys
        self.n_seats = n_seats
        self.aux_dim = aux_dim
        self.embed = nn.Linear(TOKEN_DIM, d_model)
        self.seat_q = nn.Parameter(torch.randn(n_seats, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model, nhead, ff, dropout=0.1,
                                         batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(enc, layers)
        head_in = d_model + (SEAT_FEAT_DIM if use_phys else 0)
        self.head = nn.Sequential(nn.Linear(head_in, d_model), nn.GELU(),
                                  nn.Dropout(0.1), nn.Linear(d_model, 3))
        self.aux_head = _aux_head(d_model, aux_dim) if aux_dim else None

    def forward(self, tok, n, sf, return_aux=False):
        B = tok.shape[0]
        S = self.n_seats
        x = self.embed(tok)                                   # (B,N,d)
        seat = self.seat_q.unsqueeze(0).expand(B, -1, -1)     # (B,S,d)
        h = torch.cat([seat, x], dim=1)                       # (B,S+N,d)
        ar = torch.arange(tok.shape[1], device=tok.device).unsqueeze(0)
        ent_pad = ar >= n.unsqueeze(1)                        # True = pad
        seat_pad = torch.zeros(B, S, dtype=torch.bool, device=tok.device)
        mask = torch.cat([seat_pad, ent_pad], dim=1)
        h = self.enc(h, src_key_padding_mask=mask)
        seat_out = h[:, :S, :]                                # (B,S,d)
        if self.use_phys:
            seat_out = torch.cat([seat_out, sf], dim=-1)
        main = self.head(seat_out).reshape(B, S * 3)          # (B,S,3)->(B,3S)
        if return_aux and self.aux_head is not None:
            return main, self.aux_head(h[:, S:, :])           # (B,N,aux_dim)
        return main


def _pair_geo(tok: torch.Tensor) -> torch.Tensor:
    """Pairwise planet/fleet geometry features for the attention bias.

    Derived purely from the present-step token tensor (no cache rebuild). Token
    cols 7/8 are center-relative x/y (/50), cols 16/17 are the fleet heading unit
    vector (0 for planets). With i the QUERY entity (dim 1) and j the KEY entity
    (dim 2) the returned (B, N, N, GEO_DIM) features are::

        dx, dy      relative displacement  j - i
        dist        Euclidean separation
        inv         1/(1+dist)             locality / neighbourhood gate
        align_i     heading_i . unit(i->j) is query-fleet i aimed at j?
        align_j     heading_j . unit(j->i) is key-fleet j aimed at i?
        dr          orbital-radius difference about the sun
        cosd, sind  angular separation of the two position vectors about center

    Padded tokens are all-zero, so their geometry is harmless -- they are masked
    out as keys by the padding mask before the bias is ever used.
    """
    px, py = tok[..., 7], tok[..., 8]                      # (B,N) center-relative
    hx, hy = tok[..., 16], tok[..., 17]                    # (B,N) fleet heading unit
    dx = px[:, None, :] - px[:, :, None]                   # (B,N,N) = xj - xi
    dy = py[:, None, :] - py[:, :, None]
    dist = torch.sqrt(dx * dx + dy * dy + 1e-8)
    inv = 1.0 / (1.0 + dist)
    ux, uy = dx / dist, dy / dist                          # unit i->j
    align_i = hx[:, :, None] * ux + hy[:, :, None] * uy    # fleet i aimed at j
    align_j = -(hx[:, None, :] * ux + hy[:, None, :] * uy)  # fleet j aimed at i
    ri = torch.sqrt(px * px + py * py + 1e-8)              # (B,N) orbital radius
    dr = ri[:, :, None] - ri[:, None, :]
    dot = px[:, :, None] * px[:, None, :] + py[:, :, None] * py[:, None, :]
    crs = px[:, :, None] * py[:, None, :] - py[:, :, None] * px[:, None, :]
    rr = ri[:, :, None] * ri[:, None, :] + 1e-6
    cosd, sind = dot / rr, crs / rr
    return torch.stack([dx, dy, dist, inv, align_i, align_j, dr, cosd, sind], dim=-1)


class _GeoEncoderLayer(nn.Module):
    """Post-norm transformer encoder layer with an additive per-head attention
    bias (the pairwise geometry), matching the stock TransformerEncoderLayer
    structure (GELU FFN, attn + residual dropout) so the only delta vs the
    baseline model is the geometry term.

    Attention runs through ``F.scaled_dot_product_attention`` -- the same fused
    CPU kernel the stock encoder uses -- with the geometry+padding mask passed as
    its additive ``attn_mask`` (SDPA computes ``softmax(QK^T/sqrt(d) + mask)``,
    exactly the bias semantics). This avoids materialising the explicit softmax /
    weight tensors and roughly halves the per-step cost vs a hand-rolled matmul
    attention, which matters on small CPU boxes where all cores are already busy.
    """

    def __init__(self, d_model, nhead, ff, dropout):
        super().__init__()
        assert d_model % nhead == 0
        self.nhead, self.dh = nhead, d_model // nhead
        self.dropout_p = dropout
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.o = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, ff), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(ff, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, attn_mask):
        # x (B,L,d); attn_mask (B,H,L,L) additive logits (-inf on padded keys)
        B, L, d = x.shape
        H, dh = self.nhead, self.dh
        q = self.q(x).view(B, L, H, dh).transpose(1, 2)
        k = self.k(x).view(B, L, H, dh).transpose(1, 2)
        v = self.v(x).view(B, L, H, dh).transpose(1, 2)
        ctx = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0)
        ctx = ctx.transpose(1, 2).reshape(B, L, d)
        x = self.norm1(x + self.drop(self.o(ctx)))
        x = self.norm2(x + self.ff(x))
        return x


class GeoEntityTransformer(nn.Module):
    """Entity-set transformer with pairwise-geometry relative-position bias.

    Identical read-out to :class:`EntityTransformer` (4 learnable seat queries ->
    12 targets, optional group-I physics prior), but every attention layer adds a
    learned function of the pairwise planet/fleet geometry to its logits. The bias
    MLP's last layer is zero-initialised, so training starts exactly at the
    baseline transformer and *learns* how much geometry to inject. The bias spans
    only entity<->entity pairs; seat-query rows/cols carry zero bias so the
    read-out tokens stay position-free.
    """

    def __init__(self, d_model=96, nhead=6, layers=2, ff=256, use_phys=True,
                 geo_hidden=16, n_seats=4, aux_dim=0):
        super().__init__()
        self.use_phys, self.nhead = use_phys, nhead
        self.n_seats = n_seats
        self.aux_dim = aux_dim
        self.embed = nn.Linear(TOKEN_DIM, d_model)
        self.seat_q = nn.Parameter(torch.randn(n_seats, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [_GeoEncoderLayer(d_model, nhead, ff, 0.1) for _ in range(layers)])
        self.geo_mlp = nn.Sequential(nn.Linear(GEO_DIM, geo_hidden), nn.GELU(),
                                     nn.Linear(geo_hidden, nhead))
        nn.init.zeros_(self.geo_mlp[-1].weight)
        nn.init.zeros_(self.geo_mlp[-1].bias)
        head_in = d_model + (SEAT_FEAT_DIM if use_phys else 0)
        self.head = nn.Sequential(nn.Linear(head_in, d_model), nn.GELU(),
                                  nn.Dropout(0.1), nn.Linear(d_model, 3))
        self.aux_head = _aux_head(d_model, aux_dim) if aux_dim else None

    def forward(self, tok, n, sf, return_aux=False):
        B, N, _ = tok.shape
        S = self.n_seats
        L = N + S
        x = self.embed(tok)
        seat = self.seat_q.unsqueeze(0).expand(B, -1, -1)
        h = torch.cat([seat, x], dim=1)                       # (B,S+N,d)
        ent_bias = self.geo_mlp(_pair_geo(tok)).permute(0, 3, 1, 2)  # (B,H,N,N)
        bias = h.new_zeros(B, self.nhead, L, L)
        bias[:, :, S:, S:] = ent_bias                         # seat pairs stay 0
        ar = torch.arange(N, device=tok.device).unsqueeze(0)
        ent_pad = ar >= n.unsqueeze(1)
        seat_pad = torch.zeros(B, S, dtype=torch.bool, device=tok.device)
        key_pad = torch.cat([seat_pad, ent_pad], dim=1)       # (B,L) True=pad
        # fold padding into the additive bias once -> reused by every layer
        attn_mask = bias.masked_fill(key_pad[:, None, None, :], float("-inf"))
        for blk in self.blocks:
            h = blk(h, attn_mask)
        seat_out = h[:, :S, :]
        if self.use_phys:
            seat_out = torch.cat([seat_out, sf], dim=-1)
        main = self.head(seat_out).reshape(B, S * 3)
        if return_aux and self.aux_head is not None:
            return main, self.aux_head(h[:, S:, :])           # (B,N,aux_dim)
        return main


def _raw_scales(n_out=12):
    return np.array([_KIND_BASE[t % 3] for t in range(n_out)], dtype=np.float32)


def train_entity(data: EntityData, epochs=80, batch=256, lr=1e-3, wd=1e-5,
                 patience=10, d_model=128, layers=3, nhead=8, use_phys=True, seed=0,
                 verbose=True, train_stride=1, use_geo=False, aux_weight=0.0):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n_out = data.y_tr.shape[1]                           # 3*n_seats (12 4p, 6 2p)
    n_seats = n_out // 3
    raw = _raw_scales(n_out)                              # base-scaled -> raw deltas
    use_aux = aux_weight > 0.0 and data.aux_tr is not None
    aux_dim = AUX_DIM if use_aux else 0

    # --- targets in RAW units, then standardise each of the n_out columns to unit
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

    if use_aux:
        # standardise the per-planet launch labels (log1p tames the heavy tail),
        # supervised only on real planet tokens via a mask
        a_tr = np.log1p(data.aux_tr[sl]); a_mu = a_tr.reshape(-1, AUX_DIM).mean(0)
        a_sd = a_tr.reshape(-1, AUX_DIM).std(0); a_sd[a_sd < 1e-6] = 1.0
        aux_tr = T((a_tr - a_mu) / a_sd)
        # planet-token mask: is_planet (col 0) and not padded
        pj = torch.arange(tok_tr.shape[1], device=dev).unsqueeze(0)
        pmask_tr = (tok_tr[:, :, 0] > 0.5) & (pj < n_tr.unsqueeze(1))

    cls = GeoEntityTransformer if use_geo else EntityTransformer
    model = cls(d_model, nhead, layers, use_phys=use_phys, n_seats=n_seats,
                aux_dim=aux_dim).to(dev)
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
            if use_aux:
                out, aux_pred = model(tok_tr[idx], n_tr[idx], sf_tr[idx], return_aux=True)
                loss = loss_fn(out, y_tr[idx])
                m = pmask_tr[idx]
                if m.any():
                    loss = loss + aux_weight * loss_fn(aux_pred[m], aux_tr[idx][m])
            else:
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
