# Orbit Wars V3 — Observation & Action Space Specification

Status: implementation contract  
Coexists with: V2 (SPACES.md) — V2 is read-only and unchanged  
Comets: deferred (layout reserves space for future comet block)

---

## 1. Design goals

V3 addresses three observed V2 weaknesses:

1. **Slow opening expansion** — policy lacks board-level context (board type, expansion race, ETA advantage)
2. **Catastrophic early-midgame losses** — policy cannot reason about frontier exposure, per-opponent pressure, or second-front risk
3. **Weak 4p strategic awareness** — opponents collapse into global aggregates; policy cannot distinguish who is weak, who threatens, who is busy

V3 also introduces a **dual-mode action space** (target-mode for precise captures, source-mode for raw sends) to enable more expressive fleet control.

---

## 2. Observation layout

### 2.1 Token structure

```
[CLS]                                          1 token
[mine normal planet tokens]                   44 tokens   (44 x Fp)
[non-mine normal planet tokens]               44 tokens   (44 x Fp)
[player/opponent tokens]                       4 tokens   (4 x Fo)
[quadrant tokens]                              4 tokens   (4 x Fq)
[board-spec token]                             1 token    (1 x Fb)
[expansion-candidate tokens]                   8 tokens   (8 x Fe)
                                              --------
Total transformer input:                     106 tokens + CLS
```

### 2.2 Flat observation vector

The Rust environment emits a single flat `f32` vector. Python parses it into blocks.

```
Indices 0                 .. V3_MY_PLANET_BLOCK              : mine planets     (44 x 45 = 1980)
Indices V3_MY_PLANET_BLOCK .. +V3_ENEMY_PLANET_BLOCK         : enemy planets    (44 x 45 = 1980)
Indices ...                .. +V3_PLAYER_BLOCK               : player tokens    (4 x 28 = 112)
Indices ...                .. +V3_QUADRANT_BLOCK             : quadrant tokens  (4 x 26 = 104)
Indices ...                .. +V3_BOARDSPEC_BLOCK            : board-spec       (22)
Indices ...                .. +V3_EXPANSION_BLOCK            : expansion cands  (8 x 14 = 112)
Indices ...                .. +V3_GLOBAL_FEATS               : globals          (30)
                                                              ---------
Total V3_OBS_DIM:                                              4340
```

Feature counts are starting estimates and will be finalized during implementation.

---

## 3. Per-planet features (Fp = ~45)

Each planet slot carries 45 features. The first 33 are v2-compatible (same semantics, same order) plus 12 new features appended.

### 3.1 Retained V2 features (0-32)

| Idx | Feature | Normalization |
|----:|---------|---------------|
| 0 | `active` slot flag | +1 real, -1 pad |
| 1 | `is_comet` | -1/+1 |
| 2 | `is_neutral` | -1/+1 |
| 3 | `enemy_owner_class` (seat-relative) | 0-3 / scale |
| 4-6 | clockwise / counter-clockwise / diagonal owner flags | -1/+1 |
| 7-8 | rotated x, y position | / half-board, clamp [-1,1] |
| 9-10 | rotated x, y velocity | / ship_speed, clamp [-1,1] |
| 11 | radius / 5 | |
| 12 | production / 5 | |
| 13 | ships / 1000 (clipped) | |
| 14 | log ships: ln(1+ships) / ln(1000) | |
| 15 | ship share: ships / total_ships | 2x-1 |
| 16 | prod share: prod / max_prod | 2x-1 |
| 17-18 | centroid offset x, y | / half-board |
| 19 | inside centroid radius | -1/+1 |
| 20 | radial strength score | |
| 21 | path to centroid crosses sun | -1/+1 |
| 22 | friendly inbound / 10 | |
| 23 | enemy inbound / 10 | |
| 24 | near fleet density / 15 | |
| 25 | mid fleet density / 50 | |
| 26 | rotating flag | -1/+1 |
| 27 | orbital radius / ROTATION_RADIUS_LIMIT | |
| 28-29 | orbital angle components (trig, rotated) | [-1,1] |
| 30 | prod - mean_prod / 5 | |
| 31 | targetability score | |
| 32 | path from nearest owned crosses sun | -1/+1 |

### 3.2 New V3 features (33-44)

| Idx | Feature | Priority | Definition | Normalization |
|----:|---------|:--------:|------------|---------------|
| 33 | `owner_ship_concentration` | **S** | planet.ships / owner_total_controlled_ships (0 for neutral) | 2x-1 |
| 34 | `signed_power_or_capture_burden` | **S** | positive for mine/enemy, negative for neutral, vs my controlled ships | clip/scale [-1,1] |
| 35 | `capture_cost_vs_my_power` | **S** | non-mine: planet.ships / my_controlled_ships; mine: 0 | clip/scale |
| 36 | `controlled_ship_share` | **A** | planet.ships / total_controlled_ships (excl. neutral) | 2x-1 |
| 37 | `target_future_cost` | **S** | ships + prod * eta_from_nearest_source | / 1000, clip |
| 38 | `target_roi` | **A** | prod / (capture_cost + eta) | clip/scale |
| 39 | `my_eta_to_nearest_source` | **S** | ETA from nearest owned planet | / 100, 2x-1 |
| 40 | `nearest_opponent_eta` | **S** | ETA from nearest opponent planet | / 100, 2x-1 |
| 41 | `my_eta_advantage` | **S** | opponent_eta - my_eta (positive = I'm closer) | / 50, clip [-1,1] |
| 42 | `planet_vulnerability` | **S** | mine: enemy_hit_power / (ships + reinforce_power); else: 0 | clip/scale |
| 43 | `quadrant_id` | **A** | 0=home, 1=cw, 2=ccw, 3=diag | / 3, 2x-1 |
| 44 | `owner_relation_id` | **S** | 0=self, 1=neutral, 2=cw, 3=ccw, 4=diag | / 4, 2x-1 |

### 3.3 Embedding augmentation (Python side)

In the policy network, each planet token receives additional learned embeddings:

```
token = planet_proj(45 -> d_model)
      + side_embedding[mine=0, enemy=1]
      + owner_relation_embedding[self=0, neutral=1, cw=2, ccw=3, diag=4]
      + token_type_embedding[planet=0]
```

---

## 4. Player/opponent block (Fo = ~28)

4 tokens in learner-relative order: `[self, clockwise, counter-clockwise, diagonal]`

### 4.1 Core features

| Idx | Feature | Priority | Normalization |
|----:|---------|:--------:|---------------|
| 0 | `alive` | **S** | -1/+1 |
| 1 | `controlled_ships` (planet + fleet, excl. neutral) | **S** | / 1000, clip |
| 2 | `planet_ships` | **S** | / 1000, clip |
| 3 | `fleet_ships` | **A** | / 500, clip |
| 4 | `owned_production` | **S** | / V3_MAX_TOTAL_PROD |
| 5 | `owned_planet_count` | **A** | / 44, 2x-1 |
| 6 | `fleet_count` | **B** | / 50, clip |
| 7 | `controlled_ship_share` | **S** | 2x-1 |
| 8 | `owned_prod_share` | **S** | 2x-1 |
| 9 | `board_prod_share` | **A** | 2x-1 |
| 10 | `rank_by_ships` | **S** | / 3, 2x-1 |
| 11 | `rank_by_prod` | **S** | / 3, 2x-1 |
| 12 | `weakest_player_flag` | **S** | -1/+1 |
| 13 | `strongest_player_flag` | **S** | -1/+1 |
| 14-15 | `centroid_x, centroid_y` | **S** | / half-board, rotated to learner frame |
| 16 | `centroid_radius` | **A** | / half-board |
| 17 | `distance_to_my_centroid` | **A** | / board_diag, 2x-1 |
| 18 | `border_adjacency_vs_me` | **S** | clip/scale |

### 4.2 Pressure features

| Idx | Feature | Priority | Normalization |
|----:|---------|:--------:|---------------|
| 19 | `pressure_to_me` (inbound fleets + ships near my frontier) | **S** | / 500, clip |
| 20 | `pressure_from_me` (my fleets heading toward them) | **A** | / 500, clip |
| 21 | `pressure_to_others` (their fleets not heading at me) | **S** | / 500, clip |
| 22 | `inbound_ships_to_my_planets` | **S** | / 500, clip |
| 23 | `ships_near_my_frontier` | **S** | / 500, clip |
| 24 | `enemy_hit_power_25` | **S** | / 500, clip |
| 25 | `enemy_hit_power_50` | **A** | / 500, clip |

### 4.3 Momentum features (v3.1 — initially zero-filled)

| Idx | Feature | Priority | Windows |
|----:|---------|:--------:|---------|
| 26 | `ship_share_delta_10` | **S** | 10 steps |
| 27 | `prod_share_delta_10` | **S** | 10 steps |

### 4.4 Embedding augmentation

```
player_token = player_proj(28 -> d_model)
             + token_type_embedding[player=1]
             + player_relation_embedding[self=0, cw=1, ccw=2, diag=3]
```

---

## 5. Quadrant block (Fq = ~26)

4 tokens in learner-relative order: `[home, clockwise_side, counter_clockwise_side, diagonal_far]`

Quadrant assignment: each planet belongs to the quadrant of its seat-canonical initial position. Quadrant boundaries are the two diagonals through the board center (x=50, y=50).

### 5.1 Control features

| Idx | Feature | Priority | Normalization |
|----:|---------|:--------:|---------------|
| 0 | `my_ships_in_quadrant` | **S** | / 500, clip |
| 1 | `my_prod_in_quadrant` | **S** | / V3_MAX_TOTAL_PROD |
| 2 | `my_planet_count` | **A** | / 20 |
| 3 | `neutral_ships` | **S** | / 500, clip |
| 4 | `neutral_prod` | **S** | / V3_MAX_TOTAL_PROD |
| 5 | `cw_ships` | **S** | / 500, clip |
| 6 | `ccw_ships` | **S** | / 500, clip |
| 7 | `diag_ships` | **A** | / 500, clip |
| 8 | `cw_prod` | **S** | / V3_MAX_TOTAL_PROD |
| 9 | `ccw_prod` | **S** | / V3_MAX_TOTAL_PROD |
| 10 | `diag_prod` | **A** | / V3_MAX_TOTAL_PROD |

### 5.2 Pressure and safety features

| Idx | Feature | Priority | Normalization |
|----:|---------|:--------:|---------------|
| 11 | `my_inbound_ships_to_quadrant` | **A** | / 300, clip |
| 12 | `enemy_inbound_ships` (all opponents combined) | **S** | / 300, clip |
| 13 | `my_frontier_planets` | **S** | / 10 |
| 14 | `my_vulnerable_planets` | **S** | / 10 |
| 15 | `vulnerability_25` | **S** | enemy_hit_25 / max(defense + reinforce_25, 1), clip |
| 16 | `net_defense_score` | **S** | (my_ships - enemy_threat) / max(my_ships, 1), clip |
| 17 | `second_front_risk` | **S** | clip/scale |
| 18 | `enemy_hit_power_25` | **S** | / 500, clip |
| 19 | `my_reinforce_power_25` | **S** | / 500, clip |

### 5.3 Expansion/opportunity features

| Idx | Feature | Priority | Normalization |
|----:|---------|:--------:|---------------|
| 20 | `attackable_value` (enemy + neutral prod we can take) | **S** | / V3_MAX_TOTAL_PROD |
| 21 | `safe_expansion_value` (value without overexposure) | **S** | / V3_MAX_TOTAL_PROD |
| 22 | `avg_eta_from_me` | **A** | / 100, 2x-1 |
| 23 | `avg_eta_from_nearest_opponent` | **S** | / 100, 2x-1 |
| 24 | `my_eta_advantage` | **S** | / 50, clip [-1,1] |
| 25 | `sun_obstructed_path_fraction` | **B** | [0,1] -> 2x-1 |

### 5.4 Embedding augmentation

```
quadrant_token = quadrant_proj(26 -> d_model)
               + token_type_embedding[quadrant=2]
               + quadrant_embedding[home=0, cw=1, ccw=2, diag=3]
```

---

## 6. BoardSpec block (Fb = ~22)

1 token computed once per episode at reset.

### 6.1 Cluster identity

Three classification axes, 4 clusters each:

| Axis | Cluster 0 | Cluster 1 | Cluster 2 | Cluster 3 |
|------|-----------|-----------|-----------|-----------|
| **Economy** | fortified_medium | rich_compact | wide_efficient | starved_hightax |
| **Orbit** | slow_orbit_heavy | fast_static_leaning | fast_orbit_heavy | slow_static_dominant |
| **Spatial** | remote_constrained | wide_open_expansion | compact_contested | isolated_sparse_start |

Cluster assignment: KMeans nearest-centroid on standardized board features. Centroids are hardcoded in Rust from the trained model (`board_analysis/orbit_cluster_model_1m.joblib`).

### 6.2 Features

| Idx | Feature | Priority | Normalization |
|----:|---------|:--------:|---------------|
| 0 | `economy_cluster_id` | **S** | / 3, 2x-1 |
| 1 | `orbit_cluster_id` | **S** | / 3, 2x-1 |
| 2 | `spatial_cluster_id` | **S** | / 3, 2x-1 |
| 3-6 | `economy_distance_to_4_centers` | **A** | log1p(d)/log1p(clip), 2x-1 |
| 7-10 | `orbit_distance_to_4_centers` | **A** | log1p(d)/log1p(clip), 2x-1 |
| 11-14 | `spatial_distance_to_4_centers` | **A** | log1p(d)/log1p(clip), 2x-1 |
| 15 | `neutral_prod_ship_ratio` | **S** | clip/scale |
| 16 | `near8_value` | **S** | / scale |
| 17 | `accessible_neutral_count` | **S** | / 20 |
| 18 | `sun_blocked_frac` | **A** | 2x-1 |
| 19 | `rotating_frac` | **A** | 2x-1 |
| 20 | `home_enemy_dist` | **A** | / board_diag |
| 21 | `prod_gini` | **B** | 2x-1 |

### 6.3 Embedding augmentation

```
board_token = board_proj(22 -> d_model)
            + economy_cluster_embedding[0..3]
            + orbit_cluster_embedding[0..3]
            + spatial_cluster_embedding[0..3]
            + token_type_embedding[board=3]
```

---

## 7. Expansion-candidate block (Fe = ~14)

K=8 candidate tokens. Candidates are non-mine planets ranked by expansion score.

### 7.1 Candidate ranking

```
candidate_score = production / (capture_cost + eta_penalty + risk_penalty + sun_penalty)

capture_cost  = target.ships + target.prod * eta
eta_penalty   = eta * eta_weight
risk_penalty  = source_vulnerability_after_launch * risk_weight
sun_penalty   = path_crosses_sun ? penalty : 0
```

### 7.2 Features

| Idx | Feature | Priority | Normalization |
|----:|---------|:--------:|---------------|
| 0 | `active` | **S** | -1 pad, +1 real |
| 1 | `target_slot_index` | **S** | / 88, 2x-1 |
| 2 | `best_source_slot_index` | **S** | / 44, 2x-1 |
| 3 | `target_production` | **S** | / 5 |
| 4 | `target_ships` | **S** | / 200, clip |
| 5 | `future_capture_cost` | **S** | / 500, clip |
| 6 | `eta_from_best_source` | **S** | / 100, 2x-1 |
| 7 | `nearest_opponent_eta` | **S** | / 100, 2x-1 |
| 8 | `my_eta_advantage` | **S** | / 50, clip [-1,1] |
| 9 | `safe_send_fraction` | **S** | 2x-1 |
| 10 | `source_vulnerability_after_launch` | **S** | clip/scale |
| 11 | `quadrant_id` | **A** | / 3, 2x-1 |
| 12 | `path_crosses_sun` | **A** | -1/+1 |
| 13 | `roi_score` | **A** | clip/scale |

### 7.3 Embedding augmentation

```
expansion_token = expansion_proj(14 -> d_model)
                + token_type_embedding[expansion=4]
```

---

## 8. Global features (V3_GLOBAL_FEATS = ~30)

Globals are projected into the CLS token: `cls = cls_bias + globals_proj(30 -> d_model)`.

### 8.1 Time/phase

| Idx | Feature | Notes |
|----:|---------|-------|
| 0 | elapsed / episode_length | |
| 1 | remaining / episode_length | |
| 2 | steps_until_next_comet / episode_length | |

### 8.2 Board structure

| Idx | Feature | Notes |
|----:|---------|-------|
| 3 | angular_velocity / 0.05 | |
| 4 | num_agents / 4 | |
| 5 | alive_players / 4 | |
| 6 | total_planet_count / 44 | |
| 7 | total_production / 204 | |
| 8 | avg_production_per_planet / 5 | |
| 9 | planet_count_to_production_ratio | |

### 8.3 My strength (controlled, not physical)

| Idx | Feature | Notes |
|----:|---------|-------|
| 10 | my_controlled_ship_share | **S** |
| 11 | my_owned_prod_share | **S** |
| 12 | my_board_prod_share | **S** |
| 13 | my_fleet_ship_share | **A** |
| 14 | my_planet_count / 44 | |
| 15 | log_my_controlled_ships | ln(1+s)/ln(1000) |
| 16 | log_enemy_controlled_ships | ln(1+s)/ln(1000) |

### 8.4 My centroid

| Idx | Feature | Notes |
|----:|---------|-------|
| 17-18 | centroid x, y | learner frame |
| 19 | centroid_radius / half_board | |

### 8.5 Pressure/threat

| Idx | Feature | Notes |
|----:|---------|-------|
| 20 | active_launch_pressure | ln(1+fleet_count)/8 |
| 21 | my_vulnerability_score | **S** — enemy_hit_25 / max(defense+reinforce_25, 1) |
| 22 | neutral_ship_mass_share | **A** |
| 23 | neutral_prod_share | **A** |

### 8.6 Ship margin

| Idx | Feature | Notes |
|----:|---------|-------|
| 24 | signed_ship_margin vs strongest | |
| 25 | my_ships / leader_ships | |

### 8.7 Production dynamics

| Idx | Feature | Notes |
|----:|---------|-------|
| 26 | production_change_vs_start / 5 | |
| 27 | enemy_planet_count / 44 | |

### 8.8 Reserved / future

| Idx | Feature | Notes |
|----:|---------|-------|
| 28 | reserved_0 | 0 — temporal block placeholder |
| 29 | reserved_1 | 0 — temporal block placeholder |

---

## 9. Action space

### 9.1 Structure

```
MultiDiscrete([3, 88, 5] x 44) = 44 source slots x 3 channels

Channel 0: launch_mode    [0, 1, 2]    3-way categorical
Channel 1: target_index   [0, 87]      unified mine+enemy target table (unchanged from v2)
Channel 2: ship_bucket    [0, 4]       5-way categorical (meaning depends on launch_mode)
```

Flattened action vector: 44 x 3 = **132 scalar dimensions** (same flat size as v2, but different semantics).

Action logits per source slot: **3 + 88 + 5 = 96** (v2 was 2 + 88 + 4 = 94).

### 9.2 Launch modes

| Value | Mode | Meaning |
|------:|------|---------|
| 0 | no-op | Do nothing from this source |
| 1 | target-mode | Send ships calibrated to the target's capture cost |
| 2 | source-mode | Send a fixed percentage of the source planet's ships |

### 9.3 Ship buckets by mode

#### Source-mode (launch_mode = 2)

| Bucket | Percentage | Ships sent |
|-------:|-----------:|------------|
| 0 | 10% | floor(source.ships * 0.10) |
| 1 | 25% | floor(source.ships * 0.25) |
| 2 | 50% | floor(source.ships * 0.50) |
| 3 | 75% | floor(source.ships * 0.75) |
| 4 | 100% | source.ships |

#### Target-mode (launch_mode = 1)

| Bucket | Multiplier | Ships sent |
|-------:|-----------:|------------|
| 0 | 33% | floor(tgt_cost * 0.33) |
| 1 | 60% | floor(tgt_cost * 0.60) |
| 2 | tgt (100%) | tgt_cost |
| 3 | 150% | floor(tgt_cost * 1.50) |
| 4 | 200% | floor(tgt_cost * 2.00) |

Where `tgt_cost` (minimum ships to capture) is:

```
For neutral targets:
  tgt_cost = target.ships + 1

For enemy-owned targets:
  eta = distance(source, target) / SHIP_SPEED
  tgt_cost = target.ships + target.prod * eta + min(target.prod, 2)
```

**Clamping**: ships sent is always clamped to `[0, source.ships]`. If tgt_cost exceeds source ships, the action sends all available ships (best-effort).

### 9.4 Target table

Unchanged from v2:
```
Index 0..43  = mine planet slots (same ordering as mine observation block)
Index 44..87 = enemy/non-mine planet slots (same ordering as enemy observation block)
```

Self-targeting (source == target) is invalid and penalized.

### 9.5 Action masking

```
source_mask[i]   = active[i] > 0 AND planet_is_mine[i] AND has_legal_target[i]
target_mask[i,j] = target_slot_occupied[j] AND j != i (no self-target)
```

Launch mode masking: all 3 modes are always available when source is valid.
Ship bucket masking: all 5 buckets are always available.

### 9.6 Invalid action penalty

Same as v2: `INVALID_PENALTY = 0.001` per invalid action (launch from pad slot, target pad slot, self-target, etc.).

---

## 10. Transformer architecture

### 10.1 Token construction

```python
# 1. Project each block through its type-specific linear layer
mine_tokens    = planet_proj(mine_feats)    + side_embed[0] + token_type_embed[0]    # (B, 44, d)
enemy_tokens   = planet_proj(enemy_feats)   + side_embed[1] + token_type_embed[0]    # (B, 44, d)
player_tokens  = player_proj(player_feats)  + token_type_embed[1]                     # (B, 4, d)
quadrant_tokens= quadrant_proj(quad_feats)  + quadrant_embed + token_type_embed[2]   # (B, 4, d)
board_token    = board_proj(board_feats)    + cluster_embeds + token_type_embed[3]    # (B, 1, d)
expansion_toks = expansion_proj(exp_feats)  + token_type_embed[4]                     # (B, 8, d)
cls_token      = cls_bias + globals_proj(globals)                                     # (B, 1, d)

# 2. Add owner_relation_embedding to planet tokens (from feature idx 44)
mine_tokens    += owner_relation_embed[owner_relation_ids_mine]
enemy_tokens   += owner_relation_embed[owner_relation_ids_enemy]

# 3. Concatenate all tokens
tokens = [cls, mine, enemy, players, quadrants, board, expansion]  # (B, 106, d)

# 4. Build padding mask
pad = (active_flags <= 0)  # for planets and expansion candidates; others never masked
```

### 10.2 Transformer encoder

```python
TransformerEncoder(
    d_model=64,   # or tunable
    nhead=4,
    num_layers=3,  # increased from v2's 2 due to more token types
    dim_feedforward=256,
    dropout=0.0,
    batch_first=True,
    norm_first=True,
)
```

### 10.3 Output split

```python
cls_out     = encoded[:, 0, :]                    # (B, d)        -> critic
planet_out  = encoded[:, 1:89, :]                 # (B, 88, d)    -> actor (mine + enemy tokens)
# Remaining tokens (player/quadrant/board/expansion) contribute via attention
```

Actor input: `planet_out.reshape(B, 88*d)` — all 88 planet tokens flattened.
Critic input: `cls_out` — CLS token.

### 10.4 Action head

```python
class _PerPlanetActionNetV3:
    launch_net:   Linear(d, d) -> ReLU -> Linear(d, 3)    # 3-way launch mode
    ship_pct_net: Linear(d, d) -> ReLU -> Linear(d, 5)    # 5-way ship bucket
    q_proj:       Linear(d, d)                              # target attention query
    k_proj:       Linear(d, d)                              # target attention key

    def forward(x):  # x = (B, 88*d) flattened planet tokens
        tokens = x.reshape(B, 88, d)
        mine = tokens[:, :44, :]

        launch_logits = launch_net(mine)           # (B, 44, 3)
        ship_logits   = ship_pct_net(mine)         # (B, 44, 5)
        q = q_proj(mine)                            # (B, 44, d)
        k = k_proj(tokens)                          # (B, 88, d)
        target_logits = q @ k^T / sqrt(d)          # (B, 44, 88)

        return cat([launch, target, ship], dim=2).flatten()  # (B, 44*96)
```

---

## 11. Cross-version compatibility

### 11.1 V2 checkpoints remain valid

V2 code is never modified. V2 checkpoints load with `OrbitWarsTransformerPolicy` (the original v2 class). V3 checkpoints load with `OrbitWarsTransformerPolicyV3`.

### 11.2 V2-as-V3-opponent bridge

When a v2 model acts as opponent inside a v3 training loop:
1. The v3 Rust env produces v2-shaped obs for opponent seats (reuses the existing v2 obs writer)
2. The v2 policy produces v2 actions `[launch(0/1), target(0-87), bucket(0-3)]`
3. Bridge maps to v3: `v2_launch=0 → v3_launch=0; v2_launch=1 → v3_launch=2 (source-mode); v2_bucket 0-3 → v3_bucket 1-4`

### 11.3 Checkpoint directory separation

```
checkpoints/
  v2/         # all v2 checkpoints (existing)
  v3/         # all v3 checkpoints (new)
```

---

## 12. Rust rule agents

Rule agents operate at the `OrbitEnv` level with full game state access. They are NOT constrained by the NN action space.

### 12.1 Interface

```rust
pub trait RuleAgent: Send + Sync {
    fn act(&self, env: &OrbitEnv, player_id: i32, caches: &StepCaches) -> Vec<(usize, f64, f64)>;
    // Returns: Vec<(source_planet_id, angle_radians, num_ships_exact)>
}
```

### 12.2 Agents

| Agent | Port of | Strategy |
|-------|---------|----------|
| `bleed_basic` | bleed_001.py | Safety-first with scored candidates |
| `bleed_advanced` | bleed_03h.py | Full tactical agent with comet, staging, hammer |
| `greedy_expand` | new | Greedy nearest-neutral expansion |
| `pressure` | new | Maximum-aggression attacker |

### 12.3 Usage in training

```python
# V3 training with Rust rule opponents
opponent = RustRuleOpponent("bleed_advanced")
env = RustOrbitWarsVecEnvV3(num_envs=64, opponent_fn=opponent)
```

The Rust engine calls the rule agent directly in the step loop — no Python round-trip for opponent actions.

---

## 13. Normalization reference

| Type | Rule |
|------|------|
| Boolean | false → -1, true → +1 |
| Ratio [0,1] | 2 * clip(x, 0, 1) - 1 |
| Signed ratio | clip(x / scale, -1, 1) |
| Count | clip(x / max_count, 0, 1) * 2 - 1 |
| Rank (0-3) | rank / 3 → 2x-1 |
| Log scale | ln(1 + x) / ln(1 + clip_max) → 2x-1 |
| Cluster distance | 2 * clip(log1p(d) / log1p(d_clip), 0, 1) - 1 |
| Cluster ID | id / (num_clusters - 1) → 2x-1 |

All observation values land in **[-1, 1]**.
