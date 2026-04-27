# Orbit Wars — Engine Sync, Intercept Fix, Seat Symmetry, Obs Upgrade, Sun-Crossing

## Context

Three forces are converging on the codebase:

1. **Tournament directors shipped an updated reference interpreter** ([python_version/updated_source_code.py](python_version/updated_source_code.py), [UPDATES.md](python_version/UPDATES.md), [updated_source_code_json.json](python_version/updated_source_code_json.json), [updated_soure_code_tests.py](python_version/updated_soure_code_tests.py)). Our Rust engine drifts in two places: the `MAX_FLEETS=200` launch cap is still enforced ([src/env.rs:352](src/env.rs:352)) where upstream removed it, and Phase 0 planet generation places one diagonal orbiting group only ([src/gen.rs](src/gen.rs)) where upstream guarantees **two** y=x diagonal groups (one static, one orbiting) before the random Phase-1 statics. Other rules (reward ±1, comet buffer, ship-launch logic) already match.

2. **A real shooting bug is biasing intercept aiming.** The engine step order is fleet-movement → planet-rotation ([src/env.rs:401](src/env.rs:401), [src/env.rs:468](src/env.rs:468)). So during a fleet's K-th post-launch movement, planets are at rotation count K−1, not K. But [`compile_nn_action_row_with_caches`](src/env.rs:1549) calls `predict_target_pos(tgt, t)` with `t` being the fleet movement step ([src/env.rs:1677](src/env.rs:1677), [src/env.rs:1757](src/env.rs:1757)) — one full rotation tick ahead of where the planet actually is at impact. The colleague's `t − 1` patch is correct.

3. **Seat asymmetry is real and exploitable.** The board generator uses D2 reflection symmetry (across both axes through CENTER), not C4 rotational symmetry. The current obs canonicalization applies pure rotations ([src/env.rs:1079-1089](src/env.rs:1079-1089)), so seats {0,3} share a canonicalized view (180° IS in D2) but seats {1,2} cannot be unified with {0,3} by rotation alone. That matches the user's observation that the trained model behaves identically in seats {0,3} and identically in seats {1,2}, but differently between the two pairs. The fix is to use the proper D2 element per seat (reflections for seats 1 and 2) and flip the sign of `angular_velocity` for the reflected seats so orbit direction stays canonical.

The combination of these — plus the user's obs-space wishlist (cover comets, drop the saturating fleet feature, add target-attractiveness/prod-ratio features, widen NEAR/MID radii) and a sun-crossing avoidance feature — is the scope.

**Hard non-functional constraint:** speed performance must not regress. Every new per-step computation lives in `StepCaches` (computed once per env-step, reused across all four agent obs writes); no new inner loops over fleets or planets in hot paths.

---

## Workstreams overview

| # | Stream | Files | Schema-change? |
|---|---|---|---|
| W1 | Engine sync to upstream | [src/gen.rs](src/gen.rs), [src/env.rs](src/env.rs), [python_version/orbit_wars.py](python_version/orbit_wars.py), [python_version/orbit_wars.json](python_version/orbit_wars.json) | No |
| W2 | Intercept off-by-one fix | [src/env.rs:1677](src/env.rs:1677), [src/env.rs:1757](src/env.rs:1757) | No |
| W3 | Seat symmetry (D2 canonicalization) | [src/env.rs:1079-1276](src/env.rs:1079) | No |
| W4 | Obs-space upgrade (full bump) | [src/env.rs:19-39](src/env.rs:19), [src/env.rs:1031-1346](src/env.rs:1031), action mask | **Yes** |
| W5 | Sun-crossing filter + obs feature | [src/env.rs](src/env.rs) compile_nn_action_row + planet writer | Yes (one feat) |
| W6 | Tests (regression + new) | [tests/](tests/), [test_intercept.py](test_intercept.py) | — |
| W7 | Submission + training pipeline | [submissions/](submissions/), [python_version/train_self_play_aut.py](python_version/train_self_play_aut.py) | Follow-on |

User decisions locked in: **Full obs bump** (MAX_PLANETS 40→44, PLANET_FEATS 30→33, GLOBAL_FEATS 20→25, OBS_DIM 2420→2929), **D2 canonicalization**, **Filter + obs feature** for sun-crossing.

---

## Phase ordering (sequenced for safety)

```
P1  Engine sync + regression tests (W1, W6 partial)
P2  Intercept fix (W2)                       ← validates on existing shape
P3  Obs schema bump (W4)                     ← schema-breaking, atomic
P4  Seat symmetry (W3)                       ← layered onto new schema
P5  Sun-crossing (W5)
P6  Submission + training pipeline (W7)
```

Each phase is independently committable and produces a working `cargo build` + `pytest`.

---

## P1 — Engine sync to upstream (W1, W6 partial)

### 1.1 Replace canonical Python files

- Overwrite [python_version/orbit_wars.py](python_version/orbit_wars.py) with the contents of [python_version/updated_source_code.py](python_version/updated_source_code.py).
- Overwrite [python_version/orbit_wars.json](python_version/orbit_wars.json) with [python_version/updated_source_code_json.json](python_version/updated_source_code_json.json) (adds optional `seed` config field).

These two files exist for reference / cross-validation; the live training path uses Rust.

### 1.2 Remove the MAX_FLEETS launch cap

[src/env.rs:352](src/env.rs:352): delete the `if self.fleets.len() >= MAX_FLEETS { continue; }` early-out inside `apply_action`. Keep the `MAX_FLEETS` constant — it remains the symbolic cap used for the `active_launches` global feature normalization (which is being replaced in P3 with log-norm anyway).

### 1.3 Rewrite Phase 0 planet generation in `gen.rs`

Currently [src/gen.rs](src/gen.rs) does Phase 0 (3 random statics) → Phase 1.5 (1 diagonal orbiting). Upstream order is:

- **Phase 0a**: place exactly ONE static y=x diagonal group (4 sym planets) via `_place_diagonal_group(rng, …, orbital_range = (max(LIMIT − r, (r+5)·√2), (BOARD_SIZE − CENTER − r)·√2))` ([updated_source_code.py:104-115](python_version/updated_source_code.py:104)).
- **Phase 0b**: place exactly ONE orbiting y=x diagonal group via `_place_diagonal_group(rng, …, orbital_range = (SUN_RADIUS + r + 10, ROTATION_RADIUS_LIMIT − r))` ([updated_source_code.py:117-125](python_version/updated_source_code.py:117)).
- **Phase 1**: 2 (not 3) random static groups (current Phase 0 logic, with `MIN_STATIC_GROUPS = 2`).
- **Phase 2**: random fill (current Phase 2, unchanged) — the `has_orbiting` invariant becomes redundant since Phase 0b guarantees it; keep it as a defense-in-depth check.

Implementation: introduce a single helper `place_diagonal_group(rng, planets, id_counter, orbital_range_fn) -> Option<Vec<Planet>>` mirroring the upstream Python helper. Reuse it for both 0a and 0b.

Validation seed-stability: existing Rust tests in [tests/test_planet_generation.py](tests/test_planet_generation.py) use 32 seeds for symmetry/ownership invariants; those invariants survive the reorder. Boards under fixed seeds will be different — that's expected and tracked under W6.

### 1.4 Comet generation parity

[src/gen.rs](src/gen.rs)'s `generate_comet_paths` already uses `COMET_RADIUS + 0.5` static buffer and game-step-aligned orbital position — verify the ordering matches `updated_source_code.py:244-381`. Diff and fix any drift; this is the kind of subtle change that breaks parity tests.

### 1.5 Heuristic agents

Upstream's `random_agent`/`starter_agent` use `ships = p.ships // 2; if ships >= 20: …` — equivalent to threshold ≥40 ships, send half ([updated_source_code.py:818-852](python_version/updated_source_code.py:818)). The Python rule-agents in [python_version/train_self_play_aut.py:859-1573](python_version/train_self_play_aut.py:859) already use threshold 40 — verify and align.

### 1.6 Regression tests from upstream

Port [python_version/updated_soure_code_tests.py](python_version/updated_soure_code_tests.py) (25 tests) to `tests/test_upstream_regression.py`. Adapt imports:

```python
from python_version.orbit_wars import (
    interpreter, generate_planets, distance, CENTER, ROTATION_RADIUS_LIMIT,
)
```

These tests run against the now-updated `python_version/orbit_wars.py` (a pure-Python interpreter), not against Rust. They lock in upstream behavior and will catch drift in our local copy.

### 1.7 Validation checkpoint

```
cargo build --release
pytest tests/test_upstream_regression.py        # 25/25 pass
pytest tests/test_planet_generation.py          # existing invariants still pass
pytest tests/test_comet_paths.py                # existing
pytest tests/test_dynamics.py                   # parity vs Python interpreter still passes
```

---

## P2 — Intercept off-by-one fix (W2)

### 2.1 The patch

In [src/env.rs](src/env.rs), `compile_nn_action_row_with_caches`:

- Line 1677, inside the `f_at` closure:
  ```rust
  let (px, py) = self.predict_target_pos(tgt, (t - 1.0).max(0.0));
  ```
- Line 1757, after bisection:
  ```rust
  self.predict_target_pos(tgt, (intercept_t - 1.0).max(0.0))
  ```

### 2.2 Don't touch the inbound cache

[src/env.rs:886](src/env.rs:886) builds `planet_pos[t] = predict_target_pos(p, t)` for `t ∈ [0, INBOUND_HORIZON)`. The fleet-trajectory loop ([src/env.rs:927](src/env.rs:927)) reads slot `t-1` (where `t` is the fleet step, 1..=H). So slot `t=0` is read as the planet position when the fleet is on its 1st movement step — which corresponds to rotation count 0 (planets haven't rotated this step yet). That's already consistent with `predict_target_pos(p, 0) = p.current_position`. **No change to the inbound cache.**

The bug is specifically inside `compile_nn_action_row_with_caches` because there `t` is interpreted as the fleet movement count, and we want the planet's position at the moment the fleet executes that movement (which is one rotation behind).

### 2.3 Validation

Extend [test_intercept.py](test_intercept.py) with a deterministic orbiting-target case:

- `debug_set_state` with one mine planet at (15, 50), one orbiting planet at radius 25 from CENTER (so `r + radius < ROTATION_RADIUS_LIMIT`), `angular_velocity = 0.04`.
- Force a launch: `compile_nn_action_row_with_caches` with `nn_row` selecting that target and 100% ships.
- Step the env until the spawned fleet is consumed; assert it lands on the orbiting planet (not a near-miss).
- Repeat for `ω ∈ {0.025, 0.05}` and `r ∈ {15, 25, 40}`.

This test would fail on the pre-patch code for moderately fast orbiters (the regime the user reported).

### 2.4 Speed footprint

Zero. We add a `(t - 1.0).max(0.0)` per call to `predict_target_pos`; that's an `fmax` and `fsub`, indistinguishable from noise in the trig-heavy hot path.

---

## P3 — Obs schema bump (W4)

The user-confirmed full bump: **MAX_PLANETS 40→44, PLANET_FEATS 30→33, GLOBAL_FEATS 20→25, OBS_DIM 2420→2929, NEAR_RADIUS 7→10, MID_RADIUS 15→25.** This is schema-breaking — invalidates existing checkpoints, requires from-scratch retrain in P6.

### 3.1 Constants ([src/env.rs:19-39](src/env.rs:19))

```rust
pub const MAX_PLANETS: usize = 44;          // 40 base + up to 4 simultaneous comets
pub const MAX_FLEETS: usize = 200;          // kept symbolic; cap removed in P1
pub const PLANET_FEATS: usize = 33;         // +3 new features
pub const GLOBAL_FEATS: usize = 25;         // +5 new features
pub const TARGET_INDEX_DIM: usize = 88;     // 2 * MAX_PLANETS
pub const MY_PLANET_BLOCK: usize = 1452;    // 44 * 33
pub const ENEMY_PLANET_BLOCK: usize = 1452;
pub const OBS_DIM: usize = 2929;            // 2*1452 + 25
pub const ACTION_DIM: usize = 132;          // 44 * 3
pub const NEAR_RADIUS: f64 = 10.0;
pub const MID_RADIUS: f64 = 25.0;
pub const MAX_TOTAL_PROD: f64 = 204.0;      // 5 * 40 + 4 (comets always prod=1)
```

The `MAX_PLANETS <= 64` invariant is preserved (44 ≤ 64), so the `u64` bitmask in [src/env.rs:902-907](src/env.rs:902) `seen` mask in inbound caching keeps working.

### 3.2 Three new per-planet features (idx 30, 31, 32)

After the existing block 0..29 ([src/env.rs:1193-1275](src/env.rs:1193)):

- **idx 30 — `delta_prod_vs_avg`**: `b_norm(((p.production - mean_prod) / 5.0).clamp(-1.0, 1.0))`. `mean_prod` is computed once per step in `StepCaches` (see 3.4).

- **idx 31 — `target_attractiveness`** (encodes "how easy/worthwhile is this target"):
  - if `p.owner < 0` (neutral): `score = (p.ships / max(p.production, 1.0)) / 50.0` — fewer ships per prod = easier capture per future yield.
  - else (mine or enemy): `eta = dist(my_centroid, p) / SHIP_SPEED` (use existing `cx, cy`); `score = (p.ships + p.production * eta.min(200.0)) / 500.0`. We use `min(eta, 200)` per the user's spec; 500 normalizer absorbs the worst case `1000 + 5·200 = 2000` then clipped.
  - Result: `b_norm(score.clamp(0.0, 1.0))`.

- **idx 32 — `across_sun_from_nearest_own`**: 1 if the straight line from the nearest mine planet to `p` passes within `SUN_RADIUS` of CENTER. Reuses the existing `point_segment_dist_sq` helper (same math the engine uses for fleet-vs-sun collision at [src/env.rs:443-448](src/env.rs:443)). Nearest-own lookup goes through a per-planet cache — see 3.4.

### 3.3 Five new global features (idx 20..24)

Appended after current g+0..g+19 ([src/env.rs:1283-1346](src/env.rs:1283)):

- **g+20** `total_planet_count / MAX_PLANETS`
- **g+21** `total_prod_all_planets / MAX_TOTAL_PROD`
- **g+22** `prod_per_planet / 5.0` (clamped)
- **g+23** `(total_planets / total_prod) / 1.0` clamped (fewer prod-per-planet = richness signal)
- **g+24** `(prod_per_planet_now − prod_per_planet_initial) / 5.0` (signed) — captures whether the board is getting richer (we're winning prod-3+ planets) or poorer (losing them). Requires storing `prod_per_planet_initial` on `Engine` at reset.

Replace **g+17** (`active_launches / MAX_FLEETS`, currently saturating with the cap removed):
```rust
out[g + 17] = b_norm((((1.0 + self.fleets.len() as f32).ln() / 8.0)).clamp(0.0, 1.0));
// 8.0 ≈ ln(2980), comfortable headroom for >2k fleets
```

### 3.4 StepCaches additions (hot-path discipline)

[src/env.rs:55-99](src/env.rs:55) defines `StepCaches`. The new computations all go here so they happen once per step and are reused across all four agents' obs writes. Add fields:

```rust
pub struct StepCaches {
    // ... existing ...
    pub mean_prod: f64,
    pub total_planet_count: u32,
    pub total_prod_all: f64,
    /// `nearest_mine[planet_idx][p_idx]` = index in self.planets of the
    /// nearest mine planet to `planet_idx` for player p_idx, or usize::MAX
    /// if player has no mine planets. Computed once per step.
    pub nearest_mine: Vec<[usize; 4]>,
}
```

`mean_prod` is a single division at end of the existing aggregate scan. `total_planet_count` and `total_prod_all` are already implicit in the existing scan.

`nearest_mine` is the only new cost: O(P × P) over ≤44 planets, ~2k cheap squared-distance comparisons per step — negligible vs. the existing inbound trajectory cache. Built inline in `compute_step_caches` after `caches.mine` is populated, reusing the per-player partition. Per-planet, per-player loop is a tight `min` over `caches.mine[p_idx]`.

`prod_per_planet_initial` is a single `f64` on the `Engine` struct, set in `reset()` to `(sum p.production for p in initial_planets) / max(1, len(initial_planets))` and read in the obs writer.

### 3.5 Density rescaling

[src/env.rs:1258-1259](src/env.rs:1258): with `NEAR_RADIUS=10` and `MID_RADIUS=25`, the area scales ~2× and ~3× respectively. Update normalizers:

```rust
out[base + 24] = b_norm(((caches.n_near[planet_idx] as f32) / 15.0).min(1.0));   // was /8
out[base + 25] = b_norm(((caches.n_mid[planet_idx] as f32) / 50.0).min(1.0));    // was /16
```

### 3.6 Action mask shape

[src/env.rs](src/env.rs) `write_action_mask` and the action-mask infra in [python_version/orbit_env.py:157-222](python_version/orbit_env.py:157) loop over `MAX_PLANETS` and `TARGET_INDEX_DIM` from constants — autoscale to 44/88. Confirm by inspection.

### 3.7 Python policy ([python_version/orbit_env.py:554-782](python_version/orbit_env.py:554) and [train_self_play_aut.py:50+](python_version/train_self_play_aut.py:50))

The transformer extractor and per-planet action net derive shapes from `orbit_wars_rs.MAX_PLANETS / TARGET_INDEX_DIM / PLANET_FEATS / GLOBAL_FEATS` — they autoscale. The actor's per-planet head emits `LAUNCH_CHOICES + TARGET_INDEX_DIM + SHIP_BUCKETS = 2 + 88 + 4 = 94` (was 86). No code edit if the shape comes from constants; verify by reading both class definitions and bumping any literal.

The `OPTIMIZING.md` notes show this layer-fusion is sensitive — confirm the per-planet attention `(B, 44, 88)` still fits the same kernel paths.

### 3.8 Speed footprint

- `mean_prod`: one extra division per step (negligible).
- `nearest_mine`: O(P²) once per step. P ≤ 44 → ~2k float ops. Inbound cache is O(F·H·P) where F can be hundreds and H=120 — that's the dominant cost; new term is < 1%.
- `target_attractiveness` is O(1) per planet write, all data already in registers.
- `across_sun_from_nearest_own` is one `point_segment_dist_sq` per planet write — a handful of multiplications.
- New globals: trivial scalar arithmetic on already-aggregated values.

Net obs-writer cost increase: dominated by the +10% from the new feature count itself, ~5–10%. The inbound cache (the actual hot loop) is unchanged.

### 3.9 Validation

- `tests/test_obs_schema.py`: assert `OBS_DIM == 2929`, `MAX_PLANETS == 44`, `PLANET_FEATS == 33`, `GLOBAL_FEATS == 25`, mask shape `(44,)`, target-mask shape `(44, 88)`.
- Update [tests/test_phase_b_obs.py](tests/test_phase_b_obs.py): expected dims, planet-block reshape `(44, 33)`.
- Update [tests/test_phase_a_pointer.py](tests/test_phase_a_pointer.py), [tests/test_pointer_masks.py](tests/test_pointer_masks.py), [tests/test_native_arena.py](tests/test_native_arena.py) for any hardcoded 40/80/2420.
- `cargo bench` (or the `bench_wrapper.py` smoke) to confirm step-rate ≥ 95% of pre-P3.

---

## P4 — Seat symmetry: D2 canonicalization (W3)

After P3 the obs is at the new shape; we now replace the broken rotation-based canonicalization.

### 4.1 The transform

Replace [src/env.rs:1079-1089](src/env.rs:1079) (the `rot_sin/rot_cos` block) with three small inline closures hoisted to the top of `write_normalized_observation_with_caches`:

```rust
// D2 transform: maps each seat's home corner to player 0's canonical Q1.
// 4-player layout: seat 0=Q1, seat 1=Q2, seat 2=Q4, seat 3=Q3.
//   seat 0: identity
//   seat 1: reflect across x=CENTER (vertical axis)  — orientation flipped
//   seat 2: reflect across y=CENTER (horizontal axis) — orientation flipped
//   seat 3: 180° rotation                              — orientation preserved
// 2-player layout: seats 0=Q1, 1=Q3 → 180° between them.
let (sx, sy, ox, oy, omega_sign): (f64, f64, f64, f64, f64) = if is_2p {
    if p_idx == 0 { (1.0, 1.0, 0.0, 0.0,  1.0) }
    else          { (-1.0, -1.0, BOARD_SIZE, BOARD_SIZE,  1.0) }
} else {
    match p_idx {
        0 => ( 1.0,  1.0, 0.0,        0.0,         1.0),
        1 => (-1.0,  1.0, BOARD_SIZE, 0.0,        -1.0),
        2 => ( 1.0, -1.0, 0.0,        BOARD_SIZE, -1.0),
        3 => (-1.0, -1.0, BOARD_SIZE, BOARD_SIZE,  1.0),
        _ => ( 1.0,  1.0, 0.0,        0.0,         1.0),
    }
};
// Affine transforms applied per spatial value:
//   x' = ox + sx * x       (reflection-or-identity in each axis)
//   y' = oy + sy * y
//   vx', vy' = sx * vx, sy * vy   (vectors don't get the offset)
//   ω' = omega_sign * ω
```

These five scalars are loop-invariant; the inner per-planet loop applies a multiply + add for x/y and a multiply for velocity. **Strictly cheaper than the original rotation** (which used four multiplies for `dx*rot_cos − dy*rot_sin` etc.) — the transform is now axis-aligned, two multiplies per pos instead of four.

### 4.2 Where to apply the transform

Inside `write_normalized_observation_with_caches` ([src/env.rs:1031-1346](src/env.rs:1031)):

| Site | Current | New |
|---|---|---|
| Per-planet pos (idx 7,8) | `rot_norm(rx, …)` from rotation | `rot_norm(ox + sx*p.x, …)` |
| Per-planet vel (idx 9,10) | rotated `p.vx, p.vy` | `sx*p.vx, sy*p.vy` |
| Per-planet centroid offset (idx 17,18) | rotated cdx,cdy | `sx*cdx, sy*cdy` |
| Per-planet `theta` (idx 28,29) | board-frame `dy.atan2(dx)` | apply transform to direction vector `(cos θ, sin θ) → (sx·cos θ, sy·sin θ)`, then read sin/cos out (one mul each, no atan2) |
| Global centroid (g+5,6) | rotated | affine |
| Global angular_velocity (g+1) | unchanged | multiply by `omega_sign` |

`across_sun` per-planet (idx 21) and `across_sun_from_nearest_own` (idx 32, new in P3) compare two world-frame points — invariant under D2. No transform needed.

### 4.3 Action compilation: NO change

[src/env.rs:1549](src/env.rs:1549) `compile_nn_action_row_with_caches` reads the policy's `target_logit ∈ [0, 88)` and resolves it via `caches.mine[p_idx]` / `caches.enemy[p_idx]` — both partitions are id-sorted regardless of seat, so slot `k` always means the same world-frame planet. The firing angle is computed from world-frame `src.x, src.y, tgt.x, tgt.y`. The policy outputs an INDEX, not an angle, so no inverse transform is needed — the reflection-canonicalized obs and the world-frame engine stay in sync via slot identity.

### 4.4 Validation

`tests/test_seat_symmetry.py`:

- For each `seed ∈ {0..9}` and each `seat ∈ {0,1,2,3}`:
  - Build a 4-player env with `seed`.
  - Run a deterministic `starter` policy at `seat`, noops at the other three seats.
  - Capture `final_score, won, episode_length`.
- Assert `final_score`, `won`, `episode_length` are bytewise identical across all 4 seats.
- 2-player variant: same assertion across seats {0, 1}.

This is the precise test the user described.

### 4.5 Speed footprint

Strictly faster than the previous rotation-based code (axis-aligned vs full 2D rotation). No new caches.

---

## P5 — Sun-crossing avoidance (W5)

Filter + obs feature, per the user's choice.

### 5.1 Obs feature

`across_sun_from_nearest_own` is already idx 32 from P3 (3.2 above). No additional work in P5.

### 5.2 Action filter in `compile_nn_action_row_with_caches`

Inside the action-compile hot path, after `(px, py)` and `angle` are computed at [src/env.rs:1759](src/env.rs:1759), before writing to `out_buf`:

```rust
// Sun-crossing guard: if the fleet's actual flight path from spawn to
// intercept passes within SUN_RADIUS of CENTER, drop the action silently
// (no `invalid` increment — user's choice: filter, do not penalize).
// Reuses the same point_segment_dist_sq the engine uses for fleet/sun
// collision (env.rs:443-448) — exact parity with engine kill condition.
let dirx = angle.cos();
let diry = angle.sin();
let spawn_x = src.x + dirx * (src.radius + 0.1);
let spawn_y = src.y + diry * (src.radius + 0.1);
let flight_steps = if bracket_hi < 0.0 { 1.0 } else { intercept_t.max(1.0) };
let end_x = spawn_x + dirx * speed * flight_steps;
let end_y = spawn_y + diry * speed * flight_steps;
let sun_d2 = point_segment_dist_sq(CENTER, CENTER, spawn_x, spawn_y, end_x, end_y);
if sun_d2 < SUN_RADIUS * SUN_RADIUS {
    continue;  // skip this slot; out_buf stays at its no-op sentinel
}
```

The `is_across` math the user drafted is equivalent to this for the action-filter purpose: if the straight-line path from src to target_at_intercept is within `SUN_RADIUS` of CENTER, the engine's collision check will destroy the fleet. We reuse the engine's exact predicate so filter behavior matches engine kill behavior — no false positives, no false negatives.

### 5.3 Validation

`tests/test_sun_crossing.py`:

- Place mine planet at (10, 50), enemy at (90, 50) — straight line crosses sun.
- Force-launch via `compile_nn_action_row_with_caches`. Assert: `out_buf` slot stays no-op, no fleet appears after `step()`, `invalid` counter unchanged.
- Negative test: mine at (10, 10), enemy at (90, 10) — line passes well clear of sun. Assert action proceeds, fleet appears.

### 5.4 Speed footprint

A handful of trig + multiplies + one `point_segment_dist_sq` per launch attempt. Bounded by `MAX_PLANETS = 44` per agent per step. Negligible.

---

## P6 — Submission packaging + training pipeline (W7)

### 6.1 Submission entry-point ([submissions/_main_template.py](submissions/_main_template.py), [submissions/package.py](submissions/package.py), [submissions/smoke_test.py](submissions/smoke_test.py))

Audit each for hardcoded shape literals (`2420`, `1200`, `40`, `80`). Replace with imports from `orbit_wars_rs`. The template is the live runtime on the tournament VM, so this matters.

`package.py` re-exports an ONNX model — input shape becomes `(B, 2929)`. Update any `--input-shape` or shape-assertion lines.

`smoke_test.py` runs a packaged tarball — update its dim assertion.

### 6.2 Python rule-agents ([python_version/train_self_play_aut.py:859-1573](python_version/train_self_play_aut.py:859))

These agents construct actions in the new `(MAX_PLANETS, 3)` shape — autoscale to 44. Audit for any `range(40)` / `np.zeros((40, 3))` literals and replace with `MAX_PLANETS`. Same for `TARGET_INDEX_DIM` literals.

### 6.3 VecEnv wrapper ([python_version/orbit_env.py](python_version/orbit_env.py))

Lines 60-96 pull constants from `orbit_wars_rs` — autoscale. Update inline comments (`# 40`, `# 80`, `# 2420`) to new values for documentation.

### 6.4 Retrain

After P1–P5 land + tests pass, run the full curriculum from scratch in [train_self_play_aut.py](python_version/train_self_play_aut.py). With D2 canonicalization, training as `LEARNER_IDX = 0` covers all four seats — no curriculum change needed for the seat-symmetry win.

### 6.5 Speed gate

Run `bench_wrapper.py` benchmarks before P1 and after P5; require step-rate ≥ 95% of pre-P1.

---

## Critical files (read/edit summary)

| File | Phase(s) | What changes |
|---|---|---|
| [src/env.rs](src/env.rs) | P1, P2, P3, P4, P5 | Constants, `step` (cap removal), intercept fix, obs writer, D2 transform, sun filter, StepCaches |
| [src/gen.rs](src/gen.rs) | P1 | Phase 0 reorder — two diagonal groups first |
| [src/lib.rs](src/lib.rs) | P3 | Constant re-export (auto if via `pub use`) |
| [python_version/orbit_wars.py](python_version/orbit_wars.py) | P1 | Replaced with upstream |
| [python_version/orbit_wars.json](python_version/orbit_wars.json) | P1 | Replaced with upstream |
| [python_version/orbit_env.py](python_version/orbit_env.py) | P3, P6 | Comment updates only (constants imported from Rust) |
| [python_version/train_self_play_aut.py](python_version/train_self_play_aut.py) | P3, P6 | Audit literals; rule-agents and policy auto-follow constants |
| [submissions/_main_template.py](submissions/_main_template.py) | P6 | Entry-point shape |
| [submissions/package.py](submissions/package.py) | P6 | ONNX export shape |
| [submissions/smoke_test.py](submissions/smoke_test.py) | P6 | Dim assertions |
| [test_intercept.py](test_intercept.py) | P2 | Add orbiting-target intercept test |
| [tests/test_upstream_regression.py](tests/test_upstream_regression.py) | P1 | NEW — 25 upstream tests |
| [tests/test_planet_generation.py](tests/test_planet_generation.py) | P1 | Update for two-diagonal-groups invariant |
| [tests/test_obs_schema.py](tests/test_obs_schema.py) | P3 | NEW — assert new dims |
| [tests/test_phase_b_obs.py](tests/test_phase_b_obs.py) | P3 | Update for new shapes |
| [tests/test_phase_a_pointer.py](tests/test_phase_a_pointer.py) | P3 | Update for new shapes |
| [tests/test_pointer_masks.py](tests/test_pointer_masks.py) | P3 | Update for new shapes |
| [tests/test_native_arena.py](tests/test_native_arena.py) | P3 | Update for new shapes |
| [tests/test_seat_symmetry.py](tests/test_seat_symmetry.py) | P4 | NEW — D2 invariance |
| [tests/test_sun_crossing.py](tests/test_sun_crossing.py) | P5 | NEW — filter + non-filter cases |

---

## Speed-performance discipline (the hard constraint)

1. **Every per-step computation goes in `StepCaches`**, computed once per env-step in `compute_step_caches` and reused across all four agents' obs writes. New aggregates (`mean_prod`, `total_prod_all`, `nearest_mine`, etc.) follow this rule — no per-agent recomputation.

2. **Loop-invariant constants are hoisted.** D2 transform scalars (`sx, sy, ox, oy, omega_sign`) are computed once at the top of `write_normalized_observation_with_caches`, used inside the planet loop as plain multiplies. The replaced rotation code did 4 multiplies per pos; the new one does 2 — strictly cheaper.

3. **No new inner loops over fleets.** The inbound trajectory cache (the dominant hot loop) is untouched. The intercept fix adds two `(t-1).max(0.0)` ops in the bisection — invisible.

4. **Sun-crossing filter** is O(1) per launch attempt (≤44 per agent per step) — bounded by MAX_PLANETS, no fleet-iteration.

5. **`nearest_mine` cache** is O(P²) ≤ ~2k cheap ops per step — at least 1–2 orders of magnitude smaller than the inbound trajectory loop.

6. **Speed gate**: run `bench_wrapper.py` step-rate measurement before P1 baseline, after each phase, and after P5. Block phase merge if step-rate drops below 95% of pre-P1. The optimizations from `OPTIMIZING.md` (per-step-shared caches, GIL-released parallel envs, axis-aligned transforms) are preserved by construction.

---

## Verification (end-to-end)

1. `cargo build --release` clean.
2. `pytest tests/` — all green:
   - 25 upstream regression tests pass against the updated Python interpreter.
   - Existing math/dynamics/comet/planet-generation parity tests pass against Rust.
   - New `test_obs_schema.py`, `test_seat_symmetry.py`, `test_sun_crossing.py` pass.
   - Updated `test_phase_a_pointer.py`, `test_phase_b_obs.py`, `test_pointer_masks.py`, `test_native_arena.py`, `test_planet_generation.py` pass.
   - Extended `test_intercept.py` with orbiting-target case passes (would fail pre-P2).
3. `bench_wrapper.py` — step-rate ≥ 95% of pre-P1 baseline.
4. Smoke training run via [train_self_play_aut.py](python_version/train_self_play_aut.py) for ~50k steps — no NaNs, no shape errors, reward signal alive.
5. Full curriculum retrain (P6) — produces a checkpoint that completes a self-play smoke game via [submissions/smoke_test.py](submissions/smoke_test.py) on a freshly packaged tarball.
6. Manual seat-symmetry sanity: run the trained model in deterministic mode at all 4 seats vs 3 noops; confirm identical outcomes.