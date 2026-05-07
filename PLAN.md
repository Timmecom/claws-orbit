# Plan: Swept-Pair Continuous Collision Detection Update

## Context

Tournament directors updated the Orbit Wars game physics to fix **fleet-planet tunneling**. The old two-phase collision system checked:
1. Fleet trajectory (segment) vs static planet position → missed when planet also moved
2. Planet trajectory (segment) vs static fleet position → missed when fleet also moved

The new system pre-computes all planet end-of-tick positions, then uses a **swept-pair quadratic solver** (`swept_pair_hit`) to test whether a moving fleet and a moving planet come within collision radius at any point `t ∈ [0,1]` during the tick. This eliminates the tunneling bug where shots that previously landed now miss on live replays.

---

## Summary of Changes

| File | Action |
|------|--------|
| `python_version/orbit_wars.py` | Add `swept_pair_hit()`, restructure interpreter collision logic |
| `src/env.rs` | Add `swept_pair_hit()`, restructure step collision logic |
| `rule-agents/lib/physics.py` | Replace two-phase simulation with single swept-pair check |
| `python_version/test_orbit_wars.py` | Add tunneling regression test |
| `tests/` (parity tests) | Add Rust↔Python swept-pair parity test |

**No changes needed:**
- `submissions/package.py` — doesn't bundle game engine
- `test_agents_v1/arena_core.py` — uses Rust directly (fixed by env.rs change)
- `test_agents_v2/arena_core.py` — uses `orbit_wars.py` directly (fixed by that change)

---

## Step 1: Python Interpreter (`python_version/orbit_wars.py`)

Reference implementation — change first since parity tests compare Rust against this.

### 1A: Add `swept_pair_hit()` function

Insert after `point_to_segment_distance()` (line 44):

```python
def swept_pair_hit(A, B, P0, P1, r):
    """True iff fleet moving A->B and planet moving P0->P1 come within r."""
    d0x, d0y = A[0] - P0[0], A[1] - P0[1]
    dvx = (B[0] - A[0]) - (P1[0] - P0[0])
    dvy = (B[1] - A[1]) - (P1[1] - P0[1])
    a = dvx * dvx + dvy * dvy
    b = 2.0 * (d0x * dvx + d0y * dvy)
    c = d0x * d0x + d0y * d0y - r * r
    if a < 1e-12:
        return c <= 0.0
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return False
    sq = math.sqrt(disc)
    t1 = (-b - sq) / (2.0 * a)
    t2 = (-b + sq) / (2.0 * a)
    return t2 >= 0.0 and t1 <= 1.0
```

### 1B: Add planet pre-compute section (new section "2")

Insert at line 495 (after production, before fleet movement). This replaces nothing — it's a new section that runs before fleet movement:

```python
# 2. Compute each planet's end-of-tick position
angular_velocity = obs0.angular_velocity
step = get(obs0, "step", 1)
comet_pid_set = set(obs0.comet_planet_ids)
initial_by_id = {p[0]: p for p in obs0.initial_planets}
expired_comet_pids = []

# planet_paths: pid -> (old_pos, new_pos, check_collision)
planet_paths = {}

for planet in obs0.planets:
    if planet[0] in comet_pid_set:
        continue
    old_pos = (planet[2], planet[3])
    new_pos = old_pos
    initial_p = initial_by_id.get(planet[0])
    if initial_p is not None:
        dx = initial_p[2] - CENTER
        dy = initial_p[3] - CENTER
        r = math.sqrt(dx ** 2 + dy ** 2)
        if r + planet[4] < ROTATION_RADIUS_LIMIT:
            initial_angle = math.atan2(dy, dx)
            current_angle = initial_angle + angular_velocity * step
            new_pos = (CENTER + r * math.cos(current_angle),
                       CENTER + r * math.sin(current_angle))
    planet_paths[planet[0]] = (old_pos, new_pos, True)

for group in obs0.comets:
    group["path_index"] += 1
    idx = group["path_index"]
    for i, pid in enumerate(group["planet_ids"]):
        planet = next((p for p in obs0.planets if p[0] == pid), None)
        if planet is None:
            continue
        p_path = group["paths"][i]
        old_pos = (planet[2], planet[3])
        if idx >= len(p_path):
            expired_comet_pids.append(pid)
            planet_paths[pid] = (old_pos, old_pos, True)
        else:
            new_pos = (p_path[idx][0], p_path[idx][1])
            check = old_pos[0] >= 0
            planet_paths[pid] = (old_pos, new_pos, check)
```

### 1C: Modify fleet collision loop (section "3")

Replace lines 514-522 (the planet collision inner loop):

**Old:**
```python
for planet in obs0.planets:
    planet_pos = (planet[2], planet[3])
    if point_to_segment_distance(planet_pos, old_pos, new_pos) < planet[4]:
```

**New:**
```python
for planet in obs0.planets:
    path = planet_paths.get(planet[0])
    if path is None or not path[2]:
        continue
    p_old, p_new, _ = path
    if swept_pair_hit(old_pos, new_pos, p_old, p_new, planet[4]):
```

Sun and bounds checks remain unchanged (sun is static, uses `point_to_segment_distance`).

### 1D: Remove old section "3. Planet Movement & Sweep" (lines 535-592)

Delete entirely:
- `sweep_fleets()` inner function (lines 541-552)
- Regular planet rotation loop with sweep (lines 554-572)
- Comet movement loop with sweep (lines 574-592)

### 1E: Add "4. Apply planet movement" section

Insert after fleet removal (after `obs0.fleets = [f for f in ...]`), before expired comet cleanup:

```python
# 4. Apply planet movement
for planet in obs0.planets:
    path = planet_paths.get(planet[0])
    if path is not None:
        planet[2], planet[3] = path[1]
```

Keep existing expired comet cleanup (lines 594-608) intact after this.

---

## Step 2: Rust Backend (`src/env.rs`)

Must produce identical results to the Python interpreter.

### 2A: Add `swept_pair_hit()` function

Insert after `point_segment_dist_sq()` (after line 315):

```rust
#[inline(always)]
fn swept_pair_hit(
    ax: f64, ay: f64, bx: f64, by: f64,
    p0x: f64, p0y: f64, p1x: f64, p1y: f64,
    r: f64,
) -> bool {
    let d0x = ax - p0x;
    let d0y = ay - p0y;
    let dvx = (bx - ax) - (p1x - p0x);
    let dvy = (by - ay) - (p1y - p0y);
    let a = dvx * dvx + dvy * dvy;
    let b_coeff = 2.0 * (d0x * dvx + d0y * dvy);
    let c = d0x * d0x + d0y * d0y - r * r;
    if a < 1e-12 {
        return c <= 0.0;
    }
    let disc = b_coeff * b_coeff - 4.0 * a * c;
    if disc < 0.0 {
        return false;
    }
    let sq = disc.sqrt();
    let t1 = (-b_coeff - sq) / (2.0 * a);
    let t2 = (-b_coeff + sq) / (2.0 * a);
    t2 >= 0.0 && t1 <= 1.0
}
```

### 2B: Replace lines 711-814 (planet rotation + sweep + comet movement + sweep)

Insert a **pre-compute phase** before the fleet movement loop (before line 652):

```rust
// 2. Pre-compute planet end-of-tick positions
let step_num = self.step_count + 1;
let angular_velocity = self.angular_velocity;

// (old_x, old_y, new_x, new_y, check_collision) indexed by planet array index
let mut planet_paths: Vec<(f64, f64, f64, f64, bool)> = Vec::with_capacity(self.planets.len());
for planet in &self.planets {
    if planet.is_comet {
        planet_paths.push((planet.x, planet.y, planet.x, planet.y, false)); // placeholder
        continue;
    }
    let dx = planet.init_x - CENTER;
    let dy = planet.init_y - CENTER;
    let r = (dx * dx + dy * dy).sqrt();
    if r + planet.radius >= ROTATION_RADIUS_LIMIT {
        planet_paths.push((planet.x, planet.y, planet.x, planet.y, true));
    } else {
        let init_angle = dy.atan2(dx);
        let cur_angle = init_angle + angular_velocity * step_num as f64;
        let nx = CENTER + r * cur_angle.cos();
        let ny = CENTER + r * cur_angle.sin();
        planet_paths.push((planet.x, planet.y, nx, ny, true));
    }
}

// Pre-compute comet paths
let mut expired_comet_pids: Vec<usize> = Vec::new();
for gi in 0..self.comets.len() {
    self.comets[gi].path_index += 1;
    let idx = self.comets[gi].path_index;
    let pids = self.comets[gi].planet_ids.clone();
    for (i, pid) in pids.iter().enumerate() {
        let path_len = self.comets[gi].paths[i].len() as i64;
        let planet_idx = match self.planets.iter().position(|p| p.id == *pid) {
            Some(x) => x,
            None => continue,
        };
        let old_x = self.planets[planet_idx].x;
        let old_y = self.planets[planet_idx].y;
        if idx >= path_len {
            expired_comet_pids.push(*pid);
            planet_paths[planet_idx] = (old_x, old_y, old_x, old_y, true);
        } else {
            let (npx, npy) = self.comets[gi].paths[i][idx as usize];
            let check = old_x >= 0.0;
            planet_paths[planet_idx] = (old_x, old_y, npx, npy, check);
        }
    }
}
```

### 2C: Replace fleet-planet collision check (lines 682-688)

**Old:**
```rust
for p in &self.planets {
    let d2 = point_segment_dist_sq(p.x, p.y, old_x, old_y, nx, ny);
    if d2 < p.radius * p.radius {
        hit_planet_id = Some(p.id);
        break;
    }
}
```

**New:**
```rust
for (pi, p) in self.planets.iter().enumerate() {
    let (p0x, p0y, p1x, p1y, check) = planet_paths[pi];
    if !check { continue; }
    if swept_pair_hit(old_x, old_y, nx, ny, p0x, p0y, p1x, p1y, p.radius) {
        hit_planet_id = Some(p.id);
        break;
    }
}
```

### 2D: Remove old sweep sections (lines 711-814)

Delete:
- Fleet snapshot creation (lines 715-721)
- Planet rotation + sweep loop (lines 724-764)
- Comet movement + sweep loop (lines 766-814)

### 2E: Add "Apply planet positions" section

Insert after fleet removal, before combat resolution (before the line that starts "Remove expired comets"):

```rust
// Apply pre-computed planet positions
for (i, planet) in self.planets.iter_mut().enumerate() {
    let (old_x, old_y, nx, ny, _) = planet_paths[i];
    planet.vx = nx - old_x;
    planet.vy = ny - old_y;
    if planet.is_comet && old_x < 0.0 {
        planet.vx = 0.0;
        planet.vy = 0.0;
    }
    planet.x = nx;
    planet.y = ny;
}
```

Keep existing expired-comet cleanup (lines 816+) intact.

---

## Step 3: Rule Agents (`rule-agents/lib/physics.py`)

### 3A: Add `_swept_pair_hit()` helper

Insert after `_point_segment_dist_sq()` (around line 272):

```python
def _swept_pair_hit(ax, ay, bx, by, p0x, p0y, p1x, p1y, r):
    d0x, d0y = ax - p0x, ay - p0y
    dvx = (bx - ax) - (p1x - p0x)
    dvy = (by - ay) - (p1y - p0y)
    a = dvx * dvx + dvy * dvy
    b = 2.0 * (d0x * dvx + d0y * dvy)
    c = d0x * d0x + d0y * d0y - r * r
    if a < 1e-12:
        return c <= 0.0
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return False
    sq = math.sqrt(disc)
    t1 = (-b - sq) / (2.0 * a)
    t2 = (-b + sq) / (2.0 * a)
    return t2 >= 0.0 and t1 <= 1.0
```

### 3B: Replace two-phase collision in `_simulate_from_point()` (lines 416-468)

Replace the two separate loops (lines 423-442 static check + lines 450-468 sweep check) with one unified swept-pair loop:

```python
for turn in range(1, max_turns + 1):
    old_x, old_y = x, y
    x += dx_step
    y += dy_step
    dt_before = turn - 1

    for pid, radius, s_x, s_y, fps, fps_len in planet_data:
        if fps is None:
            p0x, p0y = s_x, s_y
            p1x, p1y = s_x, s_y
        else:
            if dt_before >= fps_len:
                continue
            p0x, p0y = fps[dt_before]
            if turn >= fps_len:
                continue
            p1x, p1y = fps[turn]
        if _swept_pair_hit(old_x, old_y, x, y, p0x, p0y, p1x, p1y, radius):
            return SendPlan(
                ok=(target_id is None or pid == target_id),
                angle=angle,
                eta_turns=float(turn),
                impact_point=(x, y),
                target_position=(p1x, p1y),
                hit_kind="planet",
                hit_id=pid,
                blocked_by=None if target_id is None or pid == target_id else "planet",
                diagnostics=_diagnostics(debug, path + [(x, y)] if debug else None, speed),
            )

    # bounds/sun checks unchanged...
```

This removes `hit_kind="planet_sweep"` — all planet hits are now just `"planet"`.

### 3C: Audit callers of `hit_kind == "planet_sweep"`

Grep for `"planet_sweep"` in `rule-agents/` and update any conditional checks to just use `"planet"`.

---

## Step 4: Tests

### 4A: `python_version/test_orbit_wars.py`

Add `test_fleet_does_not_tunnel_through_rotating_planet()` (copy from `updated_source_code_test_orbit_wars.py` lines 302-341).

### 4B: Parity test in `tests/`

Add a test in the existing parity test file that:
1. Sets up the same tunneling scenario in both Rust and Python engines
2. Steps one tick
3. Asserts both produce identical results (fleet removed, planet captured)

---

## Step 5: Verification

1. `python -m pytest python_version/test_orbit_wars.py -v` — all pass including new tunnel test
2. `cargo build` — Rust compiles
3. `python -m pytest tests/ -v` — parity tests pass (Rust == Python)
4. `python test_agents_v1/smoke_test.py` — v1 arena works with updated Rust
5. `python test_agents_v2/smoke_test.py` — v2 arena works with updated Python
6. Run a short tournament with rule agents to confirm no regressions

---

## Execution Order

```
1. python_version/orbit_wars.py     (reference implementation)
2. python_version/test_orbit_wars.py (validate Python)
3. src/env.rs                        (Rust must match Python)
4. tests/ parity test                (validate Rust==Python)
5. rule-agents/lib/physics.py        (agent prediction accuracy)
```

## Pitfalls to Watch

- **Comet first-placement**: `old_pos[0] < 0` → `check_collision = False` (don't test swept distance from -99,-99)
- **Static planets**: `P0 == P1` makes swept_pair_hit degenerate to point-in-segment-circle — correct by math
- **Planet vx/vy**: Must still be computed after applying positions (used in observation normalization)
- **Step counter**: Python uses `get(obs0, "step", 1)`, Rust uses `self.step_count + 1` — must stay aligned
- **`point_to_segment_distance` retained**: Still needed for sun collision (static center point)