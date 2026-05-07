# orbit_wars_rs

A Rust + PyO3 reimplementation of the `python_version/orbit_wars.py` RL environment,
exposed to Python as a batched `VectorizedOrbitWars` that runs thousands of envs in
parallel across CPU cores (GIL released, `rayon` over env chunks).

- Zero-copy NumPy I/O via the `numpy` crate (PyO3 0.20).
- Per-env `ChaCha8` RNG for deterministic, reproducible seeding.
- Fixed-shape training/inference contract: `OBS_DIM=2929`, `ACTION_DIM=132`,
  `MAX_PLANETS=44`, `PLANET_FEATS=33`, `GLOBAL_FEATS=25`, `TARGET_INDEX_DIM=88`.
- Same game rules and step ordering as the original Python interpreter.

Benchmark on this machine (`example.py`, 4096 envs × 200 steps, 2 agents):
~200k env-steps/sec.

## Layout

```
src/
  env.rs    OrbitEnv + step loop (production → movement → rotation → comets → combat)
  gen.rs    Planet generation (3-phase) + comet elliptical path sampling
  lib.rs    PyO3 bindings: VectorizedOrbitWars, debug_*, module constants
tests/
  conftest.py                  fixtures + python/rust state mirroring
  test_math.py                 scalar/vectorized distance primitives
  test_planet_generation.py    generator invariants (32 seeds)
  test_comet_paths.py          elliptical path invariants
  test_dynamics.py             step equivalence vs orbit_wars.interpreter
```

## Setup in a fresh environment

Requires a Rust toolchain (`rustup`, 1.70+) and Python 3.8–3.13.

```bash
# 1. Rust toolchain (one-time)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
# Windows: install from https://rustup.rs/

# 2. Python venv + build deps
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows (bash):
source .venv/Scripts/activate

pip install maturin numpy pytest

# 3. Build + install the extension into the active venv
maturin develop --release
```

**Python 3.13 note.** PyO3 0.20's hard ceiling is 3.12. To build on 3.13, set:

```bash
export PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1     # bash
$env:PYO3_USE_ABI3_FORWARD_COMPATIBILITY = "1"   # PowerShell
maturin develop --release
```

**Windows: cargo on PATH.** If `maturin` complains it can't find `cargo`:

```bash
export PATH="$HOME/.cargo/bin:$PATH"
```

Verify:

```bash
python -c "import orbit_wars_rs; print(orbit_wars_rs.OBS_DIM, orbit_wars_rs.ACTION_DIM)"
# -> 2929 132
python example.py # might need to first pip install -r requirements.txt
```

## Agent evaluation

For pure-Python agent matches, tournaments, and replays without the Rust engine, see [`test_agents_v2/README.md`](test_agents_v2/README.md).

Quick paths from the repo root:

```bash
python score_agent.py rule-agents/v2_value.py --n 10   # score one agent vs fixed panel
python score_all.py --dry-run                          # auto-discover all installed agents
./run_score_all.sh quick                               # ~10 agents, n=4, ~30 min
./run_score_all.sh background                          # all 29 agents, n=2, nohup'd
```

Logs go to `logs/score_all_<timestamp>.log`; pairing results are cached in `test_agents_v2/tournament_cache.json` so reruns reuse prior work.

## Usage

```python
import numpy as np
import orbit_wars_rs

env = orbit_wars_rs.VectorizedOrbitWars(
    num_envs=4096, num_agents=2, seed=42, auto_reset=True
)

obs = env.reset()                                 # (num_envs, num_agents, OBS_DIM)
actions = np.zeros((4096, 2, orbit_wars_rs.ACTION_DIM), dtype=np.float64)
# Each of MAX_ACTIONS=44 slots is (from_planet_id, angle, ships).
# from_planet_id = -1 marks a no-op slot.
actions[:, :, 0::3] = -1.0

result = env.step(actions)
# result["obs"]:         (num_envs, num_agents, OBS_DIM)     float64
# result["reward"]:      (num_envs, num_agents)              float64
# result["done"]:        (num_envs,)                         bool
# result["action_mask"]: (num_envs, num_agents, MAX_PLANETS) bool
# result["terminated"]:  (num_envs,)                         bool
# result["is_success"]:  (num_envs,)                         bool

# Or using the integrated compiler step for RL:
# result = env.step_compile(nn_actions, learner_idx)
# result["obs"]:         (num_envs, OBS_DIM)                 float32
# result["opp_obs"]:     (num_envs, num_agents-1, OBS_DIM)   float32
# result["reward"]:      (num_envs,)                         float32
# result["done"]:        (num_envs,)                         bool
# result["terminated"]:  (num_envs,)                         bool
# result["is_success"]:  (num_envs,)                         bool
```

Debug / inspection API (per-env, used by tests):

```
env.debug_get_planets(idx)    -> list[(id, owner, x, y, r, ships, prod, init_x, init_y, is_comet)]
env.debug_get_fleets(idx)     -> list[(id, owner, x, y, angle, from_pid, ships)]
env.debug_get_comets(idx)     -> list[(planet_ids, paths, path_index)]
env.debug_step_count(idx)     env.debug_angular_velocity(idx)   env.debug_done(idx)
env.debug_rewards(idx)        env.debug_next_fleet_id(idx)
env.debug_set_state(idx, planets, fleets, comets, angular_velocity,
                    step_count, next_fleet_id, next_planet_id)
env.debug_step_one(idx, actions_per_player)
```

## Training-standard contract

The live source of truth is the Rust env plus `python_version/orbit_env.py`.

- Observation layout is seat-canonical `[mine | enemy | globals]`.
- Each planet block is `MAX_PLANETS * PLANET_FEATS = 1452`.
- Global features occupy the final `GLOBAL_FEATS = 25` entries.
- Target slots index the unified `[mine | enemy]` table:
  - `0..MAX_PLANETS-1` address the mine block
  - `MAX_PLANETS..2*MAX_PLANETS-1` address the enemy block
- The policy action space is `MultiDiscrete([2, 88, 4] * 44)`, emitted and
  compiled as `(MAX_PLANETS, 3)` with channels:
  - launch: `0=no-op`, `1=launch`
  - target slot: `0..87`
  - ship bucket: `0..3`
- Seat ordering is canonicalized for both 2-player and 4-player modes from
  transformed initial coordinates plus `planet.id`. Training, native arena
  eval/watch, Kaggle-style `.py` adaptation, and submission packaging now all
  use the same ordering.

## Running the tests

```bash
.\.venv\Scripts\python.exe -m pytest tests -q
```

`tests/conftest.py` inserts `python_version/` onto `sys.path` and uses
`python_version/orbit_wars_rs_bootstrap.py` to import or install the newest
local `orbit_wars_rs` wheel into the active environment. The same bootstrap
path is used by the native arena tools and `submissions/package.py`.

## Test coverage

The suite now also covers the training-standard parity paths that used to be
the main gaps:

- 2-player and 4-player packaged-submission observation parity
- 2-player and 4-player packaged-submission action decode parity, including
  static, sun-crossing, rotating-target, and comet-target cases
- Kaggle-style `.py` adapter parity for canonical source-slot and target-slot
  mapping, comet-path preservation, and end-to-end native arena execution
- packaged tarball cold-start smoke coverage for both deterministic and
  stochastic policy modes
- arena metadata enforcement for `num_players` and `recommended_policy_mode`

The older detailed breakdown below still describes the original Rust-port
validation layers; it is no longer the full inventory of coverage.

### 1. Math primitives — `tests/test_math.py` (8)

| Test | Checks |
|---|---|
| `test_constants_match` | All exported constants equal Python (`BOARD_SIZE`, `CENTER`, `SUN_RADIUS`, `ROTATION_RADIUS_LIMIT`, `COMET_RADIUS`, `COMET_PRODUCTION`, `PLANET_CLEARANCE`, `COMET_SPAWN_STEPS`). |
| `test_point_to_segment_distance_degenerate_point` | Zero-length segment falls back to point-to-point. |
| `test_point_to_segment_distance_projects_inside` | Projection onto interior of segment. |
| `test_point_to_segment_distance_clamped_to_endpoint` | Projection clamped beyond endpoint. |
| `test_point_to_segment_distance_random` | Rust scalar vs Python scalar on 2000 random triplets (tol 1e-9). |
| `test_seg_dists_to_points_matches_loop` | Python vectorized `_seg_dists_to_points` matches scalar reference. |
| `test_segs_to_points_matrix_matches_loop` | Python `_segs_to_points_matrix` matches scalar reference. |
| `test_rust_distance_matches_numpy_broadcast` | Rust scalar matches Python NumPy broadcast on 256 random points. |

### 2. Planet generation — `tests/test_planet_generation.py` (11)

Property tests over **32 seeds** against the 3-phase generator (`src/gen.rs`):

| Test | Checks |
|---|---|
| `test_generates_planets_per_seed` | ≥1 group produced; count is a multiple of 4. |
| `test_planets_fit_inside_board` | Static planets fit `[0, BOARD_SIZE]`; rotating planets fit inside swept circle of radius `ROTATION_RADIUS_LIMIT`. |
| `test_no_initial_overlap` | Pairwise distance ≥ `r1 + r2 + PLANET_CLEARANCE`. |
| `test_rotating_vs_static_clearance` | `|orbital_r1 − orbital_r2| ≥ r1 + r2 + PLANET_CLEARANCE` across rot/static pairs (implies no sweep collision at any angle). |
| `test_symmetric_quadrants` | Each group of 4 is mirrored across both axes; radius and production identical within a group. |
| `test_neutral_at_start` | Exactly `num_agents` planets owned, each starting with 10 ships; all others neutral (`owner=-1`). |
| `test_no_planet_inside_sun` | `distance_to_center − r ≥ 0`; rotating planets keep a ≥10-unit buffer around the sun (Phase 2 rule). |
| `test_deterministic_per_seed` | Same seed → identical planet list. |
| `test_different_seeds_differ` | Different seeds produce different layouts. |
| `test_4_agent_diagonal_home` | In 4-agent games owned planets are one per player and, if rotating, lie on the y=x diagonal. |

### 3. Comet paths — `tests/test_comet_paths.py` (6)

Driven by stepping an env to `COMET_SPAWN_STEPS[0]` with null actions:

| Test | Checks |
|---|---|
| `test_comets_spawn_by_first_step_range` | At least 10/20 seeds actually spawn a comet group (path sampler is stochastic; not every seed finds a valid elliptical path in 300 attempts). |
| `test_comet_group_is_four_symmetric_paths` | 4 paths per group, equal length L ∈ [5, 40], 4-way mirror symmetry across both axes. |
| `test_comet_paths_on_board` | All sampled points lie within `[0, BOARD_SIZE]`. |
| `test_comet_paths_avoid_sun` | Every sample satisfies `distance_to_center ≥ SUN_RADIUS + COMET_RADIUS`. |
| `test_comet_step_distance_is_speed` | Consecutive points ≈ `COMET_SPEED` apart (tolerance 0.5×..1.5× — arc-length resampling residual). |
| `test_comet_planets_marked_comet` | Comet planets flagged `is_comet=True`, radius=`COMET_RADIUS`, production=`COMET_PRODUCTION` (1.0). |
| `test_comet_expires_after_path` | After `len(path)+2` steps the comet group and its planets are removed. |

### 4. Step / dynamics equivalence — `tests/test_dynamics.py` (23)

Targeted unit scenarios constructed with `debug_set_state`, stepped with
`debug_step_one`, then compared to either hand-computed expectations or to
`orbit_wars.interpreter` run on the mirrored state.

Targeted scenarios (13):

| Test | Checks |
|---|---|
| `test_production_increments_owned_planets` | Owned planet ships grow by `production`; neutral planets don't. |
| `test_fleet_launch_action_creates_fleet` | Valid launch action creates a fleet of the right size/owner/origin. |
| `test_fleet_launch_rejects_insufficient_ships` | Launch requesting more ships than planet has is rejected. |
| `test_fleet_launch_rejects_wrong_owner` | Launch from a planet the player doesn't own is rejected. |
| `test_fleet_out_of_bounds_removed` | Fleet crossing board edge is removed (no combat). |
| `test_fleet_hits_sun_removed` | Fleet whose segment intersects the sun is removed. |
| `test_planet_rotation_formula` | Rotating planet follows `(init_angle + ω·step, r)` exactly. |
| `test_static_planet_does_not_rotate` | Planet with `orbital + r ≥ ROTATION_RADIUS_LIMIT` stays fixed. |
| `test_combat_single_fleet_captures_neutral` | 10 vs neutral 5 → owner flips, 5 ships left. |
| `test_combat_ties_no_damage` | Equal top-two forces → survivor=0, planet unchanged. |
| `test_combat_larger_force_wins_neutral` | 10 vs 3 on a neutral 2 → owner=0, 5 ships left (`survivor = top − second`). |
| `test_termination_on_step_limit` | `done=True` at `step_count == EPISODE_STEPS − 2`. |
| `test_termination_on_one_player_left` | `done=True` when only one `owner` remains across planets + fleets. |

Full-step equivalence vs `orbit_wars.interpreter` (10, parametrized over seeds):

| Test | Seeds | Checks |
|---|---|---|
| `test_reset_state_matches_equivalent_python_step` | 11, 42, 99, 314, 2024 | After a single null-action step, the Rust planet/fleet lists equal the Python interpreter's output on the mirrored state (tolerance 1e-6). |
| `test_multi_step_equivalence_no_actions` | 11, 42, 99 | Over multiple steps with no actions, planet/fleet state stays in sync. |
| `test_fleet_launch_equivalence` | 11, 42 | Launching a fleet produces the same post-step state in both engines. |

## What is **not** tested

Remaining gaps are now smaller than this legacy list suggests. In particular,
observation/action parity, Kaggle adapter parity, 4-player submission parity,
packaging smoke, and arena metadata enforcement are now covered. The items
below are the main lower-level areas that are still comparatively lighter.

### Randomized generation paths compared byte-for-byte
Planet layout and comet paths use Rust `ChaCha8Rng`; the original uses unseeded
`random`. Seeds don't map between the two, so **exact** generator output isn't
compared — only structural invariants (symmetry, clearance, bounds, sun-avoidance).
Determinism *within* Rust is tested (`test_deterministic_per_seed`).

### Observation tensor layout and action mask
`write_observation` and `write_action_mask` (shape `(OBS_DIM,)` and
`(MAX_PLANETS,)` per agent) are exercised only indirectly — `example.py` reads
them, but no test pins their byte layout (planet block offsets, fleet block
offsets, global features like angular velocity / step).

### Reward signal
`debug_rewards` is exposed but no test asserts reward values after capture /
loss events. Only `done` termination is tested.

### Comet-vs-fleet sweep collisions
Comet movement and removal are tested, but a fleet being swept up by a moving
comet (segment from old → new comet position intersecting a fleet) is not
directly exercised.

### Planet rotation sweep capturing fleets
`test_planet_rotation_formula` verifies position, but the rotation's sweep of
any fleet sitting in the swept arc (lines 355–373 in `env.rs`) is only
implicitly exercised through multi-step equivalence.

### 3-agent / 4-agent step dynamics
`test_4_agent_diagonal_home` covers 4-agent *generation*. Step equivalence is
only checked for `num_agents=2`.

### `step()` (the batched, GIL-released entry point)
All correctness tests go through the per-env `debug_step_one`. The batched
`step(actions: np.ndarray)` path — NumPy action parsing, `rayon` parallel
iteration, observation/mask writes into the return arrays — is only smoke-tested
via `example.py` (no output comparison vs the serial path).

### Auto-reset
`VectorizedOrbitWars(auto_reset=True)` behaviour on episode end is not tested;
tests all use `auto_reset=False`.

### Error paths
PyO3 boundary errors (wrong action shape, out-of-range env index, etc.) are not
tested.

### RNG-parity for comet spawn step
The Python interpreter spawns comets at `step+1 ∈ COMET_SPAWN_STEPS`; Rust
mirrors this with `step_count+2`. `test_comets_spawn_by_first_step_range`
confirms spawn *occurs* around the expected step, but the exact spawn step
offset across all five entries in `COMET_SPAWN_STEPS` is not individually
pinned.
