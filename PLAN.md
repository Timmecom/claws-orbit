# V3 Parallel Stream — Implementation Plan

## Context

The current v2 Orbit Wars engine delivers strong tactical play but hits ceilings in opening speed, collapse prevention, and 4p strategic awareness. V3 redesigns both observation and action spaces to break these limits. Critically, v2 must remain untouched — old checkpoints stay valid, and v3 models will train against v2 opponents to bootstrap from existing strength.

Additionally, the Python rule-based agents (bleed_xx series) will be ported to Rust for performance, operating with exact ship amounts (not NN buckets), and organized so they can serve as fast training opponents for both v2 and v3.

---

## Phase 1: V3 Rust Constants & Types (`src/env_v3.rs` — new file)

Create `src/env_v3.rs` with all v3-specific constants, the v3 observation writer, and the v3 action compiler. The existing `src/env.rs` is **read-only** — all v2 code stays intact.

### 1a. Constants

```rust
// --- v3 observation layout ---
pub const V3_MAX_NORMAL_PLANETS: usize = 44;   // keep 44 for now; comet split deferred
pub const V3_PLANET_FEATS: usize = 45;         // expanded per-planet features (see SPACES-V3.md)
pub const V3_GLOBAL_FEATS: usize = 30;         // expanded globals
pub const V3_PLAYER_FEATS: usize = 28;         // per-player/opponent token
pub const V3_QUADRANT_FEATS: usize = 26;       // per-quadrant token
pub const V3_BOARDSPEC_FEATS: usize = 22;      // board-spec token (numeric only, embeddings in Python)
pub const V3_EXPANSION_FEATS: usize = 14;      // per-expansion-candidate
pub const V3_MAX_EXPANSION_CANDIDATES: usize = 8;

pub const V3_MY_PLANET_BLOCK: usize = V3_MAX_NORMAL_PLANETS * V3_PLANET_FEATS;      // 44 × 45 = 1980
pub const V3_ENEMY_PLANET_BLOCK: usize = V3_MAX_NORMAL_PLANETS * V3_PLANET_FEATS;   // 1980
pub const V3_PLAYER_BLOCK: usize = 4 * V3_PLAYER_FEATS;                              // 112
pub const V3_QUADRANT_BLOCK: usize = 4 * V3_QUADRANT_FEATS;                          // 104
pub const V3_BOARDSPEC_BLOCK: usize = V3_BOARDSPEC_FEATS;                             // 22
pub const V3_EXPANSION_BLOCK: usize = V3_MAX_EXPANSION_CANDIDATES * V3_EXPANSION_FEATS; // 112
pub const V3_OBS_DIM: usize = V3_MY_PLANET_BLOCK + V3_ENEMY_PLANET_BLOCK
    + V3_PLAYER_BLOCK + V3_QUADRANT_BLOCK + V3_BOARDSPEC_BLOCK
    + V3_EXPANSION_BLOCK + V3_GLOBAL_FEATS;
    // 1980 + 1980 + 112 + 104 + 22 + 112 + 30 = 4340

// --- v3 action layout ---
pub const V3_LAUNCH_CHOICES: usize = 3;   // 0=noop, 1=target-mode, 2=source-mode
pub const V3_SHIP_BUCKETS: usize = 5;     // mode-dependent meaning
pub const V3_TARGET_INDEX_DIM: usize = 2 * V3_MAX_NORMAL_PLANETS;  // 88
pub const V3_ACTION_CHANNELS: usize = 3;  // [launch_mode, target, ship_bucket]
pub const V3_ACTION_DIM: usize = V3_MAX_NORMAL_PLANETS * V3_ACTION_CHANNELS; // 44 × 3 = 132
pub const V3_ACTION_LOGITS_PER_PLANET: usize = V3_LAUNCH_CHOICES + V3_TARGET_INDEX_DIM + V3_SHIP_BUCKETS; // 96

// Ship bucket definitions (used in compile)
pub const V3_SOURCE_MODE_PCTS: [f64; 5] = [0.10, 0.25, 0.50, 0.75, 1.00];
pub const V3_TARGET_MODE_PCTS: [f64; 5] = [0.33, 0.60, -1.0, 1.50, 2.00];
// -1.0 sentinel for "tgt" = exact capture amount
```

**Exact feature counts will be finalized during implementation** — the constants above are starting estimates based on INCOMING-UPDATES.md priorities. The important thing is that they are completely separate from v2 constants.

### 1b. V3 StepCaches Extension

Add a `V3StepCaches` struct (or extend `StepCaches` with v3-only fields) computed once per step:

```rust
pub struct V3StepCaches {
    pub base: StepCaches,  // reuse all v2 cached data

    // --- per-player aggregates (4 players) ---
    pub controlled_ships: [f64; 4],      // planet_ships + fleet_ships (no neutrals)
    pub centroid: [(f64, f64, f64); 4],  // (cx, cy, radius) per player
    pub rank_by_ships: [u8; 4],          // 0=strongest .. 3=weakest
    pub rank_by_prod: [u8; 4],

    // --- quadrant aggregates (4 quadrants per player) ---
    // quadrants defined by seat-canonical transform: home, cw, ccw, diag
    pub quadrant_my_ships: [[f64; 4]; 4],    // [player][quadrant]
    pub quadrant_my_prod: [[f64; 4]; 4],
    pub quadrant_enemy_ships: [[[f64; 4]; 4]; 4], // [player][quadrant][opponent_relation]
    // ... additional quadrant features

    // --- board-spec (computed once per episode, cached) ---
    pub economy_cluster: u8,
    pub orbit_cluster: u8,
    pub spatial_cluster: u8,
    pub economy_distances: [f64; 4],
    pub orbit_distances: [f64; 4],
    pub spatial_distances: [f64; 4],
    pub board_raw_features: [f64; 10],  // neutral_prod_ship_ratio, near8_value, etc.

    // --- expansion candidates (top K neutral/weak targets) ---
    pub expansion_candidates: Vec<ExpansionCandidate>,
}
```

### 1c. V3 Observation Writer

New function `write_v3_observation()` on `OrbitEnv`:

```rust
impl OrbitEnv {
    pub fn write_v3_observation(
        &self,
        player_id: i32,
        out: &mut [f32],
        caches: &V3StepCaches,
    ) {
        // 1. Mine planet block (44 × V3_PLANET_FEATS)
        // 2. Enemy planet block (44 × V3_PLANET_FEATS)
        // 3. Player/opponent block (4 × V3_PLAYER_FEATS)
        // 4. Quadrant block (4 × V3_QUADRANT_FEATS)
        // 5. BoardSpec block (V3_BOARDSPEC_FEATS)
        // 6. Expansion candidate block (8 × V3_EXPANSION_FEATS)
        // 7. Global block (V3_GLOBAL_FEATS)
    }
}
```

**Per-planet features (v3, ~45 features)** — adds to the existing 33:
- `owner_ship_concentration` (S)
- `signed_power_or_capture_burden` (S)
- `capture_cost_vs_my_power` (S)
- `controlled_ship_share` (A)
- `target_future_cost` (S)
- `target_roi` (A)
- `my_eta_to_nearest_source` (S)
- `nearest_opponent_eta` (S)
- `my_eta_advantage` (S)
- `planet_vulnerability` (S) — for mine planets
- `quadrant_id` (A) — 0/1/2/3 normalized
- Owner relation as numeric (for Python embedding lookup)

### 1d. V3 Action Compiler

New function `compile_v3_action_row()`:

```rust
impl OrbitEnv {
    pub fn compile_v3_action_row_with_caches(
        &self,
        player_id: i32,
        nn_row: &[f32],    // 44 × 3 flat
        out_buf: &mut [f64], // ACTION_DIM output
        caches: &V3StepCaches,
    ) -> u32 {
        // For each source slot:
        //   launch_mode = nn_row[slot*3 + 0] as usize  (0, 1, or 2)
        //   target_idx  = nn_row[slot*3 + 1] as usize
        //   ship_bucket = nn_row[slot*3 + 2] as usize
        //
        //   if launch_mode == 0: no-op
        //   if launch_mode == 1 (target-mode):
        //     bucket 0 → 33% of source ships
        //     bucket 1 → 60% of source ships
        //     bucket 2 → tgt = exact capture amount
        //       neutral: target.ships + 1
        //       enemy:   target.ships + target.prod * eta + min(target.prod, 2)
        //     bucket 3 → 150% of exact capture
        //     bucket 4 → 200% of exact capture
        //   if launch_mode == 2 (source-mode):
        //     bucket 0 → 10%, 1 → 25%, 2 → 50%, 3 → 75%, 4 → 100%
    }
}
```

**Key implementation detail for target-mode bucket 2 ("tgt"):** The exact capture cost depends on ETA, which requires computing the distance from source to target planet (accounting for orbiting positions) and dividing by SHIP_SPEED. This is already available from the obs writer's ETA calculations.

### Files to create/modify:
- **Create**: `src/env_v3.rs`
- **Modify**: `src/lib.rs` — add `mod env_v3;`

---

## Phase 2: V3 StepCaches — Board Spec & Cluster Model

### 2a. Extract Cluster Centroids

Read the trained cluster model from `board_analysis/orbit_cluster_model_1m.joblib` and hardcode the centroids as Rust `const` arrays. The cluster model uses KMeans with 4 clusters on each of 3 axes, with these input features:

- **Economy** (10 features): num_groups, total_prod, mean_prod, high_prod_frac, prod_gini, total_neutral_ships, ship_prod_ratio, near8_mean_ships, near8_mean_prod, near8_value
- **Orbit** (8 features): angular_velocity, rotation_period, rotating_frac, static_frac, orbiting_prod_share, mean_orbital_radius_rotating, mean_tangential_speed, min_static_rot_clearance
- **Spatial** (8 features): nearest_neutral_dist, median_neutral_dist, near4_dist, near8_dist, home_enemy_dist, sun_blocked_frac, accessible_neutral_count, planet_density_mean_nearest

Write a Python extraction script (`board_analysis/export_centroids.py`) to dump centroids as JSON, then hardcode into Rust.

### 2b. Board Feature Computation in Rust

Add `compute_board_spec()` to `OrbitEnv` or `V3StepCaches`:

```rust
fn compute_board_spec(env: &OrbitEnv) -> BoardSpec {
    // Compute the 26 raw board features from env.planets
    // Classify against hardcoded centroids (euclidean distance)
    // Return cluster IDs + distances + raw features
}
```

This is computed **once per episode** at reset, not every step.

### Files:
- **Create**: `board_analysis/export_centroids.py`
- **Modify**: `src/env_v3.rs` — add cluster centroids and board spec computation

---

## Phase 3: V3 StepCaches — Player, Quadrant, Expansion Blocks

### 3a. Player/Opponent Aggregates

For each of the 4 player slots, compute:
- controlled_ships (planet + fleet, excluding neutral)
- planet_ships, fleet_ships, fleet_count
- owned_production, owned_planet_count
- centroid (x, y, radius)
- rank by ships and production
- weakest/strongest flags
- pressure features: inbound ships to player's planets from each opponent, ships near frontier

Much of this data already partially exists in `StepCaches` (`ships_per`, `prod_per`, `planet_count_per`, `fleet_count_per`). Extend with controlled ships (subtract neutral) and centroid computation.

### 3b. Quadrant Computation

Define quadrants relative to acting player's canonical frame:
- **Home quadrant**: the quadrant containing the player's starting position
- **CW/CCW/Diag**: rotated 90°/270°/180° from home

For each quadrant, aggregate:
- Ships, production, planet count per owner
- Frontier planets (owned planets adjacent to enemy territory)
- Vulnerability scores per horizon (10, 25, 50 steps)
- Expansion opportunity scores

### 3c. Expansion Candidates

Score all non-mine planets by:
```
score = production / (capture_cost + eta_penalty + risk_penalty + sun_penalty)
```
Take top K=8. For each candidate, store: target index, best source index, production, ships, future cost, ETA, opponent ETA, eta advantage, source vulnerability after launch, sun crossing flag, ROI.

### Files:
- **Modify**: `src/env_v3.rs` — add player/quadrant/expansion computation to V3StepCaches

---

## Phase 4: V3 PyO3 Bindings (`src/lib.rs`)

### 4a. VectorizedOrbitWarsV3 PyClass

Add a new `#[pyclass]` that mirrors `VectorizedOrbitWars` but uses v3 obs/action:

```rust
#[pyclass]
pub struct VectorizedOrbitWarsV3 {
    envs: Vec<OrbitEnv>,       // same game engine
    num_envs: usize,
    num_agents: usize,
    auto_reset: bool,
    next_seed: u64,
    initial_episode_pending: bool,
    shaping_scale: f32,
    // v3 additions:
    board_specs: Vec<BoardSpec>,  // cached per episode
}
```

Methods mirror v2 but call `write_v3_observation` and `compile_v3_action_row`:
- `reset_learners()` → obs shape `(num_envs, num_agents, V3_OBS_DIM)`
- `step_compile_train_seated()` → uses v3 action compiler
- `sample_random_opponent_actions_seated()` → random within v3 action space

### 4b. Export V3 Constants

```rust
m.add("V3_OBS_DIM", V3_OBS_DIM)?;
m.add("V3_MAX_NORMAL_PLANETS", V3_MAX_NORMAL_PLANETS)?;
m.add("V3_PLANET_FEATS", V3_PLANET_FEATS)?;
m.add("V3_GLOBAL_FEATS", V3_GLOBAL_FEATS)?;
m.add("V3_LAUNCH_CHOICES", V3_LAUNCH_CHOICES)?;
m.add("V3_SHIP_BUCKETS", V3_SHIP_BUCKETS)?;
m.add("V3_TARGET_INDEX_DIM", V3_TARGET_INDEX_DIM)?;
m.add("V3_ACTION_DIM", V3_ACTION_DIM)?;
m.add("V3_ACTION_LOGITS_PER_PLANET", V3_ACTION_LOGITS_PER_PLANET)?;
m.add("V3_PLAYER_FEATS", V3_PLAYER_FEATS)?;
m.add("V3_QUADRANT_FEATS", V3_QUADRANT_FEATS)?;
m.add("V3_BOARDSPEC_FEATS", V3_BOARDSPEC_FEATS)?;
m.add("V3_EXPANSION_FEATS", V3_EXPANSION_FEATS)?;
// ... etc
```

### 4c. Cross-Version Bridging

Add a method to `VectorizedOrbitWarsV3` that produces **v2-shaped observations** alongside v3 obs, so v2 opponents can act in a v3 training loop:

```rust
/// Returns both v3 obs (for learner) and v2 obs (for v2 opponents)
fn step_compile_train_seated_with_v2_opp_obs(...)
```

This avoids modifying the v2 `VectorizedOrbitWars` class at all.

### Files:
- **Modify**: `src/lib.rs` — add `mod env_v3;`, register `VectorizedOrbitWarsV3`, export v3 constants

---

## Phase 5: Rust Rule Agents (`src/rule_agents/`)

### 5a. Module Structure

```
src/
  rule_agents/
    mod.rs           -- RuleAgent trait + registry
    bleed_basic.rs   -- Port of bleed_001 core logic
    bleed_advanced.rs-- Port of bleed_03h (latest/strongest)
    greedy_expand.rs -- Fast greedy neutral grabber
    pressure.rs      -- Pressure/aggression agent
```

### 5b. RuleAgent Trait

```rust
pub trait RuleAgent: Send + Sync {
    fn act(&self, env: &OrbitEnv, player_id: i32, caches: &StepCaches) -> Vec<(usize, f64, f64)>;
    // Returns Vec<(source_planet_id, angle_radians, num_ships)>
    // NOT bound by ship buckets — computes exact amounts
}
```

Key advantage: these agents operate on `OrbitEnv` directly, using exact game state (planet positions, fleet trajectories, ship counts) without discretization through the NN action space. They compute precise angles and ship amounts.

### 5c. Integration with VectorizedOrbitWars(V3)

Add opponent mode "rust_rule_agent:bleed_basic" etc:

```rust
impl VectorizedOrbitWarsV3 {
    fn fill_rule_agent_actions(
        &self,
        agent_name: &str,
        env: &OrbitEnv,
        player_id: i32,
        out_buf: &mut [f64],
    ) {
        let agent = get_rule_agent(agent_name);
        let actions = agent.act(env, player_id, &caches);
        // Write directly to out_buf as (planet_id, angle, ships) triples
        // No bucket discretization needed
    }
}
```

### 5d. Porting Strategy

Port **bleed_001** first (simpler, well-documented) then **bleed_03h** (strongest). Key logic to port:
1. Safety projection (incoming fleet tracking, loss-turn prediction)
2. Candidate generation (neutral capture, enemy attack, defense, staging)
3. Scoring model (production gain, ship swing, exposure penalty, etc.)
4. Budget-constrained selection (locked/elastic/free ship pools)

The Rust ports should be **well-optimized**: avoid allocations in hot paths, use stack arrays for small fixed-size data, vectorize distance computations.

### 5e. PyO3 Exposure

Expose rule agents as callable opponents from Python:

```python
# In training:
opponent_fn = "rust_rule:bleed_basic"  # resolved by VectorizedOrbitWarsV3

# In tournament:
# Export a Python-callable wrapper for arena_core
orbit_wars_rs.rule_agent_act(env_state, player_id, agent_name) -> actions
```

### Files:
- **Create**: `src/rule_agents/mod.rs`, `src/rule_agents/bleed_basic.rs`, `src/rule_agents/bleed_advanced.rs`, `src/rule_agents/greedy_expand.rs`, `src/rule_agents/pressure.rs`
- **Modify**: `src/lib.rs` — add `mod rule_agents;`, expose rule agent functions

---

## Phase 6: Python V3 Environment Wrapper (`python_version/orbit_env_v3.py` — new file)

### 6a. V3 Constants (Python side)

```python
import orbit_wars_rs

V3_OBS_DIM = orbit_wars_rs.V3_OBS_DIM
V3_MAX_NORMAL_PLANETS = orbit_wars_rs.V3_MAX_NORMAL_PLANETS
V3_PLANET_FEATS = orbit_wars_rs.V3_PLANET_FEATS
V3_LAUNCH_CHOICES = orbit_wars_rs.V3_LAUNCH_CHOICES  # 3
V3_SHIP_BUCKETS = orbit_wars_rs.V3_SHIP_BUCKETS      # 5
V3_TARGET_INDEX_DIM = orbit_wars_rs.V3_TARGET_INDEX_DIM  # 88
V3_ACTION_CHANNELS = 3
V3_ACTION_DIM = orbit_wars_rs.V3_ACTION_DIM  # 132
V3_ACTION_LOGITS_PER_PLANET = orbit_wars_rs.V3_ACTION_LOGITS_PER_PLANET  # 96
```

### 6b. RustOrbitWarsVecEnvV3

Mirrors `RustOrbitWarsVecEnv` but uses `VectorizedOrbitWarsV3`:

```python
class RustOrbitWarsVecEnvV3(VecEnv):
    def __init__(self, num_envs, num_players=2, opponent_fn=None, ...):
        self._rust_env = orbit_wars_rs.VectorizedOrbitWarsV3(num_envs, num_players, ...)
        # observation_space shape = (V3_OBS_DIM,)
        # action_space = MultiDiscrete([V3_LAUNCH_CHOICES, V3_TARGET_INDEX_DIM, V3_SHIP_BUCKETS] * V3_MAX_NORMAL_PLANETS)
```

### 6c. V3 Action Masking

```python
def apply_action_masks_torch_v3(logits, obs):
    # Same structure as v2 but:
    # - launch logits have 3 choices (noop, target-mode, source-mode)
    # - ship buckets have 5 choices
    # - target masking unchanged (88-wide)
```

### 6d. V3 Action Distribution

```python
class OrbitWarsActionDistributionV3(Distribution):
    # launch_logits: (B, 44, 3)  — 3-way categorical
    # target_logits: (B, 44, 88) — unchanged
    # pct_logits:    (B, 44, 5)  — 5-way categorical
```

### 6e. Cross-Version Opponent Adapters

```python
class V2AsV3Opponent:
    """Wraps a v2 SB3Opponent to act in a v3 environment.
    
    Takes v2 obs (produced by the v3 env's bridging method),
    gets v2 actions, maps them to v3 action space:
      v2 launch 0 → v3 launch 0 (noop)
      v2 launch 1 → v3 launch 2 (source-mode)
      v2 bucket 0-3 → v3 bucket 1-4 (25%→25%, 50%→50%, 75%→75%, 100%→100%)
    """

class V3AsV2Opponent:
    """Wraps a v3 model to act in a v2 environment (for tournament cross-eval)."""
```

### Files:
- **Create**: `python_version/orbit_env_v3.py`

---

## Phase 7: V3 Policy Architecture (`python_version/orbit_env_v3.py`)

### 7a. EntityTransformerExtractorV3

Token layout:

```
[CLS (1) | mine planets (44) | enemy planets (44) | players (4) | quadrants (4) | board (1) | expansion (8)]
Total: 106 tokens
```

```python
class EntityTransformerExtractorV3(BaseFeaturesExtractor):
    def __init__(self, observation_space, d_model=64, nhead=4, num_layers=3, dropout=0.0):
        # Projections for each token type:
        self.planet_proj = nn.Linear(V3_PLANET_FEATS, d_model)
        self.player_proj = nn.Linear(V3_PLAYER_FEATS, d_model)
        self.quadrant_proj = nn.Linear(V3_QUADRANT_FEATS, d_model)
        self.board_proj = nn.Linear(V3_BOARDSPEC_FEATS, d_model)
        self.expansion_proj = nn.Linear(V3_EXPANSION_FEATS, d_model)
        self.globals_proj = nn.Linear(V3_GLOBAL_FEATS, d_model)

        # Embeddings:
        self.side_embed = nn.Embedding(2, d_model)           # mine vs enemy
        self.token_type_embed = nn.Embedding(6, d_model)     # planet/player/quadrant/board/expansion/cls
        self.owner_relation_embed = nn.Embedding(5, d_model) # self/neutral/cw/ccw/diag
        self.quadrant_embed = nn.Embedding(4, d_model)       # home/cw/ccw/diag

        # Optional cluster embeddings for BoardSpec:
        self.economy_cluster_embed = nn.Embedding(4, d_model)
        self.orbit_cluster_embed = nn.Embedding(4, d_model)
        self.spatial_cluster_embed = nn.Embedding(4, d_model)

        # Transformer
        self.transformer = TransformerEncoder(...)

    def forward(self, obs):
        # Parse obs into blocks by offset
        # Build tokens with type-specific projections + embeddings
        # Build padding mask (active flags for planets, expansion candidates)
        # Run transformer
        # Return [all_planet_tokens (88*d) | cls_token (d)]
```

### 7b. _PerPlanetActionNetV3

```python
class _PerPlanetActionNetV3(nn.Module):
    def __init__(self, d_model):
        # launch_net: Linear → ReLU → Linear(d_model → 3)  # 3-way
        # ship_pct_net: Linear → ReLU → Linear(d_model → 5)  # 5-way
        # q_proj, k_proj for target attention (unchanged structure)

    def forward(self, x):
        # mine tokens → launch_logits (B, 44, 3)
        # mine tokens → ship_pct_logits (B, 44, 5)
        # q(mine) @ k(all)^T → target_logits (B, 44, 88)
        # cat → (B, 44, 96) → flatten
```

### 7c. OrbitWarsTransformerPolicyV3

```python
class OrbitWarsTransformerPolicyV3(ActorCriticPolicy):
    # Same structure as v2, but references V3 extractor, V3 action net, V3 distribution
    # Completely separate class — no inheritance from v2 policy
```

### 7d. SB3OpponentV3

```python
class SB3OpponentV3:
    """Loads v3 PPO checkpoints. Uses OrbitWarsTransformerPolicyV3 as policy_class."""
    def _lazy_load(self):
        self._model = PPO.load(
            self.model_path,
            custom_objects={"policy_class": OrbitWarsTransformerPolicyV3, ...}
        )
```

### Files:
- **Modify**: `python_version/orbit_env_v3.py` — add all v3 policy classes

---

## Phase 8: V3 Training Script (`python_version/train_v3.py` — new file)

### 8a. Checkpoint Directory Structure

```
checkpoints/
  v2/          # symlink or copy of rl/checkpoints/training_stage_1/
  v3/          # all v3 checkpoints go here
    smoke_v3_01__0.zip
    smoke_v3_01__1.zip
    ...
```

### 8b. Training Script

```python
# train_v3.py — v3 self-play with v2 opponent bootstrapping

PHASES = [
    {
        "name": "Phase 1 — Bootstrap vs v2 + rules",
        "gen_count": 8,
        "opponents": [
            {"type": "v2_checkpoint", "path": "checkpoints/v2/smoke10a__20.zip", "weight": 0.4},
            {"type": "rust_rule", "name": "bleed_basic", "weight": 0.3},
            {"type": "rust_rule", "name": "bleed_advanced", "weight": 0.3},
        ],
        "num_players": 2,
    },
    # ... progressive phases mixing v2 opponents, rust rule agents, and v3 self-play
]
```

### 8c. Opponent Resolution for V3

```python
def resolve_v3_opponent(spec):
    if spec["type"] == "v2_checkpoint":
        return V2AsV3Opponent(spec["path"])
    elif spec["type"] == "v3_checkpoint":
        return SB3OpponentV3(spec["path"])
    elif spec["type"] == "rust_rule":
        return RustRuleOpponent(spec["name"])  # calls into orbit_wars_rs
    ...
```

### Files:
- **Create**: `python_version/train_v3.py`

---

## Phase 9: Tournament Integration

### 9a. V3 Support in Arena

The existing `test_agents_v2/arena_core.py` uses the pure-Python game engine. For v3 models to participate:

Option A: Add v3 competitor resolution to arena_core that loads v3 checkpoints with `OrbitWarsTransformerPolicyV3`.

Option B: Create `test_agents_v3/` that can run v2-vs-v3 cross-matches using the Rust engine.

**Recommended**: Option A (extend arena_core) since the arena already handles different agent types via the `Competitor` class.

```python
# In arena_core.py resolve_competitor():
if spec.endswith(".v3.zip"):
    return Competitor(agent=V3PolicyAgent(spec), kind="v3_model", ...)
```

### 9b. Rust Rule Agents in Tournament

```python
# New competitor type for Rust rule agents
class RustRuleCompetitor:
    def act(self, obs, game_seed, turn):
        # Convert Python game obs → Rust env state
        # Call orbit_wars_rs.rule_agent_act(state, player_id, agent_name)
        # Return actions
```

### Files:
- **Modify**: `test_agents_v2/arena_core.py` — add v3 and rust-rule competitor types

---

## Phase 10: Documentation — SPACES-V3.md

Create `SPACES-V3.md` at the repo root documenting:
1. V3 observation layout (all blocks, all features, all normalization rules)
2. V3 action space (target-mode vs source-mode, all bucket definitions)
3. Token layout for transformer
4. Cross-version compatibility notes
5. Checkpoint versioning scheme

### Files:
- **Create**: `SPACES-V3.md`

---

## Phase 11: Build & Verification

### 11a. Rust compilation
```bash
cargo build --release
```
Verify that v2 functionality is completely unaffected (run existing tests).

### 11b. Python import test
```python
import orbit_wars_rs
print(orbit_wars_rs.V3_OBS_DIM)
env = orbit_wars_rs.VectorizedOrbitWarsV3(4, 2)
# verify obs shapes, action shapes
```

### 11c. V3 environment smoke test
```python
from orbit_env_v3 import RustOrbitWarsVecEnvV3
env = RustOrbitWarsVecEnvV3(4, num_players=2)
obs = env.reset()
assert obs["obs"].shape == (4, V3_OBS_DIM)
# random actions, step, verify shapes
```

### 11d. V3 policy smoke test
```python
from orbit_env_v3 import OrbitWarsTransformerPolicyV3
# create policy, forward pass with random obs, verify output shapes
```

### 11e. Cross-version opponent test
```python
# Load v2 checkpoint as v3 opponent
opp = V2AsV3Opponent("checkpoints/v2/smoke10a__20.zip")
# Run 10 episodes, verify no crashes
```

### 11f. Rust rule agent test
```python
# Call rust rule agent, verify it produces valid actions
actions = orbit_wars_rs.rule_agent_act(env_state, 0, "bleed_basic")
# Verify actions are legal
```

### 11g. V2 regression test
```python
# Load v2 env, v2 policy, run existing training for 100 steps
# Verify identical behavior to before any changes
```

---

## Implementation Order Summary

| Order | Phase | Effort | Dependencies |
|------:|-------|--------|-------------|
| 1 | Phase 1: V3 Rust constants & types | Medium | None |
| 2 | Phase 2: Board spec & cluster model | Medium | Phase 1 |
| 3 | Phase 3: Player/quadrant/expansion caches | Large | Phase 1 |
| 4 | Phase 4: V3 PyO3 bindings | Medium | Phases 1-3 |
| 5 | Phase 5: Rust rule agents | Large | Phase 1 (parallel with 2-3) |
| 6 | Phase 6: Python V3 env wrapper | Medium | Phase 4 |
| 7 | Phase 7: V3 policy architecture | Large | Phase 6 |
| 8 | Phase 8: V3 training script | Medium | Phases 6-7 |
| 9 | Phase 9: Tournament integration | Small | Phases 6-7 |
| 10 | Phase 10: SPACES-V3.md | Small | All above |
| 11 | Phase 11: Build & verification | Medium | All above |

Phases 2, 3, and 5 can be worked in parallel since they're independent Rust modules.

---

## Critical Files Summary

| File | Action | Purpose |
|------|--------|---------|
| `src/env_v3.rs` | **Create** | V3 constants, obs writer, action compiler, V3StepCaches |
| `src/rule_agents/mod.rs` | **Create** | RuleAgent trait, registry, common utils |
| `src/rule_agents/bleed_basic.rs` | **Create** | Port of bleed_001 |
| `src/rule_agents/bleed_advanced.rs` | **Create** | Port of bleed_03h |
| `src/rule_agents/greedy_expand.rs` | **Create** | Fast greedy neutral grabber |
| `src/rule_agents/pressure.rs` | **Create** | Aggression-focused agent |
| `src/lib.rs` | **Modify** | Add mod declarations, VectorizedOrbitWarsV3, v3 constants |
| `python_version/orbit_env_v3.py` | **Create** | V3 env wrapper, policy, distribution, opponents |
| `python_version/train_v3.py` | **Create** | V3 training script |
| `board_analysis/export_centroids.py` | **Create** | Extract cluster centroids for Rust |
| `test_agents_v2/arena_core.py` | **Modify** | Add v3 + rust-rule competitor types |
| `SPACES-V3.md` | **Create** | V3 spec documentation |
| `src/env.rs` | **Read-only** | V2 engine — never modified |
| `python_version/orbit_env.py` | **Read-only** | V2 Python — never modified |