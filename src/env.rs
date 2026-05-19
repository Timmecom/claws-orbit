use crate::gen::CometRng;
use crate::gen::{generate_comet_paths, generate_planets, InitRng};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Pre-allocated scratch buffers for allocation-free rollout stepping.
// One `RolloutScratch` per Rayon worker thread (held in thread_local storage).
// ---------------------------------------------------------------------------
pub struct RolloutScratch {
    /// (old_x, old_y, new_x, new_y, check) per planet slot
    pub planet_paths: Vec<(f64, f64, f64, f64, bool)>,
    /// (old_x, old_y, new_x, new_y) per fleet — reused every step
    pub new_positions: Vec<(f64, f64, f64, f64)>,
    /// Removal flags per fleet — reused every step
    pub removed: Vec<bool>,
    /// combat_arrivals[planet_slot] = (owner, ships) pairs that arrived this step
    /// Inner Vecs are cleared (not freed) each step — capacity accumulates.
    pub combat_arrivals: Vec<Vec<(i32, f64)>>,
    /// Reusable buffer for expired-comet planet IDs (usually empty)
    pub expired_pids: Vec<usize>,
}

impl RolloutScratch {
    pub fn new() -> Self {
        let cap = MAX_PLANETS + 12; // extra room for spawned comets
        RolloutScratch {
            planet_paths: Vec::with_capacity(cap),
            new_positions: Vec::with_capacity(MAX_FLEETS),
            removed: vec![false; MAX_FLEETS],
            combat_arrivals: (0..cap).map(|_| Vec::with_capacity(4)).collect(),
            expired_pids: Vec::new(),
        }
    }

    /// Grow `combat_arrivals` if more planet slots are needed (rare: comet spawn).
    #[inline]
    fn ensure_combat_slots(&mut self, n: usize) {
        while self.combat_arrivals.len() < n {
            self.combat_arrivals.push(Vec::with_capacity(4));
        }
    }
}

pub const BOARD_SIZE: f64 = 100.0;
pub const CENTER: f64 = 50.0;
pub const SUN_RADIUS: f64 = 10.0;
pub const ROTATION_RADIUS_LIMIT: f64 = 50.0;
pub const COMET_RADIUS: f64 = 1.0;
pub const COMET_PRODUCTION: f64 = 1.0;
pub const PLANET_CLEARANCE: f64 = 7.0;
pub const COMET_SPAWN_STEPS: [usize; 5] = [50, 150, 250, 350, 450];

pub const EPISODE_STEPS: usize = 500;
pub const SHIP_SPEED: f64 = 6.0;
pub const COMET_SPEED: f64 = 4.0;

pub const MAX_PLANETS: usize = 44;
pub const MAX_FLEETS: usize = 200;
pub const MAX_ACTIONS: usize = MAX_PLANETS;

// New observation schema (v2): two ownership-aware planet blocks + globals.
// All values normalized to [-1, 1]. Fleet block dropped — fleet info collapses
// into per-planet inbound counts and global active-launches.
pub const PLANET_FEATS: usize = 33;
pub const GLOBAL_FEATS: usize = 25;
pub const TARGET_INDEX_DIM: usize = 2 * MAX_PLANETS; // unified mine + enemy target table (88)
pub const MY_PLANET_BLOCK: usize = MAX_PLANETS * PLANET_FEATS; // 1452
pub const ENEMY_PLANET_BLOCK: usize = MAX_PLANETS * PLANET_FEATS; // 1452
pub const OBS_DIM: usize = MY_PLANET_BLOCK + ENEMY_PLANET_BLOCK + GLOBAL_FEATS; // 2929
pub const ACTION_DIM: usize = MAX_ACTIONS * 3;

// Local fleet density radii (per-planet features).
pub const NEAR_RADIUS: f64 = 10.0;
pub const MID_RADIUS: f64 = 25.0;
pub const MAX_TOTAL_PROD: f64 = 204.0;
const INBOUND_CLIP: u32 = 10;
const NEAR_COUNT_CLIP: u32 = 15;
const MID_COUNT_CLIP: u32 = 50;

// Inbound-fleet trajectory simulation horizon (steps). Used by `fleet_will_hit`.
const INBOUND_HORIZON: i32 = 120;

/// Per-step shared caches consumed by every observation write for an env.
///
/// Computing these once per step (vs. once per agent per obs slot) collapses
/// the dominant per-step cost: the original implementation re-ran a fleet ×
/// planet trajectory simulation inside every per-agent obs call (4× per env),
/// each with an O(P × F × INBOUND_HORIZON) inner loop calling
/// `predict_target_pos` (trig + comet path lookup). The prepass below
/// transposes the loop order: planet positions over time are computed once
/// (O(P × T) trig calls), then each fleet walks its trajectory checking
/// against all planets at each t (O(F × T × P) cheap squared-distance ops).
/// Net reduction in expensive trig work: ~F× (typically 30–80 in mid-game).
///
/// Owner index 4 holds neutral / out-of-range fleets; the original logic
/// counted any non-self owner as "enemy" (including neutral), preserved here.
pub struct StepCaches {
    // ---- per-planet ----
    /// `inbound[planet_idx][owner_idx]` = number of fleets owned by `owner_idx`
    /// whose straight-line trajectory will intersect `planets[planet_idx]`
    /// within `INBOUND_HORIZON` steps, before exiting the board or hitting
    /// the sun. Slot 4 holds neutral (owner < 0) / out-of-range fleets.
    pub inbound: Vec<[u32; 5]>,
    /// `n_near[planet_idx]` = current count of fleets within `NEAR_RADIUS`.
    pub n_near: Vec<u32>,
    /// `n_mid[planet_idx]` = current count of fleets within `MID_RADIUS`.
    pub n_mid: Vec<u32>,

    // ---- per-player partitions (Fix 2) ----
    //
    // Each seat sees the same mine/enemy slot contract after the D2
    // canonicalization. We therefore sort the per-player partitions by the
    // learner-frame transformed INITIAL coordinates `(init_x, init_y)` once
    // per step, with `planet.id` as the final tie-breaker for stability.
    //
    /// `mine[p]` = planet indices owned by player `p`, in seat-canonical order.
    pub mine: [Vec<usize>; 4],
    /// `enemy[p]` = planet indices NOT owned by player `p` (includes neutral),
    /// in seat-canonical order. Used by both the unified target table packing
    /// and `compile_nn_action_row`.
    pub enemy: [Vec<usize>; 4],

    // ---- per-player aggregates (Fix 4) ----
    /// Ships on planets PLUS in-flight fleet ships, per player slot 0..4.
    pub ships_per: [f64; 4],
    /// Sum of `production` across owned planets, per player.
    pub prod_per: [f64; 4],
    /// Number of owned planets, per player.
    pub planet_count_per: [u32; 4],
    /// Number of in-flight fleets, per player.
    pub fleet_count_per: [u32; 4],

    // ---- player-invariant aggregates ----
    pub max_prod: f64,
    pub total_planet_ships: f64,
    pub total_in_flight_ships: f64,
    pub mean_prod: f64,
    pub total_planet_count: u32,
    pub total_prod_all: f64,
    /// `(total_planet_ships + total_in_flight_ships).max(1.0)` — used
    /// throughout the obs writer's per-planet ship-share normalization.
    pub total_ships: f64,
    pub neutral_planets: u32,
    /// `nearest_mine[planet_idx][player_idx]` = index in `self.planets` of the
    /// nearest planet owned by `player_idx`, or `usize::MAX` if none exist.
    pub nearest_mine: Vec<[usize; 4]>,
}

impl StepCaches {
    /// Cheap empty marker for the no-planets case (no allocation).
    #[inline(always)]
    pub fn empty() -> Self {
        Self {
            inbound: Vec::new(),
            n_near: Vec::new(),
            n_mid: Vec::new(),
            mine: [const { Vec::new() }; 4],
            enemy: [const { Vec::new() }; 4],
            ships_per: [0.0; 4],
            prod_per: [0.0; 4],
            planet_count_per: [0; 4],
            fleet_count_per: [0; 4],
            max_prod: 1e-6,
            total_planet_ships: 0.0,
            total_in_flight_ships: 0.0,
            mean_prod: 0.0,
            total_planet_count: 0,
            total_prod_all: 0.0,
            total_ships: 1.0,
            neutral_planets: 0,
            nearest_mine: Vec::new(),
        }
    }
}

// Reward-shaping constants (potential-based, Ng et al. 1999).
pub const SHAPING_SCALE: f32 = 0.002; // Changed from 0.2
// Discount factor used by the potential-based shaping term `F = γΦ' − Φ`.
// MUST equal the PPO discount applied by the Python trainer (currently
// 0.995 in `train_self_play_aut.py`) so the Ng/Harada/Russell (1999)
// policy-invariance guarantee holds exactly. If you change one, change both.
pub const SHAPING_GAMMA: f32 = 0.995;
pub const INVALID_PENALTY: f32 = 0.001; // Changed from 0.01
pub const REWARD_CLIP: f32 = 1.05; // Changed from 1.2
pub const TERMINAL_WIN: f32 = 1.0;
pub const TERMINAL_LOSS: f32 = -1.0;

#[derive(Clone, Debug)]
pub struct Planet {
    pub id: usize,
    pub owner: i32,
    pub x: f64,
    pub y: f64,
    pub radius: f64,
    pub ships: f64,
    pub production: f64,
    pub init_x: f64,
    pub init_y: f64,
    pub is_comet: bool,
    pub vx: f64,
    pub vy: f64,
}

#[derive(Clone, Debug)]
pub struct Fleet {
    pub id: usize,
    pub owner: i32,
    pub x: f64,
    pub y: f64,
    pub angle: f64,
    pub from_planet_id: usize,
    pub ships: f64,
}

#[derive(Clone, Debug)]
pub struct CometGroup {
    pub planet_ids: Vec<usize>,
    pub paths: Vec<Vec<(f64, f64)>>,
    pub path_index: i64, // starts at -1
}

#[derive(Clone)]
pub struct OrbitEnv {
    pub planets: Vec<Planet>,
    pub initial_planets: Vec<(usize, i32, f64, f64, f64, f64, f64)>,
    pub fleets: Vec<Fleet>,
    pub comets: Vec<CometGroup>,
    pub next_fleet_id: usize,
    pub next_planet_id: usize,
    pub step_count: usize,
    pub angular_velocity: f64,
    pub num_agents: usize,
    pub episode_seed: u64,
    pub next_reset_seed: u64,
    /// Separate RNG for opponent action sampling so that draws from
    /// `fill_random_opp_actions` do not advance the env's physics RNG
    /// (which controls comet spawn ships, etc.).
    pub opp_rng: ChaCha8Rng,
    pub done: bool,
    pub rewards: Vec<f32>,
    /// Per-agent potential at the *start* of the next step (i.e., the value of
    /// Φ(s) the shaping reward should subtract from γΦ(s')). Updated in
    /// `step_compile` after each step and re-initialized on `reset`.
    pub phi_prev: Vec<f64>,
    pub prod_per_planet_initial: f64,
}

// ---------- inline obs-normalization helpers ----------
//
// All observation values land in [-1, 1] for downstream tanh-friendly encoders.

/// Map a value already in [0, 1] to [-1, 1] via 2x − 1.
#[inline(always)]
fn b_norm(v: f32) -> f32 {
    2.0 * v - 1.0
}

/// Map a boolean to {-1, +1}.
#[inline(always)]
fn bin_norm(v: bool) -> f32 {
    if v {
        1.0
    } else {
        -1.0
    }
}

#[inline(always)]
fn seat_relative_owners(num_agents: usize, p_idx: usize) -> (i32, i32, i32) {
    if num_agents == 2 {
        if p_idx == 0 {
            (-1_i32, -1_i32, 1_i32)
        } else {
            (-1, -1, 0)
        }
    } else {
        match p_idx {
            0 => (2, 1, 3),
            1 => (0, 3, 2),
            2 => (3, 0, 1),
            3 => (1, 2, 0),
            _ => (-1, -1, -1),
        }
    }
}

#[inline(always)]
fn seat_canonical_transform(num_agents: usize, p_idx: usize) -> (f64, f64, f64, f64, f64, f64) {
    if num_agents == 2 {
        if p_idx == 0 {
            (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        } else {
            (-1.0, 0.0, 0.0, -1.0, BOARD_SIZE, BOARD_SIZE)
        }
    } else {
        match p_idx {
            0 => (1.0, 0.0, 0.0, 1.0, 0.0, 0.0),
            1 => (0.0, 1.0, -1.0, 0.0, 0.0, BOARD_SIZE),
            2 => (0.0, -1.0, 1.0, 0.0, BOARD_SIZE, 0.0),
            3 => (-1.0, 0.0, 0.0, -1.0, BOARD_SIZE, BOARD_SIZE),
            _ => (1.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        }
    }
}

#[inline(always)]
fn enemy_owner_norm(num_agents: usize, p_idx: usize, owner: i32) -> f32 {
    if owner < 0 {
        return -1.0;
    }
    let (cw_p, ccw_p, diag_p) = seat_relative_owners(num_agents, p_idx);
    if owner == cw_p {
        -1.0 / 3.0
    } else if owner == ccw_p {
        1.0 / 3.0
    } else if owner == diag_p {
        1.0
    } else {
        -1.0
    }
}

/// Map an absolute coordinate to a centered, half-board-normalized signed
/// value clamped into [-1, 1]. Edge values (≥ board edge) saturate to ±1.
#[inline(always)]
fn rot_norm(p: f64, c: f64, board_half: f64) -> f32 {
    (((p - c) / board_half) as f32).clamp(-1.0, 1.0)
}

#[inline(always)]
pub(crate) fn fleet_speed(ships: f64) -> f64 {
    let s = ships.max(1.0);
    (1.0 + (SHIP_SPEED - 1.0) * (s.ln() / 1000f64.ln()).powf(1.5))
        .min(SHIP_SPEED)
        .max(1.0)
}

#[inline(always)]
pub(crate) fn point_segment_dist_sq(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let dx = bx - ax;
    let dy = by - ay;
    let l2 = dx * dx + dy * dy;
    if l2 == 0.0 {
        let ex = px - ax;
        let ey = py - ay;
        return ex * ex + ey * ey;
    }
    let mut t = ((px - ax) * dx + (py - ay) * dy) / l2;
    if t < 0.0 {
        t = 0.0;
    } else if t > 1.0 {
        t = 1.0;
    }
    let proj_x = ax + t * dx;
    let proj_y = ay + t * dy;
    let ex = px - proj_x;
    let ey = py - proj_y;
    ex * ex + ey * ey
}

#[inline(always)]
pub(crate) fn swept_pair_hit(
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
    p0x: f64,
    p0y: f64,
    p1x: f64,
    p1y: f64,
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

struct PyRandomRng {
    mt: [u32; 624],
    index: usize,
}

impl PyRandomRng {
    fn init_genrand(seed: u32) -> ([u32; 624], usize) {
        let mut mt = [0u32; 624];
        mt[0] = seed;
        for i in 1..624 {
            let prev = mt[i - 1];
            mt[i] = 1812433253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        (mt, 624)
    }

    fn init_by_array(init_key: &[u32]) -> Self {
        let (mut mt, index) = Self::init_genrand(19650218u32);
        let mut i = 1usize;
        let mut j = 0usize;
        let mut k = 624usize.max(init_key.len());
        while k > 0 {
            let prev = mt[i - 1];
            let mix = (prev ^ (prev >> 30)).wrapping_mul(1664525u32);
            mt[i] = (mt[i] ^ mix)
                .wrapping_add(init_key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= 624 {
                mt[0] = mt[623];
                i = 1;
            }
            if j >= init_key.len() {
                j = 0;
            }
            k -= 1;
        }
        k = 623;
        while k > 0 {
            let prev = mt[i - 1];
            let mix = (prev ^ (prev >> 30)).wrapping_mul(1566083941u32);
            mt[i] = (mt[i] ^ mix).wrapping_sub(i as u32);
            i += 1;
            if i >= 624 {
                mt[0] = mt[623];
                i = 1;
            }
            k -= 1;
        }
        mt[0] = 0x8000_0000;
        Self { mt, index }
    }

    fn from_seed_u64(seed: u64) -> Self {
        let bits = 64usize.saturating_sub(seed.leading_zeros() as usize);
        let keyused = if bits == 0 { 1 } else { (bits - 1) / 32 + 1 };
        let mut key = [0u32; 2];
        key[0] = seed as u32;
        if keyused > 1 {
            key[1] = (seed >> 32) as u32;
        }
        Self::init_by_array(&key[..keyused])
    }

    fn from_seed_string(seed: &str) -> PyResult<Self> {
        Python::with_gil(|py| {
            let random_mod = py.import("random")?;
            let rng = random_mod.getattr("Random")?.call1((seed,))?;
            let state = rng.call_method0("getstate")?;
            let inner = state.get_item(1)?.downcast::<PyTuple>()?;
            let mut mt = [0u32; 624];
            for (idx, slot) in mt.iter_mut().enumerate() {
                *slot = inner.get_item(idx)?.extract::<u32>()?;
            }
            let index = inner.get_item(624)?.extract::<usize>()?;
            Ok(Self { mt, index })
        })
    }

    #[inline]
    fn twist(&mut self) {
        const N: usize = 624;
        const M: usize = 397;
        const MATRIX_A: u32 = 0x9908_b0df;
        const UPPER_MASK: u32 = 0x8000_0000;
        const LOWER_MASK: u32 = 0x7fff_ffff;

        for kk in 0..(N - M) {
            let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk + 1] & LOWER_MASK);
            self.mt[kk] = self.mt[kk + M] ^ (y >> 1) ^ if (y & 1) != 0 { MATRIX_A } else { 0 };
        }
        for kk in (N - M)..(N - 1) {
            let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk + 1] & LOWER_MASK);
            self.mt[kk] = self.mt[kk + M - N] ^ (y >> 1) ^ if (y & 1) != 0 { MATRIX_A } else { 0 };
        }
        let y = (self.mt[N - 1] & UPPER_MASK) | (self.mt[0] & LOWER_MASK);
        self.mt[N - 1] = self.mt[M - 1] ^ (y >> 1) ^ if (y & 1) != 0 { MATRIX_A } else { 0 };
        self.index = 0;
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            self.twist();
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    #[inline]
    fn random_f64(&mut self) -> f64 {
        let a = (self.next_u32() >> 5) as u64;
        let b = (self.next_u32() >> 6) as u64;
        ((a << 26) + b) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    #[inline]
    fn getrandbits(&mut self, k: u32) -> u32 {
        debug_assert!((1..=32).contains(&k));
        self.next_u32() >> (32 - k)
    }

    #[inline]
    fn randbelow(&mut self, n: u32) -> u32 {
        debug_assert!(n > 0);
        let k = u32::BITS - n.leading_zeros();
        loop {
            let r = self.getrandbits(k);
            if r < n {
                return r;
            }
        }
    }

    #[inline]
    fn randint_inclusive(&mut self, low: u32, high: u32) -> u32 {
        low + self.randbelow(high - low + 1)
    }
}

impl CometRng for PyRandomRng {
    fn uniform_f64(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.random_f64()
    }
}

impl InitRng for PyRandomRng {
    fn uniform_f64(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.random_f64()
    }

    fn randint_inclusive(&mut self, low: u32, high: u32) -> u32 {
        PyRandomRng::randint_inclusive(self, low, high)
    }
}

impl OrbitEnv {
    pub fn new(seed: u64, num_agents: usize) -> Self {
        let mut env = Self {
            planets: Vec::with_capacity(MAX_PLANETS),
            initial_planets: Vec::with_capacity(MAX_PLANETS),
            fleets: Vec::with_capacity(MAX_FLEETS),
            comets: Vec::new(),
            next_fleet_id: 0,
            next_planet_id: 0,
            step_count: 0,
            angular_velocity: 0.0,
            num_agents,
            episode_seed: seed,
            next_reset_seed: seed,
            opp_rng: ChaCha8Rng::seed_from_u64(seed.wrapping_add(0x9e3779b97f4a7c15)),
            done: false,
            rewards: vec![0.0; num_agents],
            phi_prev: vec![0.0; num_agents],
            prod_per_planet_initial: 0.0,
        };
        env.reset_internal();
        env
    }

    pub fn reset(&mut self) {
        self.reset_internal();
    }

    fn reset_internal(&mut self) {
        self.planets.clear();
        self.initial_planets.clear();
        self.fleets.clear();
        self.comets.clear();
        self.next_fleet_id = 0;
        self.step_count = 0;
        self.done = false;
        self.rewards.iter_mut().for_each(|r| *r = 0.0);

        self.episode_seed = self.next_reset_seed;
        self.next_reset_seed = self
            .next_reset_seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.opp_rng =
            ChaCha8Rng::seed_from_u64(self.episode_seed.wrapping_add(0x9e3779b97f4a7c15));

        let mut init_rng = PyRandomRng::from_seed_u64(self.episode_seed);
        self.angular_velocity = InitRng::uniform_f64(&mut init_rng, 0.025, 0.05);
        generate_planets(&mut self.planets, &mut init_rng);
        self.initial_planets = self
            .planets
            .iter()
            .map(|p| (p.id, p.owner, p.x, p.y, p.radius, p.ships, p.production))
            .collect();
        self.next_planet_id = self.planets.iter().map(|p| p.id + 1).max().unwrap_or(0);
        self.prod_per_planet_initial = if self.planets.is_empty() {
            0.0
        } else {
            self.planets.iter().map(|p| p.production).sum::<f64>() / self.planets.len() as f64
        };

        // Assign home planets
        let num_groups = self.planets.len() / 4;
        if num_groups > 0 {
            let home_group = init_rng.randint_inclusive(0, num_groups as u32 - 1) as usize;
            let base = home_group * 4;

            if self.num_agents == 2 {
                self.planets[base].owner = 0;
                self.planets[base].ships = 10.0;
                self.planets[base + 3].owner = 1;
                self.planets[base + 3].ships = 10.0;
            } else if self.num_agents == 4 {
                for j in 0..4 {
                    self.planets[base + j].owner = j as i32;
                    self.planets[base + j].ships = 10.0;
                }
            }
        }

        // Initialize per-agent potentials so the first step's shaping term
        // (γΦ' − Φ) compares against the actual starting state, not zero.
        for p in 0..self.num_agents {
            self.phi_prev[p] = self.potential(p as i32);
        }
    }

    /// Apply an action slice (shape: MAX_ACTIONS * 3) for a given player.
    /// action entries: [from_planet_id, angle, ships]. from_planet_id < 0 or ships <= 0 ignored.
    fn apply_action(&mut self, player_id: i32, action: &[f64]) {
        for chunk in action.chunks_exact(3) {
            let from_id_f = chunk[0];
            let angle = chunk[1];
            let ships_req = chunk[2];
            if from_id_f < 0.0 || ships_req <= 0.0 {
                continue;
            }
            let ships_i = ships_req as i64;
            if ships_i <= 0 {
                continue;
            }
            let ships_f = ships_i as f64;
            let fid = from_id_f as usize;

            let planet_idx = self.planets.iter().position(|p| p.id == fid);
            let idx = match planet_idx {
                Some(i) => i,
                None => continue,
            };
            let (owner, ships_avail, px, py, pr) = {
                let p = &self.planets[idx];
                (p.owner, p.ships, p.x, p.y, p.radius)
            };
            if owner != player_id || ships_avail < ships_f {
                continue;
            }
            self.planets[idx].ships -= ships_f;
            let start_x = px + angle.cos() * (pr + 0.1);
            let start_y = py + angle.sin() * (pr + 0.1);
            self.fleets.push(Fleet {
                id: self.next_fleet_id,
                owner: player_id,
                x: start_x,
                y: start_y,
                angle,
                from_planet_id: fid,
                ships: ships_f,
            });
            self.next_fleet_id += 1;
        }
    }

    /// Run one full interpreter step given per-player actions.
    /// `actions_by_player[i]` is a slice of length MAX_ACTIONS*3.
    pub fn step(&mut self, actions_by_player: &[&[f64]]) {
        if self.done {
            return;
        }

        // Remove expired comets (pre-launch)
        self.remove_expired_comets();

        // Spawn comets. Python interpreter: if (step + 1) in COMET_SPAWN_STEPS,
        // where step == self.step_count + 1 at this point in the Rust step.
        let spawn_step = self.step_count + 2;
        if COMET_SPAWN_STEPS.contains(&spawn_step) {
            self.spawn_comets(spawn_step);
        }

        // 0. Fleet launch
        for i in 0..self.num_agents.min(actions_by_player.len()) {
            let act: &[f64] = actions_by_player[i];
            self.apply_action(i as i32, act);
        }

        // 1. Production
        for p in self.planets.iter_mut() {
            if p.owner != -1 {
                p.ships += p.production;
            }
        }

        // 2. Pre-compute planet end-of-tick positions
        let step_num = self.step_count + 1;
        let angular_velocity = self.angular_velocity;

        let mut planet_paths: Vec<(f64, f64, f64, f64, bool)> =
            Vec::with_capacity(self.planets.len());
        for planet in &self.planets {
            if planet.is_comet {
                planet_paths.push((planet.x, planet.y, planet.x, planet.y, false));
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

        // 2. Fleet Movement + collision
        let max_speed = SHIP_SPEED;
        let log_1000 = 1000f64.ln();
        // combat_lists: map planet_id -> Vec<Fleet>
        let mut combat_lists: HashMap<usize, Vec<Fleet>> = HashMap::new();
        for p in &self.planets {
            combat_lists.insert(p.id, Vec::new());
        }

        // First pass: compute new positions + handle planet/bounds/sun collisions
        let n_fleets = self.fleets.len();
        let mut removed = vec![false; n_fleets];
        if n_fleets > 0 {
            // Clone old positions to preserve for sweep sets
            let mut new_positions: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(n_fleets); // old_x, old_y, new_x, new_y
            for f in self.fleets.iter_mut() {
                let ships_arr = f.ships;
                let speed_raw = 1.0 + (max_speed - 1.0) * (ships_arr.ln() / log_1000).powf(1.5);
                // Legal fleets always have ships >= 1, so Python's formula is
                // already >= 1.0 in the live domain; this lower clamp is
                // defensive and should be a semantic no-op.
                let speed = speed_raw.min(max_speed).max(1.0);
                let old_x = f.x;
                let old_y = f.y;
                let nx = old_x + f.angle.cos() * speed;
                let ny = old_y + f.angle.sin() * speed;
                f.x = nx;
                f.y = ny;
                new_positions.push((old_x, old_y, nx, ny));
            }

            for i in 0..n_fleets {
                let (old_x, old_y, nx, ny) = new_positions[i];
                let fleet_clone = self.fleets[i].clone();

                // Check planet collisions first so fast fleets that would
                // overshoot the board or cross the sun still resolve combat
                // against any planet they intersect along the way.
                let mut hit_planet_id: Option<usize> = None;
                for (pi, p) in self.planets.iter().enumerate() {
                    let (p0x, p0y, p1x, p1y, check) = planet_paths[pi];
                    if !check {
                        continue;
                    }
                    if swept_pair_hit(old_x, old_y, nx, ny, p0x, p0y, p1x, p1y, p.radius) {
                        hit_planet_id = Some(p.id);
                        break;
                    }
                }
                if let Some(pid) = hit_planet_id {
                    if let Some(list) = combat_lists.get_mut(&pid) {
                        list.push(fleet_clone);
                    }
                    removed[i] = true;
                    continue;
                }

                // out of bounds
                if nx < 0.0 || nx > BOARD_SIZE || ny < 0.0 || ny > BOARD_SIZE {
                    removed[i] = true;
                    continue;
                }

                // sun collision (segment vs point)
                let sun_d2 = point_segment_dist_sq(CENTER, CENTER, old_x, old_y, nx, ny);
                if sun_d2 < SUN_RADIUS * SUN_RADIUS {
                    removed[i] = true;
                }
            }
        }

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

        // Remove expired comets
        if !expired_comet_pids.is_empty() {
            let expired: std::collections::HashSet<usize> =
                expired_comet_pids.into_iter().collect();
            self.planets.retain(|p| !expired.contains(&p.id));
            self.initial_planets.retain(|p| !expired.contains(&p.0));
            for g in self.comets.iter_mut() {
                g.planet_ids.retain(|pid| !expired.contains(pid));
            }
            self.comets.retain(|g| !g.planet_ids.is_empty());
        }

        // Remove fleets
        let mut fleet_idx = 0usize;
        self.fleets.retain(|_| {
            let keep = !removed[fleet_idx];
            fleet_idx += 1;
            keep
        });

        // 4. Combat resolution
        for (pid, planet_fleets) in combat_lists.iter() {
            if planet_fleets.is_empty() {
                continue;
            }
            let planet_idx = match self.planets.iter().position(|p| p.id == *pid) {
                Some(i) => i,
                None => continue,
            };
            let mut player_ships: HashMap<i32, f64> = HashMap::new();
            for f in planet_fleets {
                *player_ships.entry(f.owner).or_insert(0.0) += f.ships;
            }
            if player_ships.is_empty() {
                continue;
            }
            let mut sorted: Vec<(i32, f64)> = player_ships.into_iter().collect();
            sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let (top_player, top_ships) = sorted[0];
            let (survivor_owner, survivor_ships) = if sorted.len() > 1 {
                let second_ships = sorted[1].1;
                let s = if (top_ships - second_ships).abs() < f64::EPSILON
                    && top_ships == second_ships
                {
                    0.0
                } else {
                    top_ships - second_ships
                };
                let owner = if s > 0.0 { top_player } else { -1 };
                (owner, s)
            } else {
                (top_player, top_ships)
            };
            if survivor_ships > 0.0 {
                let planet = &mut self.planets[planet_idx];
                if planet.owner == survivor_owner {
                    planet.ships += survivor_ships;
                } else {
                    planet.ships -= survivor_ships;
                    if planet.ships < 0.0 {
                        planet.owner = survivor_owner;
                        planet.ships = -planet.ships;
                    }
                }
            }
        }

        // Advance step
        self.step_count += 1;

        // Termination
        let mut terminated = self.step_count >= EPISODE_STEPS.saturating_sub(2);
        let mut alive: std::collections::HashSet<i32> = std::collections::HashSet::new();
        for p in &self.planets {
            if p.owner != -1 {
                alive.insert(p.owner);
            }
        }
        for f in &self.fleets {
            alive.insert(f.owner);
        }
        if alive.len() <= 1 {
            terminated = true;
        }

        if terminated {
            self.done = true;
            let mut scores = vec![0.0f64; self.num_agents];
            for p in &self.planets {
                if p.owner >= 0 && (p.owner as usize) < self.num_agents {
                    scores[p.owner as usize] += p.ships;
                }
            }
            for f in &self.fleets {
                if f.owner >= 0 && (f.owner as usize) < self.num_agents {
                    scores[f.owner as usize] += f.ships;
                }
            }
            let max_score = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            // ±1.0 terminal reward — magnitude matches the post-clip range
            // [-1.2, +1.2] used by the shaping pipeline.
            for i in 0..self.num_agents {
                self.rewards[i] = if scores[i] == max_score && max_score > 0.0 {
                    TERMINAL_WIN
                } else {
                    TERMINAL_LOSS
                };
            }
        }
    }

    /// Allocation-free physics step for rollouts. Identical physics to `step()` but
    /// reuses pre-allocated buffers in `scratch` instead of allocating per step.
    /// Combat uses `[f64; 4]` stack arrays; termination uses `[bool; 4]` — no HashMaps.
    pub fn step_fast(&mut self, actions_by_player: &[&[f64]], scratch: &mut RolloutScratch) {
        if self.done {
            return;
        }

        // ---- Inline remove_expired_comets (no HashSet allocation) ----------
        scratch.expired_pids.clear();
        for g in &self.comets {
            let idx = g.path_index;
            for (i, pid) in g.planet_ids.iter().enumerate() {
                if idx >= g.paths[i].len() as i64 {
                    scratch.expired_pids.push(*pid);
                }
            }
        }
        if !scratch.expired_pids.is_empty() {
            let ep = &scratch.expired_pids;
            self.planets.retain(|p| !ep.contains(&p.id));
            self.initial_planets.retain(|p| !ep.contains(&p.0));
            for g in self.comets.iter_mut() {
                g.planet_ids.retain(|pid| !ep.contains(pid));
            }
            self.comets.retain(|g| !g.planet_ids.is_empty());
        }

        // Spawn comets
        let spawn_step = self.step_count + 2;
        if COMET_SPAWN_STEPS.contains(&spawn_step) {
            self.spawn_comets(spawn_step);
        }

        // Apply actions
        for i in 0..self.num_agents.min(actions_by_player.len()) {
            self.apply_action(i as i32, actions_by_player[i]);
        }

        // Production
        for p in self.planets.iter_mut() {
            if p.owner != -1 {
                p.ships += p.production;
            }
        }

        // ---- Build planet_paths (reuse scratch buffer) ----------------------
        let n_planets = self.planets.len();
        scratch.ensure_combat_slots(n_planets);
        scratch.planet_paths.clear();

        let step_num = self.step_count + 1;
        let angular_velocity = self.angular_velocity;
        for planet in &self.planets {
            if planet.is_comet {
                scratch
                    .planet_paths
                    .push((planet.x, planet.y, planet.x, planet.y, false));
                continue;
            }
            let dx = planet.init_x - CENTER;
            let dy = planet.init_y - CENTER;
            let r = (dx * dx + dy * dy).sqrt();
            if r + planet.radius >= ROTATION_RADIUS_LIMIT {
                scratch
                    .planet_paths
                    .push((planet.x, planet.y, planet.x, planet.y, true));
            } else {
                let init_angle = dy.atan2(dx);
                let cur_angle = init_angle + angular_velocity * step_num as f64;
                let nx = CENTER + r * cur_angle.cos();
                let ny = CENTER + r * cur_angle.sin();
                scratch.planet_paths.push((planet.x, planet.y, nx, ny, true));
            }
        }

        // ---- Comet path updates (no clone of planet_ids) -------------------
        scratch.expired_pids.clear();
        for gi in 0..self.comets.len() {
            self.comets[gi].path_index += 1;
            let idx = self.comets[gi].path_index;
            for ci in 0..self.comets[gi].planet_ids.len() {
                let pid = self.comets[gi].planet_ids[ci];
                let path_len = self.comets[gi].paths[ci].len() as i64;
                let planet_slot = match self.planets.iter().position(|p| p.id == pid) {
                    Some(x) => x,
                    None => continue,
                };
                let old_x = self.planets[planet_slot].x;
                let old_y = self.planets[planet_slot].y;
                if idx >= path_len {
                    scratch.expired_pids.push(pid);
                    scratch.planet_paths[planet_slot] = (old_x, old_y, old_x, old_y, true);
                } else {
                    let (npx, npy) = self.comets[gi].paths[ci][idx as usize];
                    scratch.planet_paths[planet_slot] = (old_x, old_y, npx, npy, old_x >= 0.0);
                }
            }
        }

        // Clear per-planet combat slots for this step
        for slot in 0..n_planets {
            scratch.combat_arrivals[slot].clear();
        }

        // ---- Fleet movement + collision (reuse scratch buffers) ------------
        let max_speed = SHIP_SPEED;
        let log_1000 = 1000f64.ln();
        let n_fleets = self.fleets.len();

        if n_fleets > 0 {
            // Grow removed buffer if needed (rare: started small then fleet count grew)
            if scratch.removed.len() < n_fleets {
                scratch.removed.resize(n_fleets, false);
            }
            for r in scratch.removed[..n_fleets].iter_mut() {
                *r = false;
            }
            scratch.new_positions.clear();

            // Move fleets and record new positions
            for f in self.fleets.iter_mut() {
                let speed_raw =
                    1.0 + (max_speed - 1.0) * (f.ships.ln() / log_1000).powf(1.5);
                let speed = speed_raw.min(max_speed).max(1.0);
                let old_x = f.x;
                let old_y = f.y;
                f.x += f.angle.cos() * speed;
                f.y += f.angle.sin() * speed;
                scratch.new_positions.push((old_x, old_y, f.x, f.y));
            }

            for i in 0..n_fleets {
                let (old_x, old_y, nx, ny) = scratch.new_positions[i];
                let (f_owner, f_ships) = {
                    let f = &self.fleets[i];
                    (f.owner, f.ships)
                };

                // Planet collision → record (owner, ships) in combat slot; no Fleet clone
                let mut hit_slot: Option<usize> = None;
                for (pi, p) in self.planets.iter().enumerate() {
                    let (p0x, p0y, p1x, p1y, check) = scratch.planet_paths[pi];
                    if !check {
                        continue;
                    }
                    if swept_pair_hit(old_x, old_y, nx, ny, p0x, p0y, p1x, p1y, p.radius) {
                        hit_slot = Some(pi);
                        break;
                    }
                }
                if let Some(slot) = hit_slot {
                    scratch.combat_arrivals[slot].push((f_owner, f_ships));
                    scratch.removed[i] = true;
                    continue;
                }

                // Out of bounds
                if nx < 0.0 || nx > BOARD_SIZE || ny < 0.0 || ny > BOARD_SIZE {
                    scratch.removed[i] = true;
                    continue;
                }

                // Sun collision
                if point_segment_dist_sq(CENTER, CENTER, old_x, old_y, nx, ny)
                    < SUN_RADIUS * SUN_RADIUS
                {
                    scratch.removed[i] = true;
                }
            }
        }

        // Apply planet positions
        for (i, planet) in self.planets.iter_mut().enumerate() {
            let (old_x, old_y, nx, ny, _) = scratch.planet_paths[i];
            planet.vx = nx - old_x;
            planet.vy = ny - old_y;
            if planet.is_comet && old_x < 0.0 {
                planet.vx = 0.0;
                planet.vy = 0.0;
            }
            planet.x = nx;
            planet.y = ny;
        }

        // Remove hit/oob/sun fleets
        if n_fleets > 0 {
            let removed = &scratch.removed[..n_fleets];
            let mut i = 0usize;
            self.fleets.retain(|_| {
                let keep = !removed[i];
                i += 1;
                keep
            });
        }

        // ---- Combat resolution (stack arrays, no HashMap) ------------------
        // NOTE: expired-comet removal is deferred to AFTER this loop so that
        // slot indices (0..n_planets) remain valid throughout combat.
        for slot in 0..n_planets {
            let arrivals = &scratch.combat_arrivals[slot];
            if arrivals.is_empty() {
                continue;
            }
            // Accumulate ships per owner (max 4 players)
            let mut player_ships = [0.0f64; 4];
            for &(owner, ships) in arrivals {
                if owner >= 0 && (owner as usize) < 4 {
                    player_ships[owner as usize] += ships;
                }
            }
            // Find top-2 by ships
            let mut best_idx = 4usize; // sentinel
            let mut best = 0.0f64;
            let mut second = 0.0f64;
            for p in 0..4usize {
                if player_ships[p] > best {
                    second = best;
                    best = player_ships[p];
                    best_idx = p;
                } else if player_ships[p] > second {
                    second = player_ships[p];
                }
            }
            if best_idx == 4 {
                continue;
            }
            let diff = best - second;
            let (survivor_owner, survivor_ships) = if diff > f64::EPSILON {
                (best_idx as i32, diff)
            } else {
                (-1i32, 0.0f64)
            };
            if survivor_ships > 0.0 {
                let planet = &mut self.planets[slot];
                if planet.owner == survivor_owner {
                    planet.ships += survivor_ships;
                } else {
                    planet.ships -= survivor_ships;
                    if planet.ships < 0.0 {
                        planet.owner = survivor_owner;
                        planet.ships = -planet.ships;
                    }
                }
            }
        }

        // Remove expired comets from this step's comet-advance pass (deferred
        // from before combat so slot indices stay valid during combat loop above).
        if !scratch.expired_pids.is_empty() {
            let ep = &scratch.expired_pids;
            self.planets.retain(|p| !ep.contains(&p.id));
            self.initial_planets.retain(|p| !ep.contains(&p.0));
            for g in self.comets.iter_mut() {
                g.planet_ids.retain(|pid| !ep.contains(pid));
            }
            self.comets.retain(|g| !g.planet_ids.is_empty());
        }

        self.step_count += 1;

        // ---- Termination (stack array, no HashSet) -------------------------
        let mut terminated = self.step_count >= EPISODE_STEPS.saturating_sub(2);
        if !terminated {
            let mut alive = [false; 4];
            for p in &self.planets {
                if p.owner >= 0 && (p.owner as usize) < 4 {
                    alive[p.owner as usize] = true;
                }
            }
            for f in &self.fleets {
                if f.owner >= 0 && (f.owner as usize) < 4 {
                    alive[f.owner as usize] = true;
                }
            }
            if alive.iter().filter(|&&b| b).count() <= 1 {
                terminated = true;
            }
        }

        if terminated {
            self.done = true;
            let mut scores = [0.0f64; 4];
            for p in &self.planets {
                if p.owner >= 0 && (p.owner as usize) < 4 {
                    scores[p.owner as usize] += p.ships;
                }
            }
            for f in &self.fleets {
                if f.owner >= 0 && (f.owner as usize) < 4 {
                    scores[f.owner as usize] += f.ships;
                }
            }
            let max_score = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            for i in 0..self.num_agents {
                self.rewards[i] = if scores[i] == max_score && max_score > 0.0 {
                    TERMINAL_WIN
                } else {
                    TERMINAL_LOSS
                };
            }
        }
    }

    fn remove_expired_comets(&mut self) {
        let mut expired: Vec<usize> = Vec::new();
        for g in &self.comets {
            let idx = g.path_index;
            for (i, pid) in g.planet_ids.iter().enumerate() {
                if idx >= g.paths[i].len() as i64 {
                    expired.push(*pid);
                }
            }
        }
        if expired.is_empty() {
            return;
        }
        let expired_set: std::collections::HashSet<usize> = expired.into_iter().collect();
        self.planets.retain(|p| !expired_set.contains(&p.id));
        self.initial_planets.retain(|p| !expired_set.contains(&p.0));
        for g in self.comets.iter_mut() {
            g.planet_ids.retain(|pid| !expired_set.contains(pid));
        }
        self.comets.retain(|g| !g.planet_ids.is_empty());
    }

    fn spawn_comets(&mut self, spawn_step: usize) {
        // Snapshot of initial planets (non-comet) for path generation
        let initial_planets: Vec<(usize, f64, f64, f64)> = self
            .planets
            .iter()
            .filter(|p| !p.is_comet)
            .map(|p| (p.id, p.init_x, p.init_y, p.radius))
            .collect();
        let existing_comet_ids: std::collections::HashSet<usize> = self
            .planets
            .iter()
            .filter(|p| p.is_comet)
            .map(|p| p.id)
            .collect();

        let seed_label = format!("orbit_wars-comet-{}-{}", self.episode_seed, spawn_step);
        let mut comet_rng = PyRandomRng::from_seed_string(&seed_label)
            .expect("failed to mirror Python comet RNG state");
        let paths_opt = generate_comet_paths(
            &initial_planets,
            self.angular_velocity,
            spawn_step,
            &existing_comet_ids,
            COMET_SPEED,
            &mut comet_rng,
        );

        let paths = match paths_opt {
            Some(p) => p,
            None => return,
        };

        // comet ships: min of 4 draws in [1,99]
        let mut comet_ships: i64 = 100;
        for _ in 0..4 {
            let r = comet_rng.randint_inclusive(1, 99) as i64;
            if r < comet_ships {
                comet_ships = r;
            }
        }

        let mut group = CometGroup {
            planet_ids: Vec::with_capacity(4),
            paths: paths.clone(),
            path_index: -1,
        };

        for i in 0..paths.len() {
            if self.planets.len() >= MAX_PLANETS {
                break;
            }
            let pid = self.next_planet_id;
            self.next_planet_id += 1;
            group.planet_ids.push(pid);
            self.planets.push(Planet {
                id: pid,
                owner: -1,
                x: -99.0,
                y: -99.0,
                radius: COMET_RADIUS,
                ships: comet_ships as f64,
                production: COMET_PRODUCTION,
                init_x: -99.0,
                init_y: -99.0,
                is_comet: true,
                vx: 0.0,
                vy: 0.0,
            });
            self.initial_planets.push((
                pid,
                -1,
                -99.0,
                -99.0,
                COMET_RADIUS,
                comet_ships as f64,
                COMET_PRODUCTION,
            ));
            // trim path vec to match
            let _ = i;
        }
        if !group.planet_ids.is_empty() {
            // Ensure paths aligned with planet_ids count
            group.paths.truncate(group.planet_ids.len());
            self.comets.push(group);
        }
    }

    /// Write observation for a given player. The legacy raw-feature schema is
    /// gone; this now forwards to `write_normalized_observation` (the obs API
    /// is unified — there is only one schema). Kept for the legacy `step` /
    /// `reset` PyO3 entry points that pre-date `step_compile`.
    pub fn write_observation(&self, player_id: usize, out: &mut [f32]) {
        self.write_normalized_observation(player_id as i32, out);
    }

    /// Build per-step shared caches consumed by every per-agent obs write.
    /// See `StepCaches` docs for the rationale.
    pub fn compute_step_caches(&self) -> StepCaches {
        let n_planets = self.planets.len();
        if n_planets == 0 {
            return StepCaches::empty();
        }
        // Always allocate the small per-planet zero-init Vecs (~few hundred
        // bytes total) so the obs writer can do an unconditional indexed
        // read. Branchless inner loop > per-slot `is_empty()`.
        let mut caches = StepCaches {
            inbound: vec![[0u32; 5]; n_planets],
            n_near: vec![0u32; n_planets],
            n_mid: vec![0u32; n_planets],
            mine: [
                Vec::with_capacity(n_planets),
                Vec::with_capacity(n_planets),
                Vec::with_capacity(n_planets),
                Vec::with_capacity(n_planets),
            ],
            enemy: [
                Vec::with_capacity(n_planets),
                Vec::with_capacity(n_planets),
                Vec::with_capacity(n_planets),
                Vec::with_capacity(n_planets),
            ],
            ships_per: [0.0; 4],
            prod_per: [0.0; 4],
            planet_count_per: [0; 4],
            fleet_count_per: [0; 4],
            max_prod: 1e-6,
            total_planet_ships: 0.0,
            total_in_flight_ships: 0.0,
            mean_prod: 0.0,
            total_planet_count: n_planets as u32,
            total_prod_all: 0.0,
            total_ships: 1.0,
            neutral_planets: 0,
            nearest_mine: vec![[usize::MAX; 4]; n_planets],
        };

        let mut comet_init_xy: HashMap<usize, (f64, f64)> = HashMap::new();
        for group in &self.comets {
            for (local_idx, pid) in group.planet_ids.iter().enumerate() {
                if let Some(path) = group.paths.get(local_idx) {
                    if let Some(&(x0, y0)) = path.first() {
                        comet_init_xy.insert(*pid, (x0, y0));
                    }
                }
            }
        }

        let n_agents = self.num_agents.min(4);
        let mut canonical_init_xy: [Vec<(f64, f64)>; 4] =
            std::array::from_fn(|_| vec![(0.0_f64, 0.0_f64); n_planets]);
        for player in 0..n_agents {
            let (xx, xy, yx, yy, ox, oy) = seat_canonical_transform(self.num_agents, player);
            for (i, p) in self.planets.iter().enumerate() {
                let (init_x, init_y) = if p.is_comet {
                    comet_init_xy
                        .get(&p.id)
                        .copied()
                        .unwrap_or((p.init_x, p.init_y))
                } else {
                    (p.init_x, p.init_y)
                };
                canonical_init_xy[player][i] = (
                    ox + xx * init_x + xy * init_y,
                    oy + yx * init_x + yy * init_y,
                );
            }
        }

        // Single planet pass: per-player partition + aggregates.
        for (i, p) in self.planets.iter().enumerate() {
            if p.production > caches.max_prod {
                caches.max_prod = p.production;
            }
            caches.total_planet_ships += p.ships;
            caches.total_prod_all += p.production;
            if p.owner < 0 {
                caches.neutral_planets += 1;
            } else if (p.owner as usize) < n_agents {
                let o = p.owner as usize;
                caches.planet_count_per[o] += 1;
                caches.ships_per[o] += p.ships;
                caches.prod_per[o] += p.production;
            }
            // Per-player partition: branchless 4-way push.
            for player in 0..n_agents {
                if p.owner == player as i32 {
                    caches.mine[player].push(i);
                } else {
                    caches.enemy[player].push(i);
                }
            }
        }
        for player in 0..n_agents {
            let keys = &canonical_init_xy[player];
            caches.mine[player].sort_by(|a, b| {
                let ka = keys[*a];
                let kb = keys[*b];
                ka.0.total_cmp(&kb.0)
                    .then_with(|| ka.1.total_cmp(&kb.1))
                    .then_with(|| self.planets[*a].id.cmp(&self.planets[*b].id))
            });
            caches.enemy[player].sort_by(|a, b| {
                let ka = keys[*a];
                let kb = keys[*b];
                ka.0.total_cmp(&kb.0)
                    .then_with(|| ka.1.total_cmp(&kb.1))
                    .then_with(|| self.planets[*a].id.cmp(&self.planets[*b].id))
            });
        }
        // Single fleet pass: aggregates only (per-fleet trajectory is below).
        for f in &self.fleets {
            caches.total_in_flight_ships += f.ships;
            if f.owner >= 0 && (f.owner as usize) < n_agents {
                let o = f.owner as usize;
                caches.ships_per[o] += f.ships;
                caches.fleet_count_per[o] += 1;
            }
        }
        caches.total_ships = (caches.total_planet_ships + caches.total_in_flight_ships).max(1.0);
        caches.mean_prod = caches.total_prod_all / n_planets as f64;

        for planet_idx in 0..n_planets {
            let px = self.planets[planet_idx].x;
            let py = self.planets[planet_idx].y;
            for player in 0..n_agents {
                let mut best_idx = usize::MAX;
                let mut best_d2 = f64::INFINITY;
                for &mine_idx in &caches.mine[player] {
                    let q = &self.planets[mine_idx];
                    let dx = q.x - px;
                    let dy = q.y - py;
                    let d2 = dx * dx + dy * dy;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_idx = mine_idx;
                    }
                }
                caches.nearest_mine[planet_idx][player] = best_idx;
            }
        }

        if self.fleets.is_empty() {
            return caches;
        }

        let near_r2 = NEAR_RADIUS * NEAR_RADIUS;
        let mid_r2 = MID_RADIUS * MID_RADIUS;

        // ---- Density: O(F × P), uses CURRENT positions, no time prediction.
        for f in &self.fleets {
            for (pi, p) in self.planets.iter().enumerate() {
                let dx = f.x - p.x;
                let dy = f.y - p.y;
                let d2 = dx * dx + dy * dy;
                if d2 <= near_r2 && caches.n_near[pi] < NEAR_COUNT_CLIP {
                    caches.n_near[pi] += 1;
                }
                if d2 <= mid_r2 && caches.n_mid[pi] < MID_COUNT_CLIP {
                    caches.n_mid[pi] += 1;
                }
            }
        }

        // ---- Inbound: precompute planet positions over time once,
        // then per-fleet trajectory checks reuse them.
        // planet_pos layout: row-major (t × n_planets), t in 0..INBOUND_HORIZON.
        let h = INBOUND_HORIZON as usize;
        let mut planet_pos: Vec<(f64, f64)> = Vec::with_capacity((h + 1) * n_planets);
        for t in 0..=INBOUND_HORIZON {
            for p in &self.planets {
                planet_pos.push(self.predict_target_pos(p, t as f64));
            }
        }

        let log_1000 = 1000_f64.ln();
        let sun_r2 = SUN_RADIUS * SUN_RADIUS;
        // Cache planet radii (read in the inner loop).
        let mut radii: [f64; MAX_PLANETS] = [0.0; MAX_PLANETS];
        for (pi, p) in self.planets.iter().enumerate() {
            if pi >= MAX_PLANETS {
                break;
            }
            radii[pi] = p.radius;
        }

        // n_planets <= MAX_PLANETS = 40, so a u64 bitmask fits.
        debug_assert!(n_planets <= 64);
        let all_planets_mask: u64 = if n_planets >= 64 {
            u64::MAX
        } else {
            (1u64 << n_planets) - 1
        };

        for f in &self.fleets {
            let owner_idx: usize = if f.owner < 0 || (f.owner as usize) >= 4 {
                4
            } else {
                f.owner as usize
            };
            let speed_raw = 1.0 + (SHIP_SPEED - 1.0) * (f.ships.ln() / log_1000).powf(1.5);
            // Legal fleets always have ships >= 1, so the >= 1.0 clamp is
            // defensive rather than behavior-changing for parity.
            let speed = speed_raw.min(SHIP_SPEED).max(1.0);
            let dirx = f.angle.cos();
            let diry = f.angle.sin();
            let mut fx = f.x;
            let mut fy = f.y;
            // "seen" prevents double-counting: each (fleet, planet) pair is
            // tallied at most once even if the trajectory grazes the planet
            // for several t. Mirrors the original `fleet_will_hit` early
            // return at first hit.
            let mut seen: u64 = 0;
            for t in 1..=INBOUND_HORIZON {
                let nx = fx + dirx * speed;
                let ny = fy + diry * speed;
                if nx < 0.0 || nx > BOARD_SIZE || ny < 0.0 || ny > BOARD_SIZE {
                    break;
                }
                if point_segment_dist_sq(CENTER, CENTER, fx, fy, nx, ny) < sun_r2 {
                    break;
                }
                let base0 = (t - 1) as usize * n_planets;
                let base1 = t as usize * n_planets;
                let mut remaining = !seen & all_planets_mask;
                while remaining != 0 {
                    let pi = remaining.trailing_zeros() as usize;
                    let bit = 1u64 << pi;
                    remaining &= !bit;
                    let (p0x, p0y) = planet_pos[base0 + pi];
                    let (p1x, p1y) = planet_pos[base1 + pi];
                    if swept_pair_hit(fx, fy, nx, ny, p0x, p0y, p1x, p1y, radii[pi]) {
                        seen |= bit;
                        if caches.inbound[pi][owner_idx] < INBOUND_CLIP {
                            caches.inbound[pi][owner_idx] += 1;
                        }
                    }
                }
                fx = nx;
                fy = ny;
            }
        }

        caches
    }

    /// Write the **source** action mask of length MAX_PLANETS, aligned with
    /// the *mine-block* packing in the new obs schema (planets owned by
    /// `player_id`, ordered by the seat-canonical slot contract). `mask[k] = 1`
    /// iff the k-th mine slot exists and has ≥ 1 ship (i.e., is a legal
    /// source for a launch).
    pub fn write_action_mask(&self, player_id: i32, out: &mut [f32]) {
        let caches = self.compute_step_caches();
        self.write_action_mask_with_caches(player_id, out, &caches);
    }

    /// Hot-path variant: reads the per-player mine partition from the
    /// shared step cache (no per-call sort or alloc).
    pub fn write_action_mask_with_caches(
        &self,
        player_id: i32,
        out: &mut [f32],
        caches: &StepCaches,
    ) {
        debug_assert_eq!(out.len(), MAX_PLANETS);
        out.iter_mut().for_each(|v| *v = 0.0);
        let p_idx = if player_id >= 0 && (player_id as usize) < 4 {
            player_id as usize
        } else {
            return;
        };
        for (slot, &pi) in caches.mine[p_idx].iter().enumerate() {
            if slot >= MAX_PLANETS {
                break;
            }
            if self.planets[pi].ships >= 1.0 {
                out[slot] = 1.0;
            }
        }
    }

    /// Write the **target** action mask of length TARGET_INDEX_DIM (88),
    /// aligned with the unified target table = mine_block ++ enemy_block
    /// (each ordered by the seat-canonical slot contract). `mask[k] = 1` iff
    /// the k-th unified slot exists (a legal target). The actor's target
    /// categorical samples over this length-88 logit vector.
    pub fn write_target_mask(&self, player_id: i32, out: &mut [f32]) {
        let caches = self.compute_step_caches();
        self.write_target_mask_with_caches(player_id, out, &caches);
    }

    /// Hot-path variant: reads the per-player partitions from the shared
    /// step cache (no per-call sort or alloc).
    pub fn write_target_mask_with_caches(
        &self,
        player_id: i32,
        out: &mut [f32],
        caches: &StepCaches,
    ) {
        debug_assert_eq!(out.len(), TARGET_INDEX_DIM);
        out.iter_mut().for_each(|v| *v = 0.0);
        let p_idx = if player_id >= 0 && (player_id as usize) < 4 {
            player_id as usize
        } else {
            return;
        };
        let mine_n = caches.mine[p_idx].len().min(MAX_PLANETS);
        let enemy_n = caches.enemy[p_idx].len().min(MAX_PLANETS);
        for k in 0..mine_n {
            out[k] = 1.0;
        }
        for k in 0..enemy_n {
            out[MAX_PLANETS + k] = 1.0;
        }
    }

    /// Write a *player-relative normalized* observation directly.
    ///
    /// Convenience wrapper that builds its own per-step cache. For the hot
    /// path, prefer `write_normalized_observation_with_caches` and share one
    /// cache across all per-agent obs writes for the same env.
    pub fn write_normalized_observation(&self, player_id: i32, out: &mut [f32]) {
        let caches = self.compute_step_caches();
        self.write_normalized_observation_with_caches(player_id, out, &caches);
    }

    /// Write a *player-relative normalized* observation directly.
    ///
    /// New v2 schema (all values in [-1, 1]):
    ///   [ MY_PLANET_BLOCK ][ ENEMY_PLANET_BLOCK ][ GLOBALS ]
    ///
    /// Mine and enemy blocks pack their planets in the same seat-canonical
    /// order the action target table uses. Pad slots emit
    /// `active = -1` (slot 0); other fields stay at 0.0 — the encoder mask
    /// gates on `active > 0` so non-active fields are ignored.
    pub fn write_normalized_observation_with_caches(
        &self,
        player_id: i32,
        out: &mut [f32],
        caches: &StepCaches,
    ) {
        debug_assert_eq!(out.len(), OBS_DIM);
        const LOG_1000: f32 = 6.90775527898; // ln(1000)
        const VEL_SCALE: f32 = 6.0; // SHIP_SPEED — bounds rotated velocities
        let board_half: f64 = BOARD_SIZE / 2.0;

        // No global zero-fill: the writer touches every active feature
        // explicitly, pad slots are zeroed with a tight per-pad-row loop
        // below, and the single reserved global is written explicitly. This
        // avoids a 9.7 KB memset per call (×4 agents × 128 envs per batch).

        let p_idx = player_id as usize;
        let (cw_p, ccw_p, diag_p) = seat_relative_owners(self.num_agents, p_idx);
        let (xx, xy, yx, yy, ox, oy) = seat_canonical_transform(self.num_agents, p_idx);

        // ---------- Pre-pass aggregates ----------
        // Player-invariant aggregates come from the per-step shared cache
        // (see `compute_step_caches`). Only the player-VARIANT centroid /
        // RMS-distance pieces are computed inline below.
        let n_agents = self.num_agents;
        let planet_count_per = caches.planet_count_per;
        let ships_per = caches.ships_per;
        let prod_per = caches.prod_per;
        let fleet_count_per = caches.fleet_count_per;
        let max_prod = caches.max_prod;
        let total_ships = caches.total_ships;

        // Player-VARIANT: production-amplified centroid + RMS radius.
        let mut my_cx = 0.0_f64;
        let mut my_cy = 0.0_f64;
        let mut my_w = 0.0_f64;
        for p in &self.planets {
            if p.owner == player_id {
                let w = p.ships * (1.0 + p.production);
                my_cx += p.x * w;
                my_cy += p.y * w;
                my_w += w;
            }
        }
        let (cx, cy) = if my_w > 0.0 {
            (my_cx / my_w, my_cy / my_w)
        } else {
            (CENTER, CENTER)
        };
        // Production-weighted RMS distance from MY centroid.
        let mut r2_sum = 0.0_f64;
        for p in &self.planets {
            if p.owner != player_id {
                continue;
            }
            let w = p.ships * (1.0 + p.production);
            let ddx = p.x - cx;
            let ddy = p.y - cy;
            r2_sum += w * (ddx * ddx + ddy * ddy);
        }
        let centroid_radius = if my_w > 0.0 {
            (r2_sum / my_w).sqrt()
        } else {
            BOARD_SIZE / 4.0
        };
        let r_safe = centroid_radius.max(1.0);

        // Per-player-relative aggregates (derived from cached per-player sums).
        let p_idx = if player_id >= 0 && (player_id as usize) < n_agents {
            player_id as usize
        } else {
            0
        };
        let my_ships_total = ships_per[p_idx];
        let mut enemy_ships_total = 0.0_f64;
        let mut leader_ships = my_ships_total;
        for i in 0..n_agents {
            if i != p_idx {
                enemy_ships_total += ships_per[i];
                if ships_per[i] > leader_ships {
                    leader_ships = ships_per[i];
                }
            }
        }
        leader_ships = leader_ships.max(1.0);
        let total_prod_owned: f64 = prod_per[..n_agents].iter().sum();
        let total_fleets_all: u32 = fleet_count_per[..n_agents].iter().sum();
        let my_planet_count = planet_count_per[p_idx] as f32;
        let enemy_planet_count: f32 = (0..n_agents)
            .filter(|&i| i != p_idx)
            .map(|i| planet_count_per[i] as f32)
            .sum();
        let my_fleets_count = fleet_count_per[p_idx];
        let total_planet_count = caches.total_planet_count.max(1);
        let total_prod_all = caches.total_prod_all.max(0.0);
        let prod_per_planet_now = total_prod_all / total_planet_count as f64;

        // ---------- Use cached per-player partitions ----------
        // `caches.mine[p]` / `caches.enemy[p]` are pre-built in the stable
        // seat-canonical slot order during `compute_step_caches`. Each Vec
        // holds raw planet-vec indices.
        let mine: &[usize] = &caches.mine[p_idx];
        let enemy: &[usize] = &caches.enemy[p_idx];

        // ---------- Write planet blocks ----------
        // Per-planet inbound counts and local fleet density come from the
        // shared per-step cache (see `compute_step_caches`); the per-planet
        // inner `for f in &self.fleets` loops are gone.
        let write_block = |out: &mut [f32], block_offset: usize, ordered: &[usize]| {
            for slot in 0..MAX_PLANETS {
                let base = block_offset + slot * PLANET_FEATS;
                if slot >= ordered.len() {
                    // Pad slot: active = -1, all other features zero.
                    // Explicit clear since the global zero-fill was removed.
                    out[base] = -1.0;
                    for k in 1..PLANET_FEATS {
                        out[base + k] = 0.0;
                    }
                    continue;
                }
                let p = &self.planets[ordered[slot]];
                let o = p.owner;
                let is_mine = o == player_id;

                // 0..6: identity flags
                out[base + 0] = 1.0; // active
                out[base + 1] = bin_norm(p.is_comet);
                out[base + 2] = bin_norm(o == -1);
                // enemy_owner_norm: learner-relative owner class, only
                // meaningful in the enemy block.
                out[base + 3] = if is_mine || o < 0 {
                    -1.0
                } else {
                    enemy_owner_norm(self.num_agents, p_idx, o)
                };
                out[base + 4] = bin_norm(o == cw_p);
                out[base + 5] = bin_norm(o == ccw_p);
                out[base + 6] = bin_norm(o == diag_p);

                // 7..10: canonicalized position + velocity
                let dx = p.x - CENTER;
                let dy = p.y - CENTER;
                let tx = ox + xx * p.x + xy * p.y;
                let ty = oy + yx * p.x + yy * p.y;
                out[base + 7] = rot_norm(tx, CENTER, board_half);
                out[base + 8] = rot_norm(ty, CENTER, board_half);
                let rvx = (xx * p.vx + xy * p.vy) as f32;
                let rvy = (yx * p.vx + yy * p.vy) as f32;
                out[base + 9] = (rvx / VEL_SCALE).clamp(-1.0, 1.0);
                out[base + 10] = (rvy / VEL_SCALE).clamp(-1.0, 1.0);

                // 11..16: physical + dominance
                out[base + 11] = b_norm(((p.radius as f32) / 5.0).clamp(0.0, 1.0));
                out[base + 12] = b_norm(((p.production as f32) / 5.0).clamp(0.0, 1.0));
                out[base + 13] = b_norm(((p.ships as f32).min(1000.0) / 1000.0).clamp(0.0, 1.0));
                out[base + 14] = b_norm(((1.0 + p.ships as f32).ln() / LOG_1000).clamp(0.0, 1.0));
                out[base + 15] = b_norm(((p.ships / total_ships) as f32).clamp(0.0, 1.0));
                out[base + 16] = b_norm(((p.production / max_prod) as f32).clamp(0.0, 1.0));

                // 17..21: centroid relationship
                let cdx = p.x - cx;
                let cdy = p.y - cy;
                let rcdx = xx * cdx + xy * cdy;
                let rcdy = yx * cdx + yy * cdy;
                out[base + 17] = (((rcdx) / board_half) as f32).clamp(-1.0, 1.0);
                out[base + 18] = (((rcdy) / board_half) as f32).clamp(-1.0, 1.0);
                let dist = (cdx * cdx + cdy * cdy).sqrt();
                out[base + 19] = bin_norm(dist <= centroid_radius + 1e-9);
                let strength_raw = (1.0 - dist / r_safe).max(0.0).min(1.0);
                out[base + 20] = b_norm(strength_raw as f32);
                let across_d2 = point_segment_dist_sq(CENTER, CENTER, p.x, p.y, cx, cy);
                out[base + 21] = bin_norm(across_d2 < SUN_RADIUS * SUN_RADIUS);

                // 22..25: inbound fleet counts + local fleet density
                // (all from the per-step shared cache). "Enemy" inbound
                // includes neutral (owner < 0) fleets to match the original
                // `else` branch in `fleet_will_hit` callsite semantics.
                let planet_idx = ordered[slot];
                let counts = caches.inbound[planet_idx];
                let total_in: u32 = counts[0] + counts[1] + counts[2] + counts[3] + counts[4];
                let friendly_in: u32 = if player_id >= 0 && (player_id as usize) < 4 {
                    counts[player_id as usize]
                } else {
                    0
                };
                let enemy_in: u32 = total_in - friendly_in;
                out[base + 22] = b_norm(((friendly_in as f32) / 10.0).min(1.0));
                out[base + 23] = b_norm(((enemy_in as f32) / 10.0).min(1.0));
                out[base + 24] = b_norm(((caches.n_near[planet_idx] as f32) / 15.0).min(1.0));
                out[base + 25] = b_norm(((caches.n_mid[planet_idx] as f32) / 50.0).min(1.0));

                // 26..29: orbit kinematics
                // is_rotating: planet is non-comet AND its initial radius is
                // within the rotation limit (matches the engine's actual
                // rotation gate in step()).
                let init_dx = p.init_x - CENTER;
                let init_dy = p.init_y - CENTER;
                let init_r = (init_dx * init_dx + init_dy * init_dy).sqrt();
                let rotates = !p.is_comet && (init_r + p.radius < ROTATION_RADIUS_LIMIT);
                out[base + 26] = bin_norm(rotates);
                let r_now = (dx * dx + dy * dy).sqrt();
                let r_norm = (r_now / ROTATION_RADIUS_LIMIT).clamp(0.0, 1.0);
                out[base + 27] = b_norm(r_norm as f32);
                if r_now > 1e-9 {
                    let cos_t = dx / r_now;
                    let sin_t = dy / r_now;
                    out[base + 28] = (yx * cos_t + yy * sin_t) as f32;
                    out[base + 29] = (xx * cos_t + xy * sin_t) as f32;
                } else {
                    out[base + 28] = 0.0;
                    out[base + 29] = 0.0;
                }

                let delta_prod = ((p.production - caches.mean_prod) / 5.0) as f32;
                out[base + 30] = delta_prod.clamp(-1.0, 1.0);

                let target_score = if o < 0 {
                    (p.ships / p.production.max(1.0)) / 50.0
                } else {
                    let eta = ((cdx * cdx + cdy * cdy).sqrt() / SHIP_SPEED).min(200.0);
                    (p.ships + p.production * eta) / 500.0
                };
                out[base + 31] = b_norm((target_score as f32).clamp(0.0, 1.0));

                let nearest_own = caches.nearest_mine[planet_idx][p_idx];
                let across_nearest = if nearest_own == usize::MAX {
                    false
                } else {
                    let q = &self.planets[nearest_own];
                    point_segment_dist_sq(CENTER, CENTER, q.x, q.y, p.x, p.y)
                        < SUN_RADIUS * SUN_RADIUS
                };
                out[base + 32] = bin_norm(across_nearest);
            }
        };

        write_block(out, 0, &mine);
        write_block(out, MY_PLANET_BLOCK, &enemy);

        // ---------- Globals ----------
        let g = MY_PLANET_BLOCK + ENEMY_PLANET_BLOCK;
        let inv_steps = 1.0_f32 / EPISODE_STEPS as f32;

        let mut next_comet_step = EPISODE_STEPS;
        for &s in &COMET_SPAWN_STEPS {
            if s > self.step_count {
                next_comet_step = s - self.step_count;
                break;
            }
        }

        // 0  step / EPISODE_STEPS
        out[g + 0] = b_norm((self.step_count as f32 * inv_steps).clamp(0.0, 1.0));
        // 1  angular velocity magnitude / 0.05  (ω_max in generator)
        out[g + 1] = b_norm(((self.angular_velocity / 0.05) as f32).clamp(0.0, 1.0));
        // 2  next comet step / EPISODE_STEPS
        out[g + 2] = b_norm((next_comet_step as f32 * inv_steps).clamp(0.0, 1.0));
        // 3  num_agents / 4
        out[g + 3] = b_norm((n_agents as f32 / 4.0).clamp(0.0, 1.0));
        // 4  players alive / 4
        let alive: u32 = (0..n_agents)
            .map(|i| {
                if planet_count_per[i] + fleet_count_per[i] > 0 {
                    1
                } else {
                    0
                }
            })
            .sum();
        out[g + 4] = b_norm((alive as f32 / 4.0).clamp(0.0, 1.0));
        // 5..6  centroid (rotated to player frame)
        let rccx = ox + xx * cx + xy * cy;
        let rccy = oy + yx * cx + yy * cy;
        out[g + 5] = rot_norm(rccx, CENTER, board_half);
        out[g + 6] = rot_norm(rccy, CENTER, board_half);
        // 7  centroid radius / (BOARD/2)
        out[g + 7] = b_norm(((centroid_radius / board_half) as f32).clamp(0.0, 1.0));
        // 8  friendly_ships / total_ships
        out[g + 8] = b_norm(((my_ships_total / total_ships) as f32).clamp(0.0, 1.0));
        // 9  friendly_prod / total_prod
        out[g + 9] = b_norm(((prod_per[p_idx] / total_prod_owned.max(1.0)) as f32).clamp(0.0, 1.0));
        // 10 friendly_fleets / total_fleets
        out[g + 10] = b_norm(
            if total_fleets_all > 0 {
                (my_fleets_count as f32) / (total_fleets_all as f32)
            } else {
                0.0
            }
            .clamp(0.0, 1.0),
        );
        // 11 (my - enemy) / total — already signed in [-1, 1]
        out[g + 11] =
            (((my_ships_total - enemy_ships_total) / total_ships) as f32).clamp(-1.0, 1.0);
        // 12 leader share = my / max(any_player_ships)
        out[g + 12] = b_norm(((my_ships_total / leader_ships) as f32).clamp(0.0, 1.0));
        // 13 log my_total_ships / ln(1000)
        out[g + 13] = b_norm((((1.0 + my_ships_total).ln() as f32) / LOG_1000).clamp(0.0, 1.0));
        // 14 log enemy_total_ships / ln(1000)
        out[g + 14] = b_norm((((1.0 + enemy_ships_total).ln() as f32) / LOG_1000).clamp(0.0, 1.0));
        // 15 my_planet_count / MAX_PLANETS
        out[g + 15] = b_norm((my_planet_count / MAX_PLANETS as f32).clamp(0.0, 1.0));
        // 16 enemy_planet_count / MAX_PLANETS
        out[g + 16] = b_norm((enemy_planet_count / MAX_PLANETS as f32).clamp(0.0, 1.0));
        // 17 active_launches / MAX_FLEETS
        out[g + 17] = b_norm(((1.0 + self.fleets.len() as f32).ln() / 8.0).clamp(0.0, 1.0));
        // 18 steps_remaining / EPISODE_STEPS
        let remaining = (EPISODE_STEPS as i64 - self.step_count as i64).max(0) as f32;
        out[g + 18] = b_norm((remaining * inv_steps).clamp(0.0, 1.0));
        // 19 reserved
        out[g + 19] = 0.0;
        out[g + 20] =
            b_norm(((caches.total_planet_count as f32) / MAX_PLANETS as f32).clamp(0.0, 1.0));
        out[g + 21] = b_norm(((total_prod_all / MAX_TOTAL_PROD) as f32).clamp(0.0, 1.0));
        out[g + 22] = b_norm(((prod_per_planet_now / 5.0) as f32).clamp(0.0, 1.0));
        out[g + 23] = b_norm(
            ((caches.total_planet_count as f64 / total_prod_all.max(1.0)) as f32).clamp(0.0, 1.0),
        );
        out[g + 24] =
            (((prod_per_planet_now - self.prod_per_planet_initial) / 5.0) as f32).clamp(-1.0, 1.0);
    }

    /// Player-symmetric potential function Φ(s) ∈ [-1, 1] for reward shaping.
    /// Convenience wrapper — builds a one-shot cache. For the hot path,
    /// prefer `potential_with_caches` and share one cache across all agents.
    pub(crate) fn potential(&self, player: i32) -> f64 {
        let caches = self.compute_step_caches();
        self.potential_with_caches(player, &caches)
    }

    /// Hot-path variant: reads per-player ships/prod/planet aggregates from
    /// the shared step cache (no extra planets+fleets scan per player).
    pub(crate) fn potential_with_caches(&self, player: i32, caches: &StepCaches) -> f64 {
        if self.num_agents == 0 {
            return 0.0;
        }
        let me = player as usize;
        if me >= self.num_agents {
            return 0.0;
        }
        let ships = &caches.ships_per;
        let prod = &caches.prod_per;
        let planets = &caches.planet_count_per;
        let max_other_f = |v: &[f64; 4]| -> f64 {
            let mut m = 0.0_f64;
            for i in 0..self.num_agents {
                if i != me && v[i] > m {
                    m = v[i];
                }
            }
            m
        };
        let max_other_u = |v: &[u32; 4]| -> f64 {
            let mut m = 0_u32;
            for i in 0..self.num_agents {
                if i != me && v[i] > m {
                    m = v[i];
                }
            }
            m as f64
        };
        let en_s = max_other_f(ships);
        let en_p = max_other_f(prod);
        let en_pl = max_other_u(planets);

        let total_s: f64 = ships[..self.num_agents].iter().sum();
        let total_p: f64 = prod[..self.num_agents].iter().sum();
        let total_pl: u32 = planets[..self.num_agents].iter().sum();

        let ship_margin = (ships[me] - en_s) / (1.0 + total_s);
        let prod_margin = (prod[me] - en_p) / (1.0 + total_p);
        let planet_margin = (planets[me] as f64 - en_pl) / (1.0 + total_pl as f64);

        let phi = 0.55 * ship_margin + 0.30 * prod_margin + 0.15 * planet_margin;
        phi.clamp(-1.0, 1.0)
    }

    pub fn ship_prod_totals(&self, num_agents: usize, out_ships: &mut [f32], out_prod: &mut [f32]) {
        debug_assert!(out_ships.len() >= num_agents);
        debug_assert!(out_prod.len() >= num_agents);
        for i in 0..num_agents {
            out_ships[i] = 0.0;
            out_prod[i] = 0.0;
        }
        for p in &self.planets {
            if p.owner >= 0 && (p.owner as usize) < num_agents {
                let o = p.owner as usize;
                out_ships[o] += p.ships as f32;
                out_prod[o] += p.production as f32;
            }
        }
        for f in &self.fleets {
            if f.owner >= 0 && (f.owner as usize) < num_agents {
                let o = f.owner as usize;
                out_ships[o] += f.ships as f32;
            }
        }
    }

    /// Predict where `tgt` will be `t` steps in the future, using its actual
    /// motion model:
    ///   * comet → look up the precomputed path index `path_index + t`
    ///   * orbiting planet → walk its arc by `angular_velocity * t`
    ///   * static planet → return current position
    /// Falls back to linear extrapolation only if the comet's path can't be
    /// found.
    pub(crate) fn predict_target_pos(&self, tgt: &Planet, t: f64) -> (f64, f64) {
        if tgt.is_comet {
            // Look up the comet's precomputed path. The path is sampled once
            // per game step, so for fractional t we linearly interpolate
            // between the two nearest samples — this turns the prediction
            // into a smooth function of t, which lets the bisection root-
            // finder converge to a well-defined intercept time.
            for g in &self.comets {
                if let Some(local_idx) = g.planet_ids.iter().position(|&p| p == tgt.id) {
                    if local_idx < g.paths.len() {
                        let path = &g.paths[local_idx];
                        if !path.is_empty() {
                            let future = g.path_index as f64 + t;
                            let n_minus_1 = (path.len() - 1) as f64;
                            let f_clamped = future.max(0.0).min(n_minus_1);
                            let lo = f_clamped.floor() as usize;
                            let hi = (lo + 1).min(path.len() - 1);
                            let frac = f_clamped - lo as f64;
                            let (ax, ay) = path[lo];
                            let (bx, by) = path[hi];
                            return (ax + (bx - ax) * frac, ay + (by - ay) * frac);
                        }
                    }
                }
            }
            return (tgt.x + t * tgt.vx, tgt.y + t * tgt.vy);
        }
        let dx = tgt.x - CENTER;
        let dy = tgt.y - CENTER;
        let r = (dx * dx + dy * dy).sqrt();
        if r > 1e-6 && r + tgt.radius < ROTATION_RADIUS_LIMIT {
            let cur_angle = dy.atan2(dx);
            let future_angle = cur_angle + self.angular_velocity * t;
            return (
                CENTER + r * future_angle.cos(),
                CENTER + r * future_angle.sin(),
            );
        }
        (tgt.x, tgt.y)
    }

    /// Fill an opponent action row `(MAX_PLANETS, 3)` with uniformly-random
    /// legal actions for `player_id`. For each owned source slot we flip a
    /// fair coin to launch; on a launch we sample a uniform target from the
    /// unified mine ∪ enemy table (excluding the source slot) and a uniform
    /// ship-percent bucket. Equivalent to the Python `random_opponent` but
    /// runs entirely in Rust and uses the env's per-instance `opp_rng` so
    /// draws don't perturb env physics RNG state.
    pub fn fill_random_opp_actions(&mut self, player_id: i32, out: &mut [f32]) {
        let caches = self.compute_step_caches();
        self.fill_random_opp_actions_with_caches(player_id, out, &caches);
    }

    /// Hot-path variant: reads per-player partition from the shared step cache.
    pub fn fill_random_opp_actions_with_caches(
        &mut self,
        player_id: i32,
        out: &mut [f32],
        caches: &StepCaches,
    ) {
        debug_assert_eq!(out.len(), MAX_PLANETS * 3);
        out.iter_mut().for_each(|v| *v = 0.0);
        let p_idx = if player_id >= 0 && (player_id as usize) < 4 {
            player_id as usize
        } else {
            return;
        };
        let mine = &caches.mine[p_idx];
        let enemy = &caches.enemy[p_idx];
        let n_mine = mine.len().min(MAX_PLANETS);
        let n_enemy = enemy.len().min(MAX_PLANETS);
        let total_targets = n_mine + n_enemy;
        if n_mine == 0 || total_targets <= 1 {
            return;
        }

        for mine_slot in 0..n_mine {
            if !self.opp_rng.gen_bool(0.5) {
                continue;
            }
            let src_idx = mine[mine_slot];
            if self.planets[src_idx].ships < 1.0 {
                continue;
            }

            let mut target_logit = self.opp_rng.gen_range(0..total_targets);
            if target_logit == mine_slot {
                target_logit = (target_logit + 1) % total_targets;
            }
            let ship_pct_bucket: u32 = self.opp_rng.gen_range(0..4);

            out[mine_slot * 3] = 1.0;
            out[mine_slot * 3 + 1] = target_logit as f32;
            out[mine_slot * 3 + 2] = ship_pct_bucket as f32;
        }
    }

    /// Compile one row of dense NN actions `(MAX_PLANETS, 3)` into an ACTION_DIM Rust buffer.
    ///
    /// nn_row layout: `[launch, target_logit, ship_pct_bucket]` for each
    /// **mine-block source slot**. `target_logit ∈ [0, TARGET_INDEX_DIM)`
    /// indexes into the unified target table = mine_block ++ enemy_block in
    /// the shared seat-canonical slot order (mirroring obs packing).
    ///
    /// Returns the number of *invalid* actions: the agent set `launch >= 0.5`
    /// for a source slot but the resulting (src, tgt) pair was rejected
    /// (target out of range, target == source, or source slot empty).
    /// Used by the shaping reward for the small invalid-action penalty.
    pub fn compile_nn_action_row(
        &self,
        player_id: i32,
        nn_row: &[f32],
        out_buf: &mut [f64],
    ) -> u32 {
        let caches = self.compute_step_caches();
        self.compile_nn_action_row_with_caches(player_id, nn_row, out_buf, &caches)
    }

    /// Hot-path variant: reads per-player partition from the shared step cache.
    pub fn compile_nn_action_row_with_caches(
        &self,
        player_id: i32,
        nn_row: &[f32],
        out_buf: &mut [f64],
        caches: &StepCaches,
    ) -> u32 {
        debug_assert_eq!(nn_row.len(), MAX_PLANETS * 3);
        debug_assert_eq!(out_buf.len(), ACTION_DIM);

        // Initialize all slots to no-op sentinel.
        for i in 0..MAX_ACTIONS {
            out_buf[i * 3] = -1.0;
            out_buf[i * 3 + 1] = 0.0;
            out_buf[i * 3 + 2] = 0.0;
        }

        let p_idx = if player_id >= 0 && (player_id as usize) < 4 {
            player_id as usize
        } else {
            return 0;
        };
        let mine: &[usize] = &caches.mine[p_idx];
        let enemy: &[usize] = &caches.enemy[p_idx];
        let n_mine = mine.len().min(MAX_PLANETS);
        let n_enemy = enemy.len().min(MAX_PLANETS);

        // Resolve a target_logit (slot index in the 88-wide unified table) to a
        // real planet index. Pad slots and out-of-range logits return None, so
        // the caller can flag them as invalid actions. This is the canonical
        // shared contract: the obs writer, action masks, policy head, and
        // action compiler all agree that slot k is the same entity in every
        // representation.
        let resolve_target = |logit: usize| -> Option<usize> {
            if logit < MAX_PLANETS {
                if logit < n_mine {
                    Some(mine[logit])
                } else {
                    None
                }
            } else if logit < TARGET_INDEX_DIM {
                let enemy_slot = logit - MAX_PLANETS;
                if enemy_slot < n_enemy {
                    Some(enemy[enemy_slot])
                } else {
                    None
                }
            } else {
                None
            }
        };

        let mut slot: usize = 0;
        let mut invalid: u32 = 0;

        for src_slot in 0..MAX_PLANETS {
            if slot >= MAX_ACTIONS {
                break;
            }
            let launch = nn_row[src_slot * 3];

            // Source slot beyond the mine block: no source available. Treat
            // a launch attempt here as invalid (the network ignored the mask).
            if src_slot >= n_mine {
                if launch >= 0.5 {
                    invalid += 1;
                }
                continue;
            }

            let src_planet_idx = mine[src_slot];
            let src = &self.planets[src_planet_idx];
            if src.ships < 1.0 {
                if launch >= 0.5 {
                    invalid += 1;
                }
                continue;
            }

            if launch < 0.5 {
                continue;
            }

            // Target logit is an integer in [0, TARGET_INDEX_DIM).
            let tgt_logit_raw = nn_row[src_slot * 3 + 1] as i64;
            if tgt_logit_raw < 0 || (tgt_logit_raw as usize) >= TARGET_INDEX_DIM {
                invalid += 1;
                continue;
            }
            let tgt_logit = tgt_logit_raw as usize;
            let tgt_planet_idx = match resolve_target(tgt_logit) {
                Some(i) => i,
                None => {
                    invalid += 1;
                    continue;
                }
            };
            if tgt_planet_idx == src_planet_idx {
                invalid += 1;
                continue;
            }
            let tgt = &self.planets[tgt_planet_idx];

            let bucket = nn_row[src_slot * 3 + 2] as usize;
            let ship_pct = match bucket {
                0 => 0.25,
                1 => 0.50,
                2 => 0.75,
                _ => 1.0,
            };
            let ships = ((src.ships as f32 * ship_pct) as i64).max(1) as f64;

            // Intercept prediction: solve for the firing angle that hits the
            // target's FUTURE position when the fleet arrives. The fleet flies
            // in a straight line at constant speed from `src + R*dir(θ)` (it
            // spawns at the source's edge in the firing direction); the target
            // follows its actual motion model (orbital arc / comet path /
            // static), not a tangent line.
            let log_1000 = 1000f64.ln();
            let speed_raw = 1.0 + (SHIP_SPEED - 1.0) * (ships.ln() / log_1000).powf(1.5);
            let speed = speed_raw.min(SHIP_SPEED).max(1.0);
            let r_offset = src.radius + 0.1;

            // Find the smallest t at which the fleet's reach equals the
            // distance to the target's predicted position at time t. The
            // fleet's reach after t steps is `r_offset + t * speed` (it
            // spawns at the source edge and moves `speed` per step). The
            // target's position is given by `predict_target_pos`.
            //
            // For static and slowly orbiting targets, simple fixed-point
            // iteration converges in 2-3 steps. For comets that move FAST
            // toward the source (closing rate near or exceeding fleet
            // speed), fixed-point iteration oscillates between "very far"
            // and "very near" estimates. We use a coarse-to-fine scan to
            // find the root robustly:
            //   1) Scan integer t = 0, 1, 2, ... up to MAX_INTERCEPT_T.
            //      Find the first t where the reach >= distance — this
            //      brackets the root in [t-1, t].
            //   2) Bisect inside that bracket for a few iterations to
            //      refine. (Linear interpolation works for monotone f,
            //      but bisection is robust to wiggles in path-table
            //      lookups.)
            //
            // If no integer t satisfies the reach (target outruns fleet
            // forever), fall back to the naive direct-aim angle.
            const MAX_INTERCEPT_T: i32 = 250;
            let f_at = |t: f64| -> f64 {
                let (px, py) = self.predict_target_pos(tgt, t.max(0.0));
                let ddx = px - src.x;
                let ddy = py - src.y;
                (ddx * ddx + ddy * ddy).sqrt() - (r_offset + t * speed)
            };

            // Adaptive scan cap: estimate how long the fleet would need to
            // close the current gap if the target moves at its worst-case
            // speed straight away from us. For static / slow-orbiting targets
            // this is ~10–30; only adversarial comets need the full 250.
            // If no bracket is found inside `t_cap`, we fall back to a full
            // scan up to MAX_INTERCEPT_T — the output stays identical, just
            // with the same cost as before in the rare bad case.
            let dist_now = {
                let dx0 = tgt.x - src.x;
                let dy0 = tgt.y - src.y;
                (dx0 * dx0 + dy0 * dy0).sqrt()
            };
            let target_max_speed: f64 = if tgt.is_comet { COMET_SPEED } else { 0.5 };
            let closing = (speed - target_max_speed).max(0.5);
            let t_cap_est = (((dist_now - r_offset).max(0.0) / closing).ceil() as i32 + 16)
                .clamp(8, MAX_INTERCEPT_T);

            let mut bracket_lo: f64 = 0.0;
            let mut bracket_hi: f64 = -1.0;
            let mut f_lo: f64 = f_at(0.0);
            for ti in 1..=t_cap_est {
                let t = ti as f64;
                let f = f_at(t);
                if f <= 0.0 {
                    bracket_lo = t - 1.0;
                    bracket_hi = t;
                    f_lo = f_at(bracket_lo);
                    let _ = f; // bracket found
                    break;
                }
            }
            // Fallback: hard scan to MAX_INTERCEPT_T if the adaptive cap
            // missed (e.g. comet outrunning the closing-rate estimate).
            if bracket_hi < 0.0 && t_cap_est < MAX_INTERCEPT_T {
                for ti in (t_cap_est + 1)..=MAX_INTERCEPT_T {
                    let t = ti as f64;
                    let f = f_at(t);
                    if f <= 0.0 {
                        bracket_lo = t - 1.0;
                        bracket_hi = t;
                        f_lo = f_at(bracket_lo);
                        break;
                    }
                }
            }

            let intercept_t = if bracket_hi < 0.0 {
                // No reachable intercept — aim directly at current position.
                0.0
            } else {
                // Bisection refine.
                let mut lo = bracket_lo;
                let mut hi = bracket_hi;
                let mut flo = f_lo;
                for _ in 0..16 {
                    let mid = 0.5 * (lo + hi);
                    let fmid = f_at(mid);
                    if (hi - lo) < 1e-3 {
                        break;
                    }
                    if (flo <= 0.0) == (fmid <= 0.0) {
                        lo = mid;
                        flo = fmid;
                    } else {
                        hi = mid;
                    }
                }
                0.5 * (lo + hi)
            };

            let (px, py) = if bracket_hi < 0.0 {
                (tgt.x, tgt.y)
            } else {
                self.predict_target_pos(tgt, intercept_t.max(0.0))
            };
            let angle = (py - src.y).atan2(px - src.x);
            let dirx = angle.cos();
            let diry = angle.sin();
            let spawn_x = src.x + dirx * (src.radius + 0.1);
            let spawn_y = src.y + diry * (src.radius + 0.1);
            let flight_steps = if bracket_hi < 0.0 {
                1.0
            } else {
                intercept_t.max(1.0)
            };
            let end_x = spawn_x + dirx * speed * flight_steps;
            let end_y = spawn_y + diry * speed * flight_steps;
            if point_segment_dist_sq(CENTER, CENTER, spawn_x, spawn_y, end_x, end_y)
                < SUN_RADIUS * SUN_RADIUS
            {
                continue;
            }

            // apply_action looks up the source by `planet.id`, not array
            // index — push the canonical id so this works after comet
            // expirations have shifted array indices.
            out_buf[slot * 3] = src.id as f64;
            out_buf[slot * 3 + 1] = angle;
            out_buf[slot * 3 + 2] = ships;
            slot += 1;
        }
        invalid
    }

    /// Reconstruct a playable `OrbitEnv` from raw Kaggle observation data.
    /// Used by `rs_mcts_rollout` to rebuild game state without the training harness.
    pub fn from_rollout_state(
        planets: &[(usize, i32, f64, f64, f64, f64, f64)], // (id,owner,x,y,radius,ships,prod)
        init_xy: &[[f64; 2]],                               // init (x,y) parallel to planets
        fleets: &[(usize, i32, f64, f64, f64, usize, f64)], // (id,owner,x,y,angle,from_pid,ships)
        comet_groups: &[(Vec<usize>, Vec<Vec<(f64, f64)>>, i64)], // (planet_ids,paths,path_index)
        step_count: usize,
        angular_velocity: f64,
        num_agents: usize,
        seed: u64,
    ) -> OrbitEnv {
        let comet_planet_ids: std::collections::HashSet<usize> = comet_groups
            .iter()
            .flat_map(|(pids, _, _)| pids.iter().copied())
            .collect();

        let env_planets: Vec<Planet> = planets
            .iter()
            .zip(init_xy.iter())
            .map(|(&(id, owner, x, y, radius, ships, production), &[ix, iy])| Planet {
                id,
                owner,
                x,
                y,
                radius,
                ships,
                production,
                init_x: ix,
                init_y: iy,
                is_comet: comet_planet_ids.contains(&id),
                vx: 0.0,
                vy: 0.0,
            })
            .collect();

        let env_fleets: Vec<Fleet> = fleets
            .iter()
            .map(|&(id, owner, x, y, angle, from_planet_id, ships)| Fleet {
                id,
                owner,
                x,
                y,
                angle,
                from_planet_id,
                ships,
            })
            .collect();

        let env_comets: Vec<CometGroup> = comet_groups
            .iter()
            .map(|(pids, paths, path_index)| CometGroup {
                planet_ids: pids.clone(),
                paths: paths.clone(),
                path_index: *path_index,
            })
            .collect();

        let next_fleet_id = env_fleets.iter().map(|f| f.id).max().unwrap_or(0) + 1;
        let next_planet_id = env_planets.iter().map(|p| p.id).max().unwrap_or(0) + 1;

        // initial_planets: same format as OrbitEnv field, using init_xy
        let initial_planets: Vec<(usize, i32, f64, f64, f64, f64, f64)> = planets
            .iter()
            .zip(init_xy.iter())
            .map(|(&(id, owner, _x, _y, radius, ships, production), &[ix, iy])| {
                (id, owner, ix, iy, radius, ships, production)
            })
            .collect();

        OrbitEnv {
            planets: env_planets,
            initial_planets,
            fleets: env_fleets,
            comets: env_comets,
            next_fleet_id,
            next_planet_id,
            step_count,
            angular_velocity,
            num_agents,
            episode_seed: seed,
            next_reset_seed: seed.wrapping_add(1),
            opp_rng: ChaCha8Rng::seed_from_u64(seed),
            done: false,
            rewards: vec![0.0f32; num_agents],
            phi_prev: vec![0.0f64; num_agents],
            prod_per_planet_initial: 0.0,
        }
    }
}

/// Generate raw `(planet_id, angle, ships)` actions for one player without StepCaches.
/// Output slice must have length `ACTION_DIM`. Planets without ships or not owned are skipped.
pub(crate) fn fill_random_raw_actions(
    env: &OrbitEnv,
    player_id: usize,
    rng: &mut impl Rng,
    out: &mut [f64],
) {
    debug_assert_eq!(out.len(), ACTION_DIM);
    out.chunks_exact_mut(3).for_each(|c| {
        c[0] = -1.0;
        c[1] = 0.0;
        c[2] = 0.0;
    });
    let n = env.planets.len();
    if n < 2 {
        return;
    }
    let mut slot = 0usize;
    for pi in 0..n {
        if slot >= MAX_ACTIONS {
            break;
        }
        let src = &env.planets[pi];
        if src.owner != player_id as i32 || src.ships < 1.0 {
            continue;
        }
        if !rng.gen_bool(0.5) {
            continue;
        }
        let t_raw = rng.gen_range(0..n - 1);
        let tgt_idx = if t_raw >= pi { t_raw + 1 } else { t_raw };
        let tgt = &env.planets[tgt_idx];
        let angle = (tgt.y - src.y).atan2(tgt.x - src.x);
        // Reject launches that travel through the sun
        let dirx = angle.cos();
        let diry = angle.sin();
        let spawn_x = src.x + dirx * (src.radius + 0.1);
        let spawn_y = src.y + diry * (src.radius + 0.1);
        if point_segment_dist_sq(CENTER, CENTER, spawn_x, spawn_y, tgt.x, tgt.y)
            < SUN_RADIUS * SUN_RADIUS
        {
            continue;
        }
        const FRACS: [f64; 4] = [0.25, 0.5, 0.75, 1.0];
        let ships = (src.ships * FRACS[rng.gen_range(0..4)]).max(1.0);
        out[slot * 3] = src.id as f64;
        out[slot * 3 + 1] = angle;
        out[slot * 3 + 2] = ships;
        slot += 1;
    }
}

/// Binary 1/0 score: 1.0 if `player_id` has strictly more total ships than every opponent.
pub(crate) fn binary_score(env: &OrbitEnv, player_id: usize) -> f64 {
    let mut per = vec![0.0f64; env.num_agents];
    for p in &env.planets {
        if p.owner >= 0 && (p.owner as usize) < env.num_agents {
            per[p.owner as usize] += p.ships;
        }
    }
    for f in &env.fleets {
        if (f.owner as usize) < env.num_agents {
            per[f.owner as usize] += f.ships;
        }
    }
    let mine = per[player_id];
    let best_enemy = per
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != player_id)
        .map(|(_, &s)| s)
        .fold(0.0f64, f64::max);
    if mine > best_enemy {
        1.0
    } else {
        0.0
    }
}
