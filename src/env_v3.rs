use crate::env::{
    OrbitEnv, Planet, StepCaches, ACTION_DIM, BOARD_SIZE, CENTER, COMET_SPAWN_STEPS, COMET_SPEED,
    EPISODE_STEPS, GLOBAL_FEATS, MAX_PLANETS, MAX_TOTAL_PROD, MY_PLANET_BLOCK, OBS_DIM,
    PLANET_FEATS, ROTATION_RADIUS_LIMIT, SHIP_SPEED,
};
use rand::Rng;

pub const V3_MAX_NORMAL_PLANETS: usize = 44;
pub const V3_PLANET_FEATS: usize = 45;
pub const V3_GLOBAL_FEATS: usize = 30;
pub const V3_PLAYER_FEATS: usize = 28;
pub const V3_QUADRANT_FEATS: usize = 26;
pub const V3_BOARDSPEC_FEATS: usize = 22;
pub const V3_EXPANSION_FEATS: usize = 14;
pub const V3_MAX_EXPANSION_CANDIDATES: usize = 8;

pub const V3_MY_PLANET_BLOCK: usize = V3_MAX_NORMAL_PLANETS * V3_PLANET_FEATS;
pub const V3_ENEMY_PLANET_BLOCK: usize = V3_MAX_NORMAL_PLANETS * V3_PLANET_FEATS;
pub const V3_PLAYER_BLOCK: usize = 4 * V3_PLAYER_FEATS;
pub const V3_QUADRANT_BLOCK: usize = 4 * V3_QUADRANT_FEATS;
pub const V3_BOARDSPEC_BLOCK: usize = V3_BOARDSPEC_FEATS;
pub const V3_EXPANSION_BLOCK: usize = V3_MAX_EXPANSION_CANDIDATES * V3_EXPANSION_FEATS;
pub const V3_TARGET_MASK_BLOCK: usize = V3_MAX_NORMAL_PLANETS * V3_TARGET_INDEX_DIM;
pub const V3_OBS_DIM: usize = V3_MY_PLANET_BLOCK
    + V3_ENEMY_PLANET_BLOCK
    + V3_PLAYER_BLOCK
    + V3_QUADRANT_BLOCK
    + V3_BOARDSPEC_BLOCK
    + V3_EXPANSION_BLOCK
    + V3_GLOBAL_FEATS
    + V3_TARGET_MASK_BLOCK;

pub const V3_LAUNCH_CHOICES: usize = 3;
pub const V3_SHIP_BUCKETS: usize = 5;
pub const V3_TARGET_INDEX_DIM: usize = 2 * V3_MAX_NORMAL_PLANETS;
pub const V3_ACTION_CHANNELS: usize = 3;
pub const V3_ACTION_DIM: usize = V3_MAX_NORMAL_PLANETS * V3_ACTION_CHANNELS;
pub const V3_ACTION_LOGITS_PER_PLANET: usize =
    V3_LAUNCH_CHOICES + V3_TARGET_INDEX_DIM + V3_SHIP_BUCKETS;

pub const V3_SOURCE_MODE_PCTS: [f64; 5] = [0.10, 0.25, 0.50, 0.75, 1.00];
pub const V3_TARGET_MODE_PCTS: [f64; 5] = [0.33, 0.60, -1.0, 1.50, 2.00];
pub const V3_SHAPING_SCALE: f32 = 0.2;
pub const V3_SHAPING_GAMMA: f32 = 1.0;
pub const V3_INVALID_PENALTY: f32 = 0.0001; // MAX of 0.005*f instead of 0.5*f where f can be greater than 1.
pub const V3_REWARD_CLIP: f32 = 2.0;
pub const V3_USE_START_AWARE_BOARD_SPEC: bool = false;
const V3_COMET_EVAC_THRESHOLD: i64 = 8;
const V3_CLUSTER_DISTANCE_CLIP: f64 = 25.0;
const EXACT_COST_D: usize = 140;
const EXACT_COST_P: usize = 5;
const EXACT_COST_B: usize = 1000;
const EXACT_COST_ENTRY_BYTES: usize = 4;
const EXACT_COST_LUT_BYTES: &[u8] = include_bytes!("exact_cost_lut.bin");

pub const CLAMP_FACTOR_20000: f64 = 1000.0;
pub const CLAMP_FACTOR_4000: f64 = 1000.0;
pub const CLAMP_FACTOR_5000: f64 = 1000.0;
pub const CLAMP_FACTOR_25000: f64 = 1000.0;
pub const CLAMP_FACTOR_15000: f64 = 1000.0;
pub const CLAMP_FACTOR_18000: f64 = 1000.0;
pub const CLAMP_FACTOR_10000: f64 = 1000.0;
pub const CLAMP_FACTOR_12000: f64 = 1000.0;
pub const CLAMP_FACTOR_2500: f64 = 1000.0;
pub const CLAMP_FACTOR_500: f64 = 1000.0;

pub fn zero_v3_non_core_observation(out: &mut [f32]) {
    debug_assert_eq!(out.len(), V3_OBS_DIM);

    for block_start in [0, V3_MY_PLANET_BLOCK] {
        for slot in 0..V3_MAX_NORMAL_PLANETS {
            let base = block_start + slot * V3_PLANET_FEATS;
            out[base + 33..base + V3_PLANET_FEATS].fill(0.0);
        }
    }

    let non_core_start = V3_MY_PLANET_BLOCK + V3_ENEMY_PLANET_BLOCK;
    let target_mask_start = V3_OBS_DIM - V3_TARGET_MASK_BLOCK;
    out[non_core_start..target_mask_start].fill(0.0);
}

#[inline]
pub fn convert_v2_triplet_to_v3(launch: f32, target: f32, bucket: f32) -> [f32; 3] {
    let v3_launch = if launch >= 0.5 { 2.0 } else { 0.0 };
    let v3_bucket = (bucket + 1.0).clamp(1.0, 4.0);
    [v3_launch, target, v3_bucket]
}

#[inline]
pub fn convert_v3_triplet_to_v2(launch_mode: f32, target: f32, bucket: f32) -> [f32; 3] {
    let v2_launch = if launch_mode > 0.0 { 1.0 } else { 0.0 };
    let v2_bucket = (bucket - 1.0).clamp(0.0, 3.0);
    [v2_launch, target, v2_bucket]
}

const ECON_MEAN: [f64; 10] = [
    7.1062,
    74.85759999999995,
    2.6691170238095245,
    0.31786861111111137,
    0.264826932679241,
    670.2036000000003,
    10.031662438316339,
    24.945749999999997,
    2.672612500000001,
    0.0062992982619961765,
];
const ECON_SCALE: [f64; 10] = [
    1.3458534689928172,
    16.62472021539008,
    0.5443004094596151,
    0.17722703580387242,
    0.060735709832472416,
    185.6559316236353,
    3.302746477746066,
    6.812685598389227,
    0.6104482880177078,
    0.0024797244860316524,
];
const ECON_CENTERS: [[f64; 10]; 4] = [
    [
        0.13677924582044132,
        -0.027130993820299945,
        -0.16633460915849457,
        -0.12366573364292563,
        0.38659241566799296,
        0.9009155162365111,
        0.6737745500221253,
        0.8812421540462784,
        -0.15477380391280704,
        -0.5553145483857094,
    ],
    [
        -0.5491988492801739,
        0.6178637373516287,
        1.2557103559546599,
        1.1429826665732847,
        -0.8708529911273012,
        -0.4197711922433684,
        -0.7358305930622048,
        -0.06009766114629388,
        1.181525221999947,
        0.4861549242975304,
    ],
    [
        0.4857213506556693,
        0.2433362515079248,
        -0.21270379762837546,
        -0.18623300917829355,
        0.44271296042789743,
        -0.3547564522343258,
        -0.5579133434287474,
        -0.732927419677278,
        -0.18186451350727403,
        0.5329327984424864,
    ],
    [
        -0.2563349172970049,
        -1.2674261107142855,
        -1.185945022629117,
        -1.1321577897728614,
        -0.08066118284201172,
        -0.07725373128390374,
        1.0541978392720255,
        0.0946744273324193,
        -1.1501560937546285,
        -0.8240551250073836,
    ],
];
const ORBIT_MEAN: [f64; 8] = [
    0.03743939871064221,
    174.4545190518408,
    0.3891623412698412,
    0.6108376587301584,
    0.37213140675749207,
    32.66951538498279,
    1.2232432801992306,
    8.672177377380375,
];
const ORBIT_SCALE: [f64; 8] = [
    0.007196722051941216,
    35.05968087519222,
    0.09014201534465772,
    0.09014201534465772,
    0.11888388229159125,
    2.1304412770039876,
    0.24948208869031083,
    2.0730040519228323,
];
const ORBIT_CENTERS: [[f64; 8]; 4] = [
    [
        -0.9362469683233302,
        0.931397422573648,
        0.37392914444151104,
        -0.3739291444415086,
        0.26258478254046,
        0.14379372536447735,
        -0.8475830384619373,
        -0.34058347859662036,
    ],
    [
        0.7562456647175814,
        -0.7524005823094955,
        -0.7032581602628901,
        0.7032581602628928,
        -0.580458195671343,
        -0.052396120164659075,
        0.6863390365040974,
        0.09988945554553941,
    ],
    [
        0.8084279223955486,
        -0.7974595892442886,
        0.6936921446989545,
        -0.6936921446989537,
        0.5653050617702445,
        0.3342799930999717,
        0.8820112515633328,
        -0.39847118689555316,
    ],
    [
        -0.6241131965456508,
        0.6057266662664422,
        -1.3131583286034179,
        1.3131583286034194,
        -0.9409793371310576,
        -1.0533633993552276,
        -0.9065547786844003,
        1.6524313377017414,
    ],
];
const SPATIAL_MEAN: [f64; 8] = [
    13.055763765614154,
    62.87341874831136,
    18.8777890304056,
    27.994413339678886,
    88.93899755343237,
    0.1644039078327932,
    22.0329,
    13.048588046975409,
];
const SPATIAL_SCALE: [f64; 8] = [
    2.9935790566692404,
    7.903783545049734,
    4.012169065101556,
    5.845619336624227,
    20.73548373056928,
    0.05012948332210943,
    4.489924007152018,
    1.7146675355492167,
];
const SPATIAL_CENTERS: [[f64; 8]; 4] = [
    [
        0.07260932236059386,
        0.4451702945431365,
        0.3923331709926387,
        1.0475736865940517,
        0.4007031307115339,
        0.09621942556938864,
        -1.049678903436713,
        0.7024161830878239,
    ],
    [
        -0.31941980336909426,
        0.6306398560826889,
        -0.3875998255193301,
        -0.45464893037678983,
        0.7164221295997293,
        -0.14948610207460353,
        0.7537478341230269,
        -0.5961162429364508,
    ],
    [
        -0.49470512493552626,
        -1.1536466054879053,
        -0.5582383458176416,
        -0.7083945337487405,
        -1.1418507408545215,
        0.6712103386326912,
        0.16544243661525623,
        -0.3872935087921476,
    ],
    [
        1.7858492515019802,
        0.5336102110890553,
        1.6297208031668993,
        1.1849944211336247,
        0.3692401418379257,
        -1.3354715361145608,
        -0.6329391898637027,
        1.2766925284375408,
    ],
];

include!("board_spec_start_constants.rs");

#[derive(Clone, Debug)]
pub struct BoardSpec {
    pub economy_cluster: u8,
    pub orbit_cluster: u8,
    pub spatial_cluster: u8,
    pub economy_distances: [f64; 4],
    pub orbit_distances: [f64; 4],
    pub spatial_distances: [f64; 4],
    pub raw: [f64; 10],
    pub player_raw: [[f64; 10]; 4],
}

impl Default for BoardSpec {
    fn default() -> Self {
        Self {
            economy_cluster: 0,
            orbit_cluster: 0,
            spatial_cluster: 0,
            economy_distances: [0.0; 4],
            orbit_distances: [0.0; 4],
            spatial_distances: [0.0; 4],
            raw: [0.0; 10],
            player_raw: [[0.0; 10]; 4],
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExpansionCandidate {
    pub target_slot: usize,
    pub source_slot: usize,
    pub target_planet_idx: usize,
    pub source_planet_idx: usize,
    pub score: f64,
    pub future_cost: f64,
    pub eta: f64,
    pub opponent_eta: f64,
    pub eta_advantage: f64,
    pub safe_send_fraction: f64,
    pub source_vulnerability_after_launch: f64,
    pub quadrant_id: usize,
    pub path_crosses_sun: bool,
    pub roi: f64,
}

#[derive(Clone, Copy, Debug)]
struct V3RoutePlan {
    angle: f64,
    eta: f64,
    crosses_sun: bool,
}

const V3_Q_ALL: usize = 4;

#[derive(Clone, Copy, Debug, Default)]
pub struct V3ThreatCache {
    pub inbound_to_player_by_owner_q: [[[f64; 5]; 4]; 4],
    pub planet_hit_25_by_owner_q: [[[f64; 5]; 4]; 4],
    pub planet_hit_50_by_owner_q: [[[f64; 5]; 4]; 4],
    pub reinforce_25_by_player_q: [[f64; 5]; 4],
    pub pressure_between: [[f64; 4]; 4],
    pub frontier_ships: [[f64; 4]; 4],
    pub border_adjacency: [[f64; 4]; 4],
    pub border_adjacency_quadrant: [[f64; 4]; 4],
}

impl V3ThreatCache {
    #[inline]
    fn q_idx(quadrant: Option<usize>) -> usize {
        quadrant.unwrap_or(V3_Q_ALL)
    }

    #[inline]
    pub fn inbound(
        &self,
        viewer: usize,
        owner_filter: Option<usize>,
        quadrant: Option<usize>,
    ) -> f64 {
        let q = Self::q_idx(quadrant);
        if let Some(owner) = owner_filter {
            return self.inbound_to_player_by_owner_q[viewer][owner][q];
        }
        let mut total = 0.0;
        for owner in 0..4 {
            if owner != viewer {
                total += self.inbound_to_player_by_owner_q[viewer][owner][q];
            }
        }
        total
    }

    #[inline]
    pub fn hit_25(
        &self,
        viewer: usize,
        owner_filter: Option<usize>,
        quadrant: Option<usize>,
    ) -> f64 {
        let q = Self::q_idx(quadrant);
        if let Some(owner) = owner_filter {
            return self.inbound_to_player_by_owner_q[viewer][owner][q]
                + self.planet_hit_25_by_owner_q[viewer][owner][q];
        }
        let mut total = 0.0;
        for owner in 0..4 {
            if owner != viewer {
                total += self.inbound_to_player_by_owner_q[viewer][owner][q]
                    + self.planet_hit_25_by_owner_q[viewer][owner][q];
            }
        }
        total
    }

    #[inline]
    pub fn hit_50(
        &self,
        viewer: usize,
        owner_filter: Option<usize>,
        quadrant: Option<usize>,
    ) -> f64 {
        let q = Self::q_idx(quadrant);
        if let Some(owner) = owner_filter {
            return self.inbound_to_player_by_owner_q[viewer][owner][q]
                + self.planet_hit_50_by_owner_q[viewer][owner][q];
        }
        let mut total = 0.0;
        for owner in 0..4 {
            if owner != viewer {
                total += self.inbound_to_player_by_owner_q[viewer][owner][q]
                    + self.planet_hit_50_by_owner_q[viewer][owner][q];
            }
        }
        total
    }

    #[inline]
    pub fn reinforce_25(&self, viewer: usize, quadrant: Option<usize>) -> f64 {
        self.reinforce_25_by_player_q[viewer][Self::q_idx(quadrant)]
    }
}

pub struct V3StepCaches {
    pub base: StepCaches,
    pub board_spec: BoardSpec,
    pub mine: [Vec<usize>; 4],
    pub enemy: [Vec<usize>; 4],
    pub planet_ships: [f64; 4],
    pub fleet_ships: [f64; 4],
    pub controlled_ships: [f64; 4],
    pub owned_prod: [f64; 4],
    pub owned_planets: [u32; 4],
    pub fleet_count: [u32; 4],
    pub centroid: [(f64, f64, f64); 4],
    pub rank_by_ships: [u8; 4],
    pub rank_by_prod: [u8; 4],
    pub quadrant_ships: [[f64; 4]; 4],
    pub quadrant_prod: [[f64; 4]; 4],
    pub quadrant_planets: [[u32; 4]; 4],
    pub neutral_ships: f64,
    pub neutral_prod: f64,
    pub enemy_owned_planets: [u32; 4],
    pub global_enemy_hit_25: [f64; 4],
    pub global_reinforce_25: [f64; 4],
    pub threat: V3ThreatCache,
    pub nearest_own_eta: Vec<[f64; 4]>,
    pub nearest_enemy_eta: Vec<[f64; 4]>,
    pub future_capture_cost: Vec<[f64; 4]>,
    pub source_reserve: Vec<[f64; 4]>,
    pub enemy_hit_25: Vec<[f64; 4]>,
    pub enemy_hit_50: Vec<[f64; 4]>,
    pub reinforce_25: Vec<[f64; 4]>,
    pub vulnerability_25: Vec<[f64; 4]>,
    pub inbound_friendly_ships: Vec<[f64; 4]>,
    pub inbound_enemy_ships: Vec<[f64; 4]>,
    pub path_crosses_sun_from_nearest_own: Vec<[bool; 4]>,
    pub player_pair: [[V3PlayerPairSummary; 4]; 4],
    pub quadrant_summary: [[V3QuadrantSummary; 4]; 4],
    pub expansion_candidates: [Vec<ExpansionCandidate>; 4],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct V3CacheProfile {
    pub base_ns: u64,
    pub partition_ns: u64,
    pub aggregate_ns: u64,
    pub centroid_ns: u64,
    pub feature_matrix_ns: u64,
    pub threat_cache_ns: u64,
    pub global_threat_ns: u64,
    pub pair_pressure_ns: u64,
    pub quadrant_summary_ns: u64,
    pub expansion_ns: u64,
    pub expansion_route_solves: u64,
    pub expansion_sort_comparisons: u64,
    pub sqrt_calls_est: u64,
    pub ln_calls_est: u64,
    pub powf_calls_est: u64,
    pub atan2_calls_est: u64,
    pub sincos_calls_est: u64,
    pub planet_pair_scans_est: u64,
    pub fleet_scans_est: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct V3PlayerPairSummary {
    pub pressure: f64,
    pub pressure_from_viewer: f64,
    pub frontier_ships: f64,
    pub border_adjacency: f64,
    pub hit_25: f64,
    pub hit_50: f64,
    pub inbound_to_my_planets: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct V3QuadrantSummary {
    pub neutral_ships: f64,
    pub neutral_prod: f64,
    pub opp_ships: [f64; 4],
    pub opp_prod: [f64; 4],
    pub my_inbound: f64,
    pub enemy_inbound: f64,
    pub enemy_hit_25: f64,
    pub reinforce_25: f64,
    pub defense: f64,
    pub vulnerable_count: f64,
    pub border_adjacency: f64,
    pub second_front_risk: f64,
    pub avg_eta_from_me: f64,
    pub avg_eta_from_enemy: f64,
    pub sun_fraction: f64,
}

#[inline(always)]
fn b_norm(v: f64) -> f32 {
    (2.0 * v.clamp(0.0, 1.0) - 1.0) as f32
}

#[inline(always)]
fn s_norm(v: f64, scale: f64) -> f32 {
    (v / scale).clamp(-1.0, 1.0) as f32
}

#[inline(always)]
fn bin_norm(v: bool) -> f32 {
    if v {
        1.0
    } else {
        -1.0
    }
}

#[inline(always)]
fn enemy_owner_norm_v3(num_agents: usize, p_idx: usize, owner: i32) -> f32 {
    if owner < 0 {
        return -1.0;
    }
    let (cw_p, ccw_p, diag_p) = seat_relative_owners_v3(num_agents, p_idx);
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

#[inline(always)]
fn seat_relative_owners_v3(num_agents: usize, p_idx: usize) -> (i32, i32, i32) {
    if num_agents == 2 {
        if p_idx == 0 {
            (-1, -1, 1)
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
fn seat_canonical_transform_v3(num_agents: usize, p_idx: usize) -> (f64, f64, f64, f64, f64, f64) {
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
fn rot_norm_v3(p: f64, c: f64, board_half: f64) -> f32 {
    (((p - c) / board_half) as f32).clamp(-1.0, 1.0)
}

#[inline(always)]
fn dist(ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let dx = ax - bx;
    let dy = ay - by;
    (dx * dx + dy * dy).sqrt()
}

#[inline(always)]
fn point_segment_dist_sq(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let dx = bx - ax;
    let dy = by - ay;
    let l2 = dx * dx + dy * dy;
    if l2 <= 1e-12 {
        let ex = px - ax;
        let ey = py - ay;
        return ex * ex + ey * ey;
    }
    let t = (((px - ax) * dx + (py - ay) * dy) / l2).clamp(0.0, 1.0);
    let qx = ax + t * dx;
    let qy = ay + t * dy;
    let ex = px - qx;
    let ey = py - qy;
    ex * ex + ey * ey
}

#[inline(always)]
fn crosses_sun(ax: f64, ay: f64, bx: f64, by: f64) -> bool {
    point_segment_dist_sq(CENTER, CENTER, ax, ay, bx, by)
        < crate::env::SUN_RADIUS * crate::env::SUN_RADIUS
}

fn kmeans_distances<const N: usize>(
    x: &[f64; N],
    mean: &[f64; N],
    scale: &[f64; N],
    centers: &[[f64; N]; 4],
) -> ([f64; 4], u8) {
    let mut z = [0.0; N];
    for i in 0..N {
        z[i] = (x[i] - mean[i]) / scale[i].max(1e-12);
    }
    let mut d = [0.0; 4];
    let mut best = 0usize;
    for c in 0..4 {
        let mut acc = 0.0;
        for i in 0..N {
            let e = centers[c][i] - z[i];
            acc += e * e;
        }
        d[c] = acc;
        if d[c] < d[best] {
            best = c;
        }
    }
    (d, best as u8)
}

fn median_sorted(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else if values.len() % 2 == 1 {
        values[values.len() / 2]
    } else {
        let hi = values.len() / 2;
        (values[hi - 1] + values[hi]) * 0.5
    }
}

// CHANGED
// #[inline(always)]
// fn owner_relation(num_agents: usize, player_id: usize, owner: i32) -> usize {
//     if owner == player_id as i32 {
//         0
//     } else if owner < 0 {
//         1
//     } else if num_agents == 2 {
//         4
//     } else {
//         let rel = (owner as usize + num_agents - player_id) % num_agents;
//         match rel {
//             1 => 2,
//             3 => 3,
//             2 => 4,
//             _ => 1,
//         }
//     }
// }

#[inline(always)]
fn owner_relation(num_agents: usize, player_id: usize, owner: i32) -> usize {
    if owner == player_id as i32 {
        return 0; // self
    }

    if owner < 0 {
        return 1; // neutral
    }

    if num_agents == 2 {
        return 4; // only opponent; keep old 2p encoding
    }

    let (cw_p, ccw_p, diag_p) = seat_relative_owners_v3(num_agents, player_id);

    if owner == ccw_p {
        2 // same slot/relation player 0 used for owner 1
    } else if owner == diag_p {
        3 // same slot/relation player 0 used for owner 3
    } else if owner == cw_p {
        4 // same slot/relation player 0 used for owner 2
    } else {
        1
    }
}

// CHANGE
// #[inline(always)]
// fn quadrant_id_for_player(num_agents: usize, player_id: usize, x: f64, y: f64) -> usize {
//     let dx = x - CENTER;
//     let dy = y - CENTER;
//     let world = if dx >= 0.0 && dy >= 0.0 {
//         0
//     } else if dx < 0.0 && dy >= 0.0 {
//         1
//     } else if dx >= 0.0 && dy < 0.0 {
//         2
//     } else {
//         3
//     };
//     if num_agents == 2 {
//         if player_id == 0 {
//             world
//         } else {
//             (world + 2) % 4
//         }
//     } else {
//         (world + 4 - player_id.min(3)) % 4
//     }
// }

// fn ranks_desc(values: [f64; 4]) -> [u8; 4] {
//     let mut order = [0usize, 1, 2, 3];
//     order.sort_by(|a, b| {
//         values[*b]
//             .partial_cmp(&values[*a])
//             .unwrap_or(std::cmp::Ordering::Equal)
//     });
//     let mut ranks = [3u8; 4];
//     for (rank, idx) in order.iter().enumerate() {
//         ranks[*idx] = rank as u8;
//     }
//     ranks
// }

#[inline(always)]
fn quadrant_from_centered(dx: f64, dy: f64) -> usize {
    if dx >= 0.0 && dy >= 0.0 {
        0
    } else if dx < 0.0 && dy >= 0.0 {
        1
    } else if dx >= 0.0 && dy < 0.0 {
        2
    } else {
        3
    }
}

#[inline(always)]
fn quadrant_id_for_player(num_agents: usize, player_id: usize, x: f64, y: f64) -> usize {
    let (xx, xy, yx, yy, ox, oy) = seat_canonical_transform_v3(num_agents, player_id);

    let tx = ox + xx * x + xy * y;
    let ty = oy + yx * x + yy * y;

    quadrant_from_centered(tx - CENTER, ty - CENTER)
}

fn ranks_desc(values: [f64; 4], active_agents: usize) -> [u8; 4] {
    const EPS: f64 = 1e-9;

    let active = active_agents.min(4);
    let mut ranks = [3u8; 4];

    for i in 0..active {
        let vi = if values[i].is_finite() {
            values[i]
        } else {
            f64::NEG_INFINITY
        };

        let tol = EPS * vi.abs().max(1.0);
        let mut rank = 0u8;

        for j in 0..active {
            let vj = if values[j].is_finite() {
                values[j]
            } else {
                f64::NEG_INFINITY
            };

            // Strictly greater only. Equal/tied values get the same rank.
            if vj > vi + tol {
                rank += 1;
            }
        }

        ranks[i] = rank.min(3);
    }

    ranks
}
// CHANGE DONE

impl OrbitEnv {
    fn board_spec_raw_for_player_v3(
        &self,
        player_id: usize,
        total_prod: f64,
        total_neutral_ships: f64,
        neutral_prod: f64,
        rotating_frac: f64,
        prod_gini: f64,
    ) -> [f64; 10] {
        let n = self.planets.len().max(1) as f64;
        let home = self.planets.iter().find(|p| p.owner == player_id as i32);
        // CHANGED
        // let enemy_home = self
        //     .planets
        //     .iter()
        //     .find(|p| p.owner >= 0 && p.owner != player_id as i32);
        let home_enemy_dist = if let Some(h) = home {
            self.planets
                .iter()
                .filter(|p| p.owner >= 0 && p.owner != player_id as i32)
                .map(|e| dist(h.x, h.y, e.x, e.y))
                .fold(f64::INFINITY, f64::min)
        } else {
            0.0
        };

        let mut nearest_neutrals: Vec<(f64, usize)> = if let Some(h) = home {
            self.planets
                .iter()
                .enumerate()
                .filter(|(_, p)| p.owner < 0)
                .map(|(i, p)| (dist(h.x, h.y, p.x, p.y), i))
                .collect()
        } else {
            Vec::new()
        };
        nearest_neutrals.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let nearest_neutral = nearest_neutrals.first().map(|(d, _)| *d).unwrap_or(0.0);
        let near8_value = if nearest_neutrals.is_empty() {
            0.0
        } else {
            nearest_neutrals
                .iter()
                .take(8)
                .map(|(d, i)| {
                    self.planets[*i].production / ((self.planets[*i].ships + 1.0) * (d + 1.0))
                })
                .sum::<f64>()
                / nearest_neutrals.len().min(8).max(1) as f64
        };
        // CHANGED
        // let home_enemy_dist = if let (Some(h), Some(e)) = (home, enemy_home) {
        //     dist(h.x, h.y, e.x, e.y)
        // } else {
        //     0.0
        // };
        let home_enemy_dist = if home_enemy_dist.is_finite() {
            home_enemy_dist
        } else {
            0.0
        };

        let (accessible_neutral_count, sun_blocked_frac) = if let Some(h) = home {
            let neutrals: Vec<_> = self.planets.iter().filter(|p| p.owner < 0).collect();
            let blocked = neutrals
                .iter()
                .filter(|p| crosses_sun(h.x, h.y, p.x, p.y))
                .count() as f64;
            let total = neutrals.len().max(1) as f64;
            (neutrals.len() as f64 - blocked, blocked / total)
        } else {
            (0.0, 0.0)
        };
        [
            total_prod / n,
            total_neutral_ships,
            accessible_neutral_count,
            total_neutral_ships / neutral_prod.max(1.0),
            near8_value,
            nearest_neutral,
            home_enemy_dist,
            sun_blocked_frac,
            rotating_frac,
            prod_gini,
        ]
    }

    fn board_spec_start_raw_for_player_v3(&self, player_id: usize) -> [f64; 10] {
        let Some(home) = self.planets.iter().find(|p| p.owner == player_id as i32) else {
            return [0.0; 10];
        };
        let home_orbital_radius = dist(home.init_x, home.init_y, CENTER, CENTER);
        let home_is_rotating = (!home.is_comet
            && home_orbital_radius + home.radius < ROTATION_RADIUS_LIMIT)
            as u8 as f64;
        let edge_min = home
            .x
            .min(BOARD_SIZE - home.x)
            .min(home.y)
            .min(BOARD_SIZE - home.y);
        let edge_max = home
            .x
            .max(BOARD_SIZE - home.x)
            .max(home.y)
            .max(BOARD_SIZE - home.y);
        let mut home_enemy_dist = self
            .planets
            .iter()
            .filter(|p| p.owner >= 0 && p.owner != player_id as i32)
            .map(|p| dist(home.x, home.y, p.x, p.y))
            .fold(f64::INFINITY, f64::min);
        if !home_enemy_dist.is_finite() {
            home_enemy_dist = 0.0;
        }

        let mut near10_neutral_count = 0.0;
        let mut near15_neutral_count = 0.0;
        let mut near15_total_prod = 0.0;
        let mut near15_value_sum = 0.0;
        for p in self
            .planets
            .iter()
            .filter(|p| p.id != home.id && p.owner < 0)
        {
            let d = dist(home.x, home.y, p.x, p.y);
            if d <= 10.0 {
                near10_neutral_count += 1.0;
            }
            if d <= 15.0 {
                near15_neutral_count += 1.0;
                near15_total_prod += p.production;
                near15_value_sum += p.production / ((p.ships + 1.0) * (d + 1.0));
            }
        }
        let near15_value = if near15_neutral_count > 0.0 {
            near15_value_sum / near15_neutral_count
        } else {
            0.0
        };

        [
            home.production,
            home_is_rotating,
            home_orbital_radius,
            edge_min,
            edge_max,
            near10_neutral_count,
            near15_neutral_count,
            near15_total_prod,
            near15_value,
            home_enemy_dist,
        ]
    }

    fn compute_board_spec_v3_start_aware(&self) -> BoardSpec {
        let mut spec = BoardSpec::default();
        let n = self.planets.len().max(1) as f64;
        let num_groups = (self.planets.len() as f64) / 4.0;
        let total_prod: f64 = self.planets.iter().map(|p| p.production).sum();
        let total_neutral_ships: f64 = self
            .planets
            .iter()
            .filter(|p| p.owner < 0)
            .map(|p| p.ships)
            .sum();
        let neutral_prod: f64 = self
            .planets
            .iter()
            .filter(|p| p.owner < 0)
            .map(|p| p.production)
            .sum();
        let rotating_planets: Vec<_> = self
            .planets
            .iter()
            .filter(|p| {
                !p.is_comet
                    && dist(p.init_x, p.init_y, CENTER, CENTER) + p.radius < ROTATION_RADIUS_LIMIT
            })
            .collect();
        let static_planets: Vec<_> = self
            .planets
            .iter()
            .filter(|p| {
                p.is_comet
                    || dist(p.init_x, p.init_y, CENTER, CENTER) + p.radius >= ROTATION_RADIUS_LIMIT
            })
            .collect();
        let rotating = rotating_planets.len() as f64;
        let static_count = (n - rotating).max(0.0);

        let mut prod_values: Vec<f64> =
            self.planets.iter().map(|p| p.production.max(0.0)).collect();
        prod_values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let prod_sum = prod_values.iter().sum::<f64>().max(1.0);
        let mut gini_acc = 0.0;
        for (i, v) in prod_values.iter().enumerate() {
            gini_acc += (2.0 * (i as f64 + 1.0) - n - 1.0) * *v;
        }
        let prod_gini = (gini_acc / (n * prod_sum)).clamp(0.0, 1.0);

        let home0 = self.planets.iter().find(|p| p.owner == 0);
        let mut nearest_neutrals: Vec<(f64, usize)> = if let Some(h) = home0 {
            self.planets
                .iter()
                .enumerate()
                .filter(|(_, p)| p.owner < 0)
                .map(|(i, p)| (dist(h.x, h.y, p.x, p.y), i))
                .collect()
        } else {
            Vec::new()
        };
        nearest_neutrals.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let home_neutral_dists: Vec<f64> = nearest_neutrals.iter().map(|(d, _)| *d).collect();
        let nearest_neutral = home_neutral_dists.first().copied().unwrap_or(0.0);
        let near8: Vec<_> = nearest_neutrals
            .iter()
            .take(8)
            .map(|(_, i)| &self.planets[*i])
            .collect();
        let near8_mean_ships = if near8.is_empty() {
            0.0
        } else {
            near8.iter().map(|p| p.ships).sum::<f64>() / near8.len() as f64
        };
        let near8_mean_prod = if near8.is_empty() {
            0.0
        } else {
            near8.iter().map(|p| p.production).sum::<f64>() / near8.len() as f64
        };
        let near8_value = if nearest_neutrals.is_empty() {
            0.0
        } else {
            nearest_neutrals
                .iter()
                .take(8)
                .map(|(d, i)| {
                    self.planets[*i].production / ((self.planets[*i].ships + 1.0) * (d + 1.0))
                })
                .sum::<f64>()
                / nearest_neutrals.len().min(8).max(1) as f64
        };
        let high_prod_frac = self.planets.iter().filter(|p| p.production >= 4.0).count() as f64 / n;
        let ship_prod_ratio = total_neutral_ships / neutral_prod.max(1.0);
        let median_neutral_dist = median_sorted(&home_neutral_dists);
        let near4_dist = nearest_neutrals
            .iter()
            .take(4)
            .map(|(d, _)| *d)
            .sum::<f64>()
            / nearest_neutrals.len().min(4).max(1) as f64;
        let near8_dist = nearest_neutrals
            .iter()
            .take(8)
            .map(|(d, _)| *d)
            .sum::<f64>()
            / nearest_neutrals.len().min(8).max(1) as f64;
        let (accessible_neutral_count, sun_blocked_frac) = if let Some(h) = home0 {
            let neutrals: Vec<_> = self.planets.iter().filter(|p| p.owner < 0).collect();
            let blocked = neutrals
                .iter()
                .filter(|p| crosses_sun(h.x, h.y, p.x, p.y))
                .count() as f64;
            let total = neutrals.len().max(1) as f64;
            (neutrals.len() as f64 - blocked, blocked / total)
        } else {
            (0.0, 0.0)
        };
        let planet_density_mean_nearest = self
            .planets
            .iter()
            .map(|p| {
                self.planets
                    .iter()
                    .filter(|q| q.id != p.id)
                    .map(|q| dist(p.x, p.y, q.x, q.y))
                    .fold(150.0, f64::min)
            })
            .sum::<f64>()
            / self.planets.len().max(1) as f64;
        let orbiting_prod_share =
            rotating_planets.iter().map(|p| p.production).sum::<f64>() / total_prod.max(1.0);
        let mean_orbital_radius_rotating = rotating_planets
            .iter()
            .map(|p| dist(p.init_x, p.init_y, CENTER, CENTER))
            .sum::<f64>()
            / rotating_planets.len().max(1) as f64;
        let mean_tangential_speed = mean_orbital_radius_rotating * self.angular_velocity.abs();
        let mut min_static_rot_clearance = 0.0;
        let mut any_clearance = false;
        for rp in &rotating_planets {
            let rr = dist(rp.init_x, rp.init_y, CENTER, CENTER);
            for sp in &static_planets {
                let sr = dist(sp.init_x, sp.init_y, CENTER, CENTER);
                let clearance = (rr - sr).abs() - rp.radius - sp.radius;
                if !any_clearance || clearance < min_static_rot_clearance {
                    min_static_rot_clearance = clearance;
                    any_clearance = true;
                }
            }
        }

        for player in 0..4 {
            spec.player_raw[player] = self.board_spec_start_raw_for_player_v3(player);
        }
        spec.raw = spec.player_raw[0];
        let home_raw = spec.raw;
        let home_production = home_raw[0];
        let home_is_rotating = home_raw[1];
        let home_orbital_radius = home_raw[2];
        let home_edge_min_dist = home_raw[3];
        let home_edge_max_dist = home_raw[4];
        let home_near10_neutral_count = home_raw[5];
        let home_near15_neutral_count = home_raw[6];
        let home_near15_total_prod = home_raw[7];
        let home_near15_value = home_raw[8];
        let home_enemy_dist = home_raw[9];
        let home_near10_total_prod = if let Some(h) = home0 {
            self.planets
                .iter()
                .filter(|p| p.id != h.id && p.owner < 0)
                .filter(|p| dist(h.x, h.y, p.x, p.y) <= 10.0)
                .map(|p| p.production)
                .sum::<f64>()
        } else {
            0.0
        };
        let home_near10_value = if let Some(h) = home0 {
            let mut sum = 0.0;
            let mut count = 0.0;
            for p in self.planets.iter().filter(|p| p.id != h.id && p.owner < 0) {
                let d = dist(h.x, h.y, p.x, p.y);
                if d <= 10.0 {
                    sum += p.production / ((p.ships + 1.0) * (d + 1.0));
                    count += 1.0;
                }
            }
            if count > 0.0 {
                sum / count
            } else {
                0.0
            }
        } else {
            0.0
        };
        let home_tangential_speed = if home_is_rotating > 0.5 {
            self.angular_velocity.abs() * home_orbital_radius
        } else {
            0.0
        };
        let home_nearest_orbit_band_clearance = if let Some(h) = home0 {
            self.planets
                .iter()
                .filter(|p| p.id != h.id)
                .map(|p| {
                    (home_orbital_radius - dist(p.init_x, p.init_y, CENTER, CENTER)).abs()
                        - h.radius
                        - p.radius
                })
                .fold(f64::INFINITY, f64::min)
        } else {
            0.0
        };
        let home_nearest_orbit_band_clearance = if home_nearest_orbit_band_clearance.is_finite() {
            home_nearest_orbit_band_clearance
        } else {
            0.0
        };
        let edge_axis_imbalance = if let Some(h) = home0 {
            let x_edge = h.x.min(BOARD_SIZE - h.x);
            let y_edge = h.y.min(BOARD_SIZE - h.y);
            (x_edge - y_edge).abs()
        } else {
            0.0
        };
        let (near10_planet_count, near15_planet_count, home_near15_total_ships) =
            if let Some(h) = home0 {
                let mut near10 = 0.0;
                let mut near15 = 0.0;
                let mut ships15 = 0.0;
                for p in self.planets.iter().filter(|p| p.id != h.id) {
                    let d = dist(h.x, h.y, p.x, p.y);
                    if d <= 10.0 {
                        near10 += 1.0;
                    }
                    if d <= 15.0 {
                        near15 += 1.0;
                        if p.owner < 0 {
                            ships15 += p.ships;
                        }
                    }
                }
                (near10, near15, ships15)
            } else {
                (0.0, 0.0, 0.0)
            };

        let econ = [
            num_groups,
            total_prod,
            total_prod / n,
            high_prod_frac,
            prod_gini,
            total_neutral_ships,
            ship_prod_ratio,
            near8_mean_ships,
            near8_mean_prod,
            near8_value,
            home_production,
            home_near10_total_prod,
            home_near15_total_prod,
            home_near10_value,
            home_near15_value,
        ];
        let orbit = [
            self.angular_velocity.abs(),
            if self.angular_velocity.abs() > 1e-12 {
                std::f64::consts::TAU / self.angular_velocity.abs()
            } else {
                0.0
            },
            rotating / n,
            static_count / n,
            orbiting_prod_share,
            mean_orbital_radius_rotating,
            mean_tangential_speed,
            min_static_rot_clearance,
            home_is_rotating,
            home_orbital_radius,
            home_tangential_speed,
            home_nearest_orbit_band_clearance,
        ];
        let spatial = [
            nearest_neutral,
            median_neutral_dist,
            near4_dist,
            near8_dist,
            home_enemy_dist,
            sun_blocked_frac,
            accessible_neutral_count,
            planet_density_mean_nearest,
            home_edge_min_dist,
            home_edge_max_dist,
            edge_axis_imbalance,
            near10_planet_count,
            near15_planet_count,
            home_near10_neutral_count,
            home_near15_neutral_count,
            home_near15_total_prod,
            home_near15_total_ships,
            home_near15_value,
        ];
        let (d, c) = kmeans_distances(
            &econ,
            &START_ECON_MEAN,
            &START_ECON_SCALE,
            &START_ECON_CENTERS,
        );
        spec.economy_distances = d;
        spec.economy_cluster = c;
        let (d, c) = kmeans_distances(
            &orbit,
            &START_ORBIT_MEAN,
            &START_ORBIT_SCALE,
            &START_ORBIT_CENTERS,
        );
        spec.orbit_distances = d;
        spec.orbit_cluster = c;
        let (d, c) = kmeans_distances(
            &spatial,
            &START_SPATIAL_MEAN,
            &START_SPATIAL_SCALE,
            &START_SPATIAL_CENTERS,
        );
        spec.spatial_distances = d;
        spec.spatial_cluster = c;
        spec
    }

    pub fn compute_board_spec_v3(&self) -> BoardSpec {
        if V3_USE_START_AWARE_BOARD_SPEC {
            return self.compute_board_spec_v3_start_aware();
        }

        let mut spec = BoardSpec::default();
        let n = self.planets.len().max(1) as f64;
        let num_groups = (self.planets.len() as f64) / 4.0;
        let total_prod: f64 = self.planets.iter().map(|p| p.production).sum();
        let total_neutral_ships: f64 = self
            .planets
            .iter()
            .filter(|p| p.owner < 0)
            .map(|p| p.ships)
            .sum();
        let neutral_prod: f64 = self
            .planets
            .iter()
            .filter(|p| p.owner < 0)
            .map(|p| p.production)
            .sum();
        let rotating = self
            .planets
            .iter()
            .filter(|p| {
                !p.is_comet
                    && dist(p.init_x, p.init_y, CENTER, CENTER) + p.radius < ROTATION_RADIUS_LIMIT
            })
            .count() as f64;
        let static_count = (n - rotating).max(0.0);
        let mut prod_values: Vec<f64> =
            self.planets.iter().map(|p| p.production.max(0.0)).collect();
        prod_values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let prod_sum = prod_values.iter().sum::<f64>().max(1.0);
        let mut gini_acc = 0.0;
        for (i, v) in prod_values.iter().enumerate() {
            gini_acc += (2.0 * (i as f64 + 1.0) - n - 1.0) * *v;
        }
        let prod_gini = (gini_acc / (n * prod_sum)).clamp(0.0, 1.0);
        let home0 = self.planets.iter().find(|p| p.owner == 0);
        let enemy_home = self.planets.iter().find(|p| p.owner >= 0 && p.owner != 0);
        let mut home_neutral_dists = Vec::new();
        let mut nearest_neutral: f64 = 0.0;
        if let Some(h) = home0 {
            for p in self.planets.iter().filter(|p| p.owner < 0) {
                home_neutral_dists.push(dist(p.x, p.y, h.x, h.y));
            }
        }
        home_neutral_dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        if let Some(d) = home_neutral_dists.first() {
            nearest_neutral = *d;
        }
        let home_enemy_dist = if let (Some(h), Some(e)) = (home0, enemy_home) {
            dist(h.x, h.y, e.x, e.y)
        } else {
            0.0
        };
        let mut nearest_neutrals: Vec<(f64, usize)> = if let Some(h) = home0 {
            self.planets
                .iter()
                .enumerate()
                .filter(|(_, p)| p.owner < 0)
                .map(|(i, p)| (dist(h.x, h.y, p.x, p.y), i))
                .collect()
        } else {
            Vec::new()
        };
        nearest_neutrals.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let near8: Vec<_> = nearest_neutrals
            .iter()
            .take(8)
            .map(|(_, i)| &self.planets[*i])
            .collect();
        let near8_mean_ships = if near8.is_empty() {
            0.0
        } else {
            near8.iter().map(|p| p.ships).sum::<f64>() / near8.len() as f64
        };
        let near8_mean_prod = if near8.is_empty() {
            0.0
        } else {
            near8.iter().map(|p| p.production).sum::<f64>() / near8.len() as f64
        };
        let near8_value = if nearest_neutrals.is_empty() {
            0.0
        } else {
            nearest_neutrals
                .iter()
                .take(8)
                .map(|(d, i)| {
                    self.planets[*i].production / ((self.planets[*i].ships + 1.0) * (d + 1.0))
                })
                .sum::<f64>()
                / nearest_neutrals.len().min(8).max(1) as f64
        };
        let high_prod_frac = self.planets.iter().filter(|p| p.production >= 4.0).count() as f64 / n;
        let ship_prod_ratio = total_neutral_ships / neutral_prod.max(1.0);
        let median_neutral_dist = median_sorted(&home_neutral_dists);
        let near4_dist = nearest_neutrals
            .iter()
            .take(4)
            .map(|(d, _)| *d)
            .sum::<f64>()
            / nearest_neutrals.len().min(4).max(1) as f64;
        let near8_dist = nearest_neutrals
            .iter()
            .take(8)
            .map(|(d, _)| *d)
            .sum::<f64>()
            / nearest_neutrals.len().min(8).max(1) as f64;
        let (accessible_neutral_count, sun_blocked_frac) = if let Some(h) = home0 {
            let neutrals: Vec<_> = self.planets.iter().filter(|p| p.owner < 0).collect();
            let blocked = neutrals
                .iter()
                .filter(|p| crosses_sun(h.x, h.y, p.x, p.y))
                .count() as f64;
            let total = neutrals.len().max(1) as f64;
            let accessible = neutrals.len() as f64 - blocked;
            (accessible, blocked / total)
        } else {
            (0.0, 0.0)
        };
        let planet_density_mean_nearest = self
            .planets
            .iter()
            .map(|p| {
                self.planets
                    .iter()
                    .filter(|q| q.id != p.id)
                    .map(|q| dist(p.x, p.y, q.x, q.y))
                    .fold(150.0, f64::min)
            })
            .sum::<f64>()
            / self.planets.len().max(1) as f64;
        let orbiting_prod_share = self
            .planets
            .iter()
            .filter(|p| {
                !p.is_comet
                    && dist(p.init_x, p.init_y, CENTER, CENTER) + p.radius < ROTATION_RADIUS_LIMIT
            })
            .map(|p| p.production)
            .sum::<f64>()
            / total_prod.max(1.0);
        let mean_orbital_radius_rotating = {
            let vals: Vec<f64> = self
                .planets
                .iter()
                .filter(|p| {
                    !p.is_comet
                        && dist(p.init_x, p.init_y, CENTER, CENTER) + p.radius
                            < ROTATION_RADIUS_LIMIT
                })
                .map(|p| dist(p.init_x, p.init_y, CENTER, CENTER))
                .collect();
            vals.iter().sum::<f64>() / vals.len().max(1) as f64
        };
        let mean_tangential_speed = mean_orbital_radius_rotating * self.angular_velocity.abs();
        let rotating_planets: Vec<_> = self
            .planets
            .iter()
            .filter(|p| {
                !p.is_comet
                    && dist(p.init_x, p.init_y, CENTER, CENTER) + p.radius < ROTATION_RADIUS_LIMIT
            })
            .collect();
        let static_planets: Vec<_> = self
            .planets
            .iter()
            .filter(|p| {
                p.is_comet
                    || dist(p.init_x, p.init_y, CENTER, CENTER) + p.radius >= ROTATION_RADIUS_LIMIT
            })
            .collect();
        let mut min_static_rot_clearance = 0.0;
        let mut any_clearance = false;
        for rp in &rotating_planets {
            let rr = dist(rp.init_x, rp.init_y, CENTER, CENTER);
            for sp in &static_planets {
                let sr = dist(sp.init_x, sp.init_y, CENTER, CENTER);
                let clearance = (rr - sr).abs() - rp.radius - sp.radius;
                if !any_clearance || clearance < min_static_rot_clearance {
                    min_static_rot_clearance = clearance;
                    any_clearance = true;
                }
            }
        }
        let rotating_frac = rotating / n;
        for player in 0..4 {
            spec.player_raw[player] = self.board_spec_raw_for_player_v3(
                player,
                total_prod,
                total_neutral_ships,
                neutral_prod,
                rotating_frac,
                prod_gini,
            );
        }
        spec.raw = spec.player_raw[0];
        let econ = [
            num_groups,
            total_prod,
            total_prod / n,
            high_prod_frac,
            prod_gini,
            total_neutral_ships,
            ship_prod_ratio,
            near8_mean_ships,
            near8_mean_prod,
            near8_value,
        ];
        let orbit = [
            self.angular_velocity.abs(),
            if self.angular_velocity.abs() > 1e-12 {
                std::f64::consts::TAU / self.angular_velocity.abs()
            } else {
                0.0
            },
            rotating / n,
            static_count / n,
            orbiting_prod_share,
            mean_orbital_radius_rotating,
            mean_tangential_speed,
            min_static_rot_clearance,
        ];
        let spatial = [
            nearest_neutral,
            median_neutral_dist,
            near4_dist,
            near8_dist,
            home_enemy_dist,
            sun_blocked_frac,
            accessible_neutral_count,
            planet_density_mean_nearest,
        ];
        let (d, c) = kmeans_distances(&econ, &ECON_MEAN, &ECON_SCALE, &ECON_CENTERS);
        spec.economy_distances = d;
        spec.economy_cluster = c;
        let (d, c) = kmeans_distances(&orbit, &ORBIT_MEAN, &ORBIT_SCALE, &ORBIT_CENTERS);
        spec.orbit_distances = d;
        spec.orbit_cluster = c;
        let (d, c) = kmeans_distances(&spatial, &SPATIAL_MEAN, &SPATIAL_SCALE, &SPATIAL_CENTERS);
        spec.spatial_distances = d;
        spec.spatial_cluster = c;
        spec
    }

    pub fn compute_v3_step_caches(&self, board_spec: &BoardSpec) -> V3StepCaches {
        self.compute_v3_step_caches_with_expansion_mask(board_spec, [true, true, true, true])
    }

    pub fn compute_v3_step_caches_for_player(
        &self,
        board_spec: &BoardSpec,
        player_id: usize,
    ) -> V3StepCaches {
        let mut mask = [false; 4];
        if player_id < 4 {
            mask[player_id] = true;
        }
        self.compute_v3_step_caches_with_expansion_mask(board_spec, mask)
    }

    pub fn compute_v3_step_caches_no_expansions(&self, board_spec: &BoardSpec) -> V3StepCaches {
        self.compute_v3_step_caches_with_expansion_mask(board_spec, [false; 4])
    }

    pub fn debug_v3_threat_cache_parity(&self, board_spec: &BoardSpec) -> (f64, u32) {
        let caches = self.compute_v3_step_caches(board_spec);
        let active_agents = self.num_agents.min(4);
        let mut max_abs = 0.0_f64;
        let mut checked = 0_u32;
        let mut check = |a: f64, b: f64| {
            max_abs = max_abs.max((a - b).abs());
            checked += 1;
        };
        for viewer in 0..active_agents {
            check(
                caches.threat.hit_25(viewer, None, None),
                hit_power_to_player(self, viewer, None, 25.0, None),
            );
            check(
                caches.threat.reinforce_25(viewer, None),
                reinforce_power_to_player(self, viewer, 25.0, None),
            );
            for q in 0..4 {
                check(
                    caches.threat.inbound(viewer, Some(viewer), Some(q)),
                    inbound_ships_to_player_planets(self, viewer, Some(viewer), Some(q)),
                );
                check(
                    caches.threat.inbound(viewer, None, Some(q)),
                    inbound_ships_to_player_planets(self, viewer, None, Some(q)),
                );
                check(
                    caches.threat.hit_25(viewer, None, Some(q)),
                    hit_power_to_player(self, viewer, None, 25.0, Some(q)),
                );
                check(
                    caches.threat.reinforce_25(viewer, Some(q)),
                    reinforce_power_to_player(self, viewer, 25.0, Some(q)),
                );
                check(
                    caches.threat.border_adjacency_quadrant[viewer][q],
                    border_adjacency_quadrant(self, viewer, q),
                );
            }
            for other in 0..active_agents {
                if viewer == other {
                    continue;
                }
                check(
                    caches.threat.pressure_between[viewer][other],
                    pressure_between(self, viewer, other),
                );
                check(
                    caches.threat.frontier_ships[viewer][other],
                    ships_near_frontier(self, viewer, other),
                );
                check(
                    caches.threat.border_adjacency[viewer][other],
                    border_adjacency(self, viewer, other),
                );
                check(
                    caches.threat.hit_25(viewer, Some(other), None),
                    hit_power_to_player(self, viewer, Some(other), 25.0, None),
                );
                check(
                    caches.threat.hit_50(viewer, Some(other), None),
                    hit_power_to_player(self, viewer, Some(other), 50.0, None),
                );
                check(
                    caches.threat.inbound(viewer, Some(other), None),
                    inbound_ships_to_player_planets(self, viewer, Some(other), None),
                );
            }
        }
        (max_abs, checked)
    }

    fn compute_v3_step_caches_with_expansion_mask(
        &self,
        board_spec: &BoardSpec,
        expansion_mask: [bool; 4],
    ) -> V3StepCaches {
        self.compute_v3_step_caches_profiled(board_spec, expansion_mask, None)
    }

    pub fn compute_v3_step_caches_with_profile(
        &self,
        board_spec: &BoardSpec,
        expansion_mask: [bool; 4],
        profile: &mut V3CacheProfile,
    ) -> V3StepCaches {
        *profile = V3CacheProfile::default();
        self.compute_v3_step_caches_profiled(board_spec, expansion_mask, Some(profile))
    }

    fn compute_v3_step_caches_profiled(
        &self,
        board_spec: &BoardSpec,
        expansion_mask: [bool; 4],
        mut profile: Option<&mut V3CacheProfile>,
    ) -> V3StepCaches {
        let t_base = std::time::Instant::now();
        let base = self.compute_step_caches();
        if let Some(p) = profile.as_deref_mut() {
            p.base_ns = t_base.elapsed().as_nanos() as u64;
        }
        let t_partition = std::time::Instant::now();
        let mut mine = [const { Vec::new() }; 4];
        let mut enemy = [const { Vec::new() }; 4];
        for p in 0..4 {
            mine[p] = base.mine[p]
                .iter()
                .copied()
                .filter(|&idx| !self.planets[idx].is_comet)
                .collect();
            enemy[p] = base.enemy[p]
                .iter()
                .copied()
                .filter(|&idx| !self.planets[idx].is_comet)
                .collect();
        }
        if let Some(p) = profile.as_deref_mut() {
            p.partition_ns = t_partition.elapsed().as_nanos() as u64;
        }
        let t_aggregate = std::time::Instant::now();
        let mut planet_ships = [0.0; 4];
        let mut fleet_ships = [0.0; 4];
        let mut owned_prod = [0.0; 4];
        let mut owned_planets = [0u32; 4];
        let mut fleet_count = [0u32; 4];
        let mut centroid_sum = [(0.0, 0.0, 0.0); 4];
        let mut quadrant_ships = [[0.0; 4]; 4];
        let mut quadrant_prod = [[0.0; 4]; 4];
        let mut quadrant_planets = [[0u32; 4]; 4];
        let mut neutral_ships = 0.0;
        let mut neutral_prod = 0.0;
        let mut enemy_owned_planets = [0u32; 4];
        let active_agents = self.num_agents.min(4);

        for p in &self.planets {
            if p.owner < 0 {
                neutral_ships += p.ships;
                neutral_prod += p.production;
            } else if (p.owner as usize) < 4 {
                let o = p.owner as usize;
                planet_ships[o] += p.ships;
                owned_prod[o] += p.production;
                owned_planets[o] += 1;
                let w = p.ships.max(1.0) * (1.0 + p.production.max(0.0));
                centroid_sum[o].0 += p.x * w;
                centroid_sum[o].1 += p.y * w;
                centroid_sum[o].2 += w;
                for viewer in 0..4 {
                    if viewer >= active_agents {
                        continue;
                    }
                    let q = quadrant_id_for_player(self.num_agents, viewer, p.init_x, p.init_y);
                    quadrant_ships[viewer][q] += p.ships;
                    quadrant_prod[viewer][q] += p.production;
                    quadrant_planets[viewer][q] += 1;
                }
                for viewer in 0..active_agents {
                    if viewer != o {
                        enemy_owned_planets[viewer] += 1;
                    }
                }
            }
        }
        for f in &self.fleets {
            if f.owner >= 0 && (f.owner as usize) < 4 {
                let o = f.owner as usize;
                fleet_ships[o] += f.ships;
                fleet_count[o] += 1;
            }
        }
        if let Some(p) = profile.as_deref_mut() {
            p.aggregate_ns = t_aggregate.elapsed().as_nanos() as u64;
            p.fleet_scans_est += self.fleets.len() as u64;
        }
        let t_centroid = std::time::Instant::now();
        let mut controlled_ships = [0.0; 4];
        let mut centroid = [(CENTER, CENTER, 0.0); 4];
        for o in 0..4 {
            controlled_ships[o] = planet_ships[o] + fleet_ships[o];
            if centroid_sum[o].2 > 0.0 {
                let cx = centroid_sum[o].0 / centroid_sum[o].2;
                let cy = centroid_sum[o].1 / centroid_sum[o].2;
                let mut r_acc = 0.0;
                let mut r_n = 0.0;
                for p in self.planets.iter().filter(|p| p.owner == o as i32) {
                    r_acc += dist(cx, cy, p.x, p.y);
                    r_n += 1.0;
                }
                centroid[o] = (cx, cy, if r_n > 0.0 { r_acc / r_n } else { 0.0 });
            }
        }
        if let Some(p) = profile.as_deref_mut() {
            p.centroid_ns = t_centroid.elapsed().as_nanos() as u64;
            p.sqrt_calls_est += self.planets.len() as u64;
        }
        let n_planets = self.planets.len();
        let needs_v3_feature_cache = expansion_mask.iter().any(|&v| v);
        let cache_planets = if needs_v3_feature_cache { n_planets } else { 0 };
        let mut nearest_own_eta = vec![[100.0; 4]; cache_planets];
        let mut nearest_enemy_eta = vec![[100.0; 4]; cache_planets];
        let mut future_capture_cost = vec![[0.0; 4]; cache_planets];
        let mut source_reserve_cache = vec![[0.0; 4]; cache_planets];
        let mut enemy_hit_25 = vec![[0.0; 4]; cache_planets];
        let enemy_hit_50 = vec![[0.0; 4]; cache_planets];
        let mut reinforce_25 = vec![[0.0; 4]; cache_planets];
        let mut vulnerability_25 = vec![[0.0; 4]; cache_planets];
        let mut inbound_friendly_ships = vec![[0.0; 4]; cache_planets];
        let mut inbound_enemy_ships = vec![[0.0; 4]; cache_planets];
        let mut path_crosses_sun_from_nearest_own = vec![[false; 4]; cache_planets];

        // Shared fleet→planet ETA memo, computed once per step (1.3.3). Read by
        // the feature-matrix `hit_power_to_single_planet` below and the
        // threat-cache inbound loop, which both probed `fleet_eta_to_planet`
        // independently before. Empty when no seat needs the V3 feature cache.
        let fleet_planet_eta: Vec<Option<f64>> = if needs_v3_feature_cache {
            build_fleet_planet_eta(self, &base.planet_aabb)
        } else {
            Vec::new()
        };

        let t_feature_matrix = std::time::Instant::now();
        for player in 0..active_agents {
            if !expansion_mask[player] {
                continue;
            }
            for (planet_idx, planet) in self.planets.iter().enumerate() {
                let own_eta = eta_from_nearest_mine_v3(self, player, planet_idx);
                let enemy_eta = nearest_eta_from_opponent(self, player, planet_idx);
                nearest_own_eta[planet_idx][player] = own_eta;
                nearest_enemy_eta[planet_idx][player] = enemy_eta;
                future_capture_cost[planet_idx][player] =
                    target_capture_cost(planet.ships, planet.production, planet.owner, own_eta);
                if planet.owner == player as i32 {
                    source_reserve_cache[planet_idx][player] =
                        source_reserve(self, player, planet_idx);
                    enemy_hit_25[planet_idx][player] = hit_power_to_single_planet(
                        self,
                        player,
                        planet_idx,
                        25.0,
                        Some(&fleet_planet_eta),
                    );
                    reinforce_25[planet_idx][player] =
                        reinforce_power_to_single_planet(self, player, planet_idx, 25.0);
                    vulnerability_25[planet_idx][player] = enemy_hit_25[planet_idx][player]
                        / (planet.ships + reinforce_25[planet_idx][player]).max(1.0);
                }
                let counts = base.inbound[planet_idx];
                let friendly_owner = if player < 4 { counts[player] } else { 0 };
                let total_in = counts[0] + counts[1] + counts[2] + counts[3] + counts[4];
                inbound_friendly_ships[planet_idx][player] = friendly_owner as f64;
                inbound_enemy_ships[planet_idx][player] =
                    total_in.saturating_sub(friendly_owner) as f64;
                let nearest_own = base.nearest_mine[planet_idx][player];
                path_crosses_sun_from_nearest_own[planet_idx][player] = nearest_own != usize::MAX
                    && point_segment_dist_sq(
                        CENTER,
                        CENTER,
                        self.planets[nearest_own].x,
                        self.planets[nearest_own].y,
                        planet.x,
                        planet.y,
                    ) < crate::env::SUN_RADIUS * crate::env::SUN_RADIUS;
            }
        }
        if let Some(p) = profile.as_deref_mut() {
            p.feature_matrix_ns = t_feature_matrix.elapsed().as_nanos() as u64;
            let seats = expansion_mask[..active_agents]
                .iter()
                .filter(|&&v| v)
                .count() as u64;
            p.planet_pair_scans_est += seats * n_planets as u64 * n_planets as u64;
            p.fleet_scans_est += seats * n_planets as u64 * self.fleets.len() as u64;
        }

        let t_threat = std::time::Instant::now();
        let threat = if needs_v3_feature_cache {
            compute_v3_threat_cache(self, active_agents, &fleet_planet_eta)
        } else {
            V3ThreatCache::default()
        };
        if let Some(p) = profile.as_deref_mut() {
            p.threat_cache_ns = t_threat.elapsed().as_nanos() as u64;
            p.planet_pair_scans_est +=
                active_agents as u64 * self.planets.len() as u64 * self.planets.len() as u64;
            p.fleet_scans_est +=
                active_agents as u64 * self.fleets.len() as u64 * self.planets.len() as u64;
        }

        let mut global_enemy_hit_25 = [0.0; 4];
        let mut global_reinforce_25 = [0.0; 4];
        let t_global = std::time::Instant::now();
        for viewer in 0..active_agents {
            if !expansion_mask[viewer] {
                continue;
            }
            global_enemy_hit_25[viewer] = threat.hit_25(viewer, None, None);
            global_reinforce_25[viewer] = threat.reinforce_25(viewer, None);
        }
        if let Some(p) = profile.as_deref_mut() {
            p.global_threat_ns = t_global.elapsed().as_nanos() as u64;
            p.fleet_scans_est += active_agents as u64 * self.fleets.len() as u64;
        }

        let mut player_pair = [[V3PlayerPairSummary::default(); 4]; 4];
        let t_pair = std::time::Instant::now();
        for viewer in 0..active_agents {
            if !expansion_mask[viewer] {
                continue;
            }
            for other in 0..active_agents {
                if viewer == other {
                    continue;
                }
                player_pair[viewer][other] = V3PlayerPairSummary {
                    pressure: threat.pressure_between[other][viewer],
                    pressure_from_viewer: threat.pressure_between[viewer][other],
                    frontier_ships: threat.frontier_ships[viewer][other],
                    border_adjacency: threat.border_adjacency[viewer][other],
                    hit_25: threat.hit_25(viewer, Some(other), None),
                    hit_50: threat.hit_50(viewer, Some(other), None),
                    inbound_to_my_planets: threat.inbound(viewer, Some(other), None),
                };
            }
        }
        if let Some(p) = profile.as_deref_mut() {
            p.pair_pressure_ns = t_pair.elapsed().as_nanos() as u64;
            p.planet_pair_scans_est += (active_agents * active_agents * self.planets.len()) as u64;
            p.fleet_scans_est += (active_agents * active_agents * self.fleets.len()) as u64;
        }

        let mut quadrant_summary = [[V3QuadrantSummary::default(); 4]; 4];
        let t_quadrant = std::time::Instant::now();
        for viewer in 0..active_agents {
            if !expansion_mask[viewer] {
                continue;
            }
            for q in 0..4 {
                let mut summary = V3QuadrantSummary::default();
                for p in &self.planets {
                    if quadrant_id_for_player(self.num_agents, viewer, p.init_x, p.init_y) != q {
                        continue;
                    }
                    let rel = owner_relation(self.num_agents, viewer, p.owner);
                    if rel == 1 {
                        summary.neutral_ships += p.ships;
                        summary.neutral_prod += p.production;
                    } else if rel >= 2 {
                        summary.opp_ships[rel - 1] += p.ships;
                        summary.opp_prod[rel - 1] += p.production;
                    }
                }
                summary.my_inbound = threat.inbound(viewer, Some(viewer), Some(q));
                summary.enemy_inbound = threat.inbound(viewer, None, Some(q));
                summary.enemy_hit_25 = threat.hit_25(viewer, None, Some(q));
                summary.reinforce_25 = threat.reinforce_25(viewer, Some(q));
                summary.defense = mine[viewer]
                    .iter()
                    .filter(|&&idx| {
                        quadrant_id_for_player(
                            self.num_agents,
                            viewer,
                            self.planets[idx].init_x,
                            self.planets[idx].init_y,
                        ) == q
                    })
                    .map(|&idx| self.planets[idx].ships)
                    .sum::<f64>();
                summary.vulnerable_count = mine[viewer]
                    .iter()
                    .filter(|&&idx| {
                        quadrant_id_for_player(
                            self.num_agents,
                            viewer,
                            self.planets[idx].init_x,
                            self.planets[idx].init_y,
                        ) == q
                    })
                    .filter(|&&idx| vulnerability_25[idx][viewer] > 0.5)
                    .count() as f64;
                summary.border_adjacency = threat.border_adjacency_quadrant[viewer][q];
                let home_pressure = threat.hit_25(viewer, None, Some(0));
                summary.second_front_risk = if q == 0 {
                    0.0
                } else if home_pressure > 0.0 {
                    summary.enemy_hit_25
                } else {
                    summary.enemy_hit_25 * 0.5
                };
                summary.avg_eta_from_me = avg_eta_to_quadrant(self, viewer, q, true);
                summary.avg_eta_from_enemy = avg_eta_to_quadrant(self, viewer, q, false);
                summary.sun_fraction = sun_fraction_quadrant(self, viewer, q);
                quadrant_summary[viewer][q] = summary;
            }
        }
        if let Some(p) = profile.as_deref_mut() {
            p.quadrant_summary_ns = t_quadrant.elapsed().as_nanos() as u64;
            p.planet_pair_scans_est += (active_agents * 4 * self.planets.len()) as u64;
            p.fleet_scans_est += (active_agents * 4 * self.fleets.len()) as u64;
        }

        let mut out = V3StepCaches {
            base,
            board_spec: board_spec.clone(),
            mine,
            enemy,
            planet_ships,
            fleet_ships,
            controlled_ships,
            owned_prod,
            owned_planets,
            fleet_count,
            centroid,
            // CHANGED
            // rank_by_ships: ranks_desc(controlled_ships),
            // rank_by_prod: ranks_desc(owned_prod),
            rank_by_ships: ranks_desc(controlled_ships, active_agents),
            rank_by_prod: ranks_desc(owned_prod, active_agents),
            quadrant_ships,
            quadrant_prod,
            quadrant_planets,
            neutral_ships,
            neutral_prod,
            enemy_owned_planets,
            global_enemy_hit_25,
            global_reinforce_25,
            threat,
            nearest_own_eta,
            nearest_enemy_eta,
            future_capture_cost,
            source_reserve: source_reserve_cache,
            enemy_hit_25,
            enemy_hit_50,
            reinforce_25,
            vulnerability_25,
            inbound_friendly_ships,
            inbound_enemy_ships,
            path_crosses_sun_from_nearest_own,
            player_pair,
            quadrant_summary,
            expansion_candidates: [const { Vec::new() }; 4],
        };
        let t_expansion = std::time::Instant::now();
        for player in 0..active_agents {
            if expansion_mask[player] {
                out.expansion_candidates[player] = self.compute_expansion_candidates_v3_profiled(
                    player,
                    &out,
                    profile.as_deref_mut(),
                );
            }
        }
        if let Some(p) = profile.as_deref_mut() {
            p.expansion_ns = t_expansion.elapsed().as_nanos() as u64;
        }
        out
    }

    fn compute_expansion_candidates_v3(
        &self,
        player_id: usize,
        caches: &V3StepCaches,
    ) -> Vec<ExpansionCandidate> {
        self.compute_expansion_candidates_v3_profiled(player_id, caches, None)
    }

    fn compute_expansion_candidates_v3_profiled(
        &self,
        player_id: usize,
        caches: &V3StepCaches,
        mut profile: Option<&mut V3CacheProfile>,
    ) -> Vec<ExpansionCandidate> {
        const EXPANSION_SOURCE_TIE_EPS: f64 = 1e-3;
        const EXPANSION_SCORE_TIE_EPS: f64 = 1e-3;
        let mine = &caches.mine[player_id];
        let enemy = &caches.enemy[player_id];
        let mut candidates = Vec::new();
        for (target_slot_rel, &tgt_idx) in enemy.iter().take(V3_MAX_NORMAL_PLANETS).enumerate() {
            let tgt = &self.planets[tgt_idx];
            let mut best: Option<(usize, usize, f64)> = None;
            for (src_slot, &src_idx) in mine.iter().take(V3_MAX_NORMAL_PLANETS).enumerate() {
                let src = &self.planets[src_idx];
                if src.ships < 1.0 {
                    continue;
                }
                let eta = dist(src.x, src.y, tgt.x, tgt.y) / SHIP_SPEED;
                let is_better = best
                    .map(|(best_slot, best_idx, best_eta)| {
                        eta + EXPANSION_SOURCE_TIE_EPS < best_eta
                            || ((eta - best_eta).abs() <= EXPANSION_SOURCE_TIE_EPS
                                && (src_slot, src_idx) < (best_slot, best_idx))
                    })
                    .unwrap_or(true);
                if is_better {
                    best = Some((src_slot, src_idx, eta));
                }
            }
            if let Some((source_slot, source_planet_idx, eta)) = best {
                let opponent_eta = caches.nearest_enemy_eta[tgt_idx][player_id];
                let future_cost = target_capture_cost(tgt.ships, tgt.production, tgt.owner, eta);
                let src = &self.planets[source_planet_idx];
                let reserve = caches.source_reserve[source_planet_idx][player_id];
                let safe_send_fraction =
                    ((src.ships - reserve).max(0.0) / src.ships.max(1.0)).clamp(0.0, 1.0);
                let planned_send = (future_cost * 1.10)
                    .min(src.ships * safe_send_fraction)
                    .max(0.0);
                if let Some(p) = profile.as_deref_mut() {
                    p.expansion_route_solves += 1;
                }
                let route = solve_v3_route(self, src, tgt, planned_send.max(1.0));
                let remaining = (src.ships - planned_send).max(0.0);
                let source_vulnerability_after_launch = caches.enemy_hit_25[source_planet_idx]
                    [player_id]
                    / (remaining + caches.reinforce_25[source_planet_idx][player_id]).max(1.0);
                let sun_penalty = if route.crosses_sun { 25.0 } else { 0.0 };
                let eta_penalty = route.eta * 0.5;
                let risk_penalty = source_vulnerability_after_launch * 50.0;
                let score = tgt.production.max(0.25)
                    / (future_cost + eta_penalty + risk_penalty + sun_penalty).max(1.0);
                candidates.push(ExpansionCandidate {
                    target_slot: target_slot_rel + V3_MAX_NORMAL_PLANETS,
                    source_slot,
                    target_planet_idx: tgt_idx,
                    source_planet_idx,
                    score,
                    future_cost,
                    eta: route.eta,
                    opponent_eta,
                    eta_advantage: opponent_eta - route.eta,
                    safe_send_fraction,
                    source_vulnerability_after_launch,
                    quadrant_id: quadrant_id_for_player(
                        self.num_agents,
                        player_id,
                        tgt.init_x,
                        tgt.init_y,
                    ),
                    path_crosses_sun: route.crosses_sun,
                    roi: tgt.production.max(0.0) / (future_cost + route.eta).max(1.0),
                });
            }
        }
        if let Some(p) = profile.as_deref_mut() {
            let n = candidates.len() as u64;
            p.expansion_sort_comparisons += n.saturating_mul(n.saturating_sub(1)) / 2;
        }
        candidates.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then(a.target_slot.cmp(&b.target_slot))
                .then(a.source_slot.cmp(&b.source_slot))
                .then(a.target_planet_idx.cmp(&b.target_planet_idx))
                .then(a.source_planet_idx.cmp(&b.source_planet_idx))
        });
        let mut group_start = 0usize;
        while group_start < candidates.len() {
            let top_score = candidates[group_start].score;
            let mut group_end = group_start + 1;
            while group_end < candidates.len()
                && (top_score - candidates[group_end].score).abs() <= EXPANSION_SCORE_TIE_EPS
            {
                group_end += 1;
            }
            if group_end - group_start > 1 {
                candidates[group_start..group_end].sort_by(|a, b| {
                    a.target_slot
                        .cmp(&b.target_slot)
                        .then(a.source_slot.cmp(&b.source_slot))
                        .then(a.target_planet_idx.cmp(&b.target_planet_idx))
                        .then(a.source_planet_idx.cmp(&b.source_planet_idx))
                });
            }
            group_start = group_end;
        }
        candidates.truncate(V3_MAX_EXPANSION_CANDIDATES);
        candidates
    }

    pub fn write_v3_observation_v2_backed(
        &self,
        player_id: i32,
        out: &mut [f32],
        caches: &V3StepCaches,
    ) {
        debug_assert_eq!(out.len(), V3_OBS_DIM);
        out.fill(0.0);
        let p_idx = if player_id >= 0 && (player_id as usize) < 4 {
            player_id as usize
        } else {
            0
        };
        let mut v2 = [0.0f32; OBS_DIM];
        self.write_normalized_observation_with_caches(player_id, &mut v2, &caches.base);
        copy_planet_block_v3(
            &v2[0..MY_PLANET_BLOCK],
            &caches.base.mine[p_idx],
            self,
            &mut out[0..V3_MY_PLANET_BLOCK],
        );
        copy_planet_block_v3(
            &v2[MY_PLANET_BLOCK..MY_PLANET_BLOCK + MY_PLANET_BLOCK],
            &caches.base.enemy[p_idx],
            self,
            &mut out[V3_MY_PLANET_BLOCK..V3_MY_PLANET_BLOCK + V3_ENEMY_PLANET_BLOCK],
        );
        self.append_v3_planet_features(p_idx, out, caches);

        let mut offset = V3_MY_PLANET_BLOCK + V3_ENEMY_PLANET_BLOCK;
        self.write_v3_player_block(p_idx, &mut out[offset..offset + V3_PLAYER_BLOCK], caches);
        offset += V3_PLAYER_BLOCK;
        self.write_v3_quadrant_block(p_idx, &mut out[offset..offset + V3_QUADRANT_BLOCK], caches);
        offset += V3_QUADRANT_BLOCK;
        write_board_spec_block(
            &caches.board_spec,
            p_idx,
            &mut out[offset..offset + V3_BOARDSPEC_BLOCK],
        );
        offset += V3_BOARDSPEC_BLOCK;
        write_expansion_block(
            &caches.expansion_candidates[p_idx],
            self,
            &mut out[offset..offset + V3_EXPANSION_BLOCK],
        );
        offset += V3_EXPANSION_BLOCK;
        self.write_v3_global_block(
            p_idx,
            &v2[OBS_DIM - GLOBAL_FEATS..OBS_DIM],
            &mut out[offset..offset + V3_GLOBAL_FEATS],
            caches,
        );
        offset += V3_GLOBAL_FEATS;
        self.write_v3_1_target_mask(
            p_idx,
            &mut out[offset..offset + V3_TARGET_MASK_BLOCK],
            caches,
        );
    }

    pub fn write_v3_observation(&self, player_id: i32, out: &mut [f32], caches: &V3StepCaches) {
        debug_assert_eq!(out.len(), V3_OBS_DIM);
        out.fill(0.0);
        let p_idx = if player_id >= 0 && (player_id as usize) < 4 {
            player_id as usize
        } else {
            0
        };
        self.write_v3_planet_blocks_direct(player_id, p_idx, out, caches);
        self.append_v3_planet_features(p_idx, out, caches);

        let mut offset = V3_MY_PLANET_BLOCK + V3_ENEMY_PLANET_BLOCK;
        self.write_v3_player_block(p_idx, &mut out[offset..offset + V3_PLAYER_BLOCK], caches);
        offset += V3_PLAYER_BLOCK;
        self.write_v3_quadrant_block(p_idx, &mut out[offset..offset + V3_QUADRANT_BLOCK], caches);
        offset += V3_QUADRANT_BLOCK;
        write_board_spec_block(
            &caches.board_spec,
            p_idx,
            &mut out[offset..offset + V3_BOARDSPEC_BLOCK],
        );
        offset += V3_BOARDSPEC_BLOCK;
        write_expansion_block(
            &caches.expansion_candidates[p_idx],
            self,
            &mut out[offset..offset + V3_EXPANSION_BLOCK],
        );
        offset += V3_EXPANSION_BLOCK;
        self.write_v3_global_block_direct(
            p_idx,
            &mut out[offset..offset + V3_GLOBAL_FEATS],
            caches,
        );
        offset += V3_GLOBAL_FEATS;
        self.write_v3_1_target_mask(
            p_idx,
            &mut out[offset..offset + V3_TARGET_MASK_BLOCK],
            caches,
        );
    }

    fn write_v3_1_target_mask(&self, player_id: usize, out: &mut [f32], caches: &V3StepCaches) {
        debug_assert_eq!(out.len(), V3_TARGET_MASK_BLOCK);
        out.fill(-1.0);

        let mine = &caches.mine[player_id];
        let enemy = &caches.enemy[player_id];
        for (src_slot, &src_idx) in mine.iter().take(V3_MAX_NORMAL_PLANETS).enumerate() {
            let src = &self.planets[src_idx];
            if src.is_comet || src.owner != player_id as i32 || src.ships < 1.0 {
                continue;
            }

            let ships = (src.ships * V3_SOURCE_MODE_PCTS[V3_SHIP_BUCKETS - 1])
                .floor()
                .clamp(1.0, src.ships);
            let row =
                &mut out[src_slot * V3_TARGET_INDEX_DIM..(src_slot + 1) * V3_TARGET_INDEX_DIM];

            for target_slot in 0..V3_TARGET_INDEX_DIM {
                let tgt_idx = if target_slot < V3_MAX_NORMAL_PLANETS {
                    mine.get(target_slot).copied()
                } else {
                    enemy.get(target_slot - V3_MAX_NORMAL_PLANETS).copied()
                };
                let Some(tgt_idx) = tgt_idx else {
                    continue;
                };
                if tgt_idx == src_idx {
                    continue;
                }
                let tgt = &self.planets[tgt_idx];
                if tgt.is_comet {
                    continue;
                }
                let route = solve_v3_route(self, src, tgt, ships);
                if !route.crosses_sun {
                    row[target_slot] = 1.0;
                }
            }
        }
    }

    fn write_v3_planet_blocks_direct(
        &self,
        player_id: i32,
        p_idx: usize,
        out: &mut [f32],
        caches: &V3StepCaches,
    ) {
        const LOG_1000: f32 = 6.90775527898;
        const VEL_SCALE: f32 = 6.0;
        let board_half = BOARD_SIZE / 2.0;
        let (cw_p, ccw_p, diag_p) = seat_relative_owners_v3(self.num_agents, p_idx);
        let (xx, xy, yx, yy, ox, oy) = seat_canonical_transform_v3(self.num_agents, p_idx);
        let base = &caches.base;
        let n_agents = self.num_agents;
        let planet_count_per = base.planet_count_per;
        let ships_per = base.ships_per;
        let prod_per = base.prod_per;
        let fleet_count_per = base.fleet_count_per;
        let max_prod = base.max_prod;
        let total_ships = base.total_ships;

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
        let mut r2_sum = 0.0_f64;
        for p in &self.planets {
            if p.owner == player_id {
                let w = p.ships * (1.0 + p.production);
                let ddx = p.x - cx;
                let ddy = p.y - cy;
                r2_sum += w * (ddx * ddx + ddy * ddy);
            }
        }
        let centroid_radius = if my_w > 0.0 {
            (r2_sum / my_w).sqrt()
        } else {
            BOARD_SIZE / 4.0
        };
        let r_safe = centroid_radius.max(1.0);
        let total_prod_owned: f64 = prod_per[..n_agents].iter().sum();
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
        let total_fleets_all: u32 = fleet_count_per[..n_agents].iter().sum();
        let my_planet_count = planet_count_per[p_idx] as f32;
        let enemy_planet_count: f32 = (0..n_agents)
            .filter(|&i| i != p_idx)
            .map(|i| planet_count_per[i] as f32)
            .sum();
        let my_fleets_count = fleet_count_per[p_idx];
        let total_planet_count = base.total_planet_count.max(1);
        let total_prod_all = base.total_prod_all.max(0.0);
        let prod_per_planet_now = total_prod_all / total_planet_count as f64;

        let mut write_block = |block_offset: usize, ordered: &[usize]| {
            let mut dst_slot = 0usize;
            for &planet_idx in ordered.iter().take(MAX_PLANETS) {
                let p = &self.planets[planet_idx];
                if p.is_comet {
                    continue;
                }
                if dst_slot >= V3_MAX_NORMAL_PLANETS {
                    break;
                }
                let dst = block_offset + dst_slot * V3_PLANET_FEATS;
                let o = p.owner;
                let is_mine = o == player_id;
                out[dst] = 1.0;
                out[dst + 1] = bin_norm(p.is_comet);
                out[dst + 2] = bin_norm(o == -1);
                out[dst + 3] = if is_mine || o < 0 {
                    -1.0
                } else {
                    enemy_owner_norm_v3(self.num_agents, p_idx, o)
                };
                out[dst + 4] = bin_norm(o == cw_p);
                out[dst + 5] = bin_norm(o == ccw_p);
                out[dst + 6] = bin_norm(o == diag_p);
                let dx = p.x - CENTER;
                let dy = p.y - CENTER;
                let tx = ox + xx * p.x + xy * p.y;
                let ty = oy + yx * p.x + yy * p.y;
                out[dst + 7] = rot_norm_v3(tx, CENTER, board_half);
                out[dst + 8] = rot_norm_v3(ty, CENTER, board_half);
                let rvx = (xx * p.vx + xy * p.vy) as f32;
                let rvy = (yx * p.vx + yy * p.vy) as f32;
                out[dst + 9] = (rvx / VEL_SCALE).clamp(-1.0, 1.0);
                out[dst + 10] = (rvy / VEL_SCALE).clamp(-1.0, 1.0);
                out[dst + 11] = b_norm((p.radius / 5.0).clamp(0.0, 1.0));
                out[dst + 12] = b_norm((p.production / 5.0).clamp(0.0, 1.0));
                out[dst + 13] =
                    b_norm((p.ships.min(CLAMP_FACTOR_20000) / CLAMP_FACTOR_20000).clamp(0.0, 1.0));
                out[dst + 14] =
                    b_norm(((1.0 + p.ships).ln() / CLAMP_FACTOR_20000.ln()).clamp(0.0, 1.0));
                out[dst + 15] = b_norm((p.ships / total_ships).clamp(0.0, 1.0));
                out[dst + 16] = b_norm((p.production / max_prod).clamp(0.0, 1.0));
                let cdx = p.x - cx;
                let cdy = p.y - cy;
                let rcdx = xx * cdx + xy * cdy;
                let rcdy = yx * cdx + yy * cdy;
                out[dst + 17] = (rcdx / board_half).clamp(-1.0, 1.0) as f32;
                out[dst + 18] = (rcdy / board_half).clamp(-1.0, 1.0) as f32;
                let d = (cdx * cdx + cdy * cdy).sqrt();
                out[dst + 19] = bin_norm(d <= centroid_radius + 1e-9);
                out[dst + 20] = b_norm((1.0 - d / r_safe).clamp(0.0, 1.0));
                out[dst + 21] = bin_norm(
                    point_segment_dist_sq(CENTER, CENTER, p.x, p.y, cx, cy)
                        < crate::env::SUN_RADIUS * crate::env::SUN_RADIUS,
                );
                let counts = base.inbound[planet_idx];
                let total_in = counts[0] + counts[1] + counts[2] + counts[3] + counts[4];
                let friendly_in = if player_id >= 0 && (player_id as usize) < 4 {
                    counts[player_id as usize]
                } else {
                    0
                };
                let enemy_in = total_in - friendly_in;
                out[dst + 22] = b_norm(((friendly_in as f64) / 10.0).min(1.0));
                out[dst + 23] = b_norm(((enemy_in as f64) / 10.0).min(1.0));
                out[dst + 24] = b_norm(((base.n_near[planet_idx] as f64) / 15.0).min(1.0));
                out[dst + 25] = b_norm(((base.n_mid[planet_idx] as f64) / 50.0).min(1.0));
                let init_dx = p.init_x - CENTER;
                let init_dy = p.init_y - CENTER;
                let init_r = (init_dx * init_dx + init_dy * init_dy).sqrt();
                let rotates = !p.is_comet && (init_r + p.radius < ROTATION_RADIUS_LIMIT);
                out[dst + 26] = bin_norm(rotates);
                let r_now = (dx * dx + dy * dy).sqrt();
                out[dst + 27] = b_norm((r_now / ROTATION_RADIUS_LIMIT).clamp(0.0, 1.0));
                if r_now > 1e-9 {
                    let cos_t = dx / r_now;
                    let sin_t = dy / r_now;
                    out[dst + 28] = (yx * cos_t + yy * sin_t) as f32;
                    out[dst + 29] = (xx * cos_t + xy * sin_t) as f32;
                } else {
                    out[dst + 28] = 0.0;
                    out[dst + 29] = 0.0;
                }
                out[dst + 30] = ((p.production - base.mean_prod) / 5.0).clamp(-1.0, 1.0) as f32;
                let target_score = if o < 0 {
                    (p.ships / p.production.max(1.0)) / 50.0
                } else {
                    let eta = (d / SHIP_SPEED).min(200.0);
                    (p.ships + p.production * eta) / 500.0
                };
                out[dst + 31] = b_norm(target_score.clamp(0.0, 1.0));
                let nearest_own = base.nearest_mine[planet_idx][p_idx];
                let across_nearest = if nearest_own == usize::MAX {
                    false
                } else {
                    let q = &self.planets[nearest_own];
                    point_segment_dist_sq(CENTER, CENTER, q.x, q.y, p.x, p.y)
                        < crate::env::SUN_RADIUS * crate::env::SUN_RADIUS
                };
                out[dst + 32] = bin_norm(across_nearest);
                dst_slot += 1;
            }
            for slot in dst_slot..V3_MAX_NORMAL_PLANETS {
                let base = block_offset + slot * V3_PLANET_FEATS;
                out[base] = -1.0;
                for k in 1..V3_PLANET_FEATS {
                    out[base + k] = 0.0;
                }
            }
        };

        write_block(0, &base.mine[p_idx]);
        write_block(V3_MY_PLANET_BLOCK, &base.enemy[p_idx]);

        let _ = (
            total_prod_owned,
            enemy_ships_total,
            leader_ships,
            total_fleets_all,
            my_planet_count,
            enemy_planet_count,
            my_fleets_count,
            prod_per_planet_now,
        );
    }

    fn append_v3_planet_features(&self, player_id: usize, out: &mut [f32], caches: &V3StepCaches) {
        for (block_i, indices) in [&caches.mine[player_id], &caches.enemy[player_id]]
            .iter()
            .enumerate()
        {
            let block_base = if block_i == 0 { 0 } else { V3_MY_PLANET_BLOCK };
            for (slot, &planet_idx) in indices.iter().take(V3_MAX_NORMAL_PLANETS).enumerate() {
                let p = &self.planets[planet_idx];
                let base = block_base + slot * V3_PLANET_FEATS;
                let owner_rel = owner_relation(self.num_agents, player_id, p.owner);
                let owner_total = if p.owner >= 0 && (p.owner as usize) < 4 {
                    caches.controlled_ships[p.owner as usize].max(1.0)
                } else {
                    1.0
                };
                let my_power = caches.controlled_ships[player_id].max(1.0);
                let my_eta = caches.nearest_own_eta[planet_idx][player_id];
                let opp_eta = caches.nearest_enemy_eta[planet_idx][player_id];
                let future_cost = caches.future_capture_cost[planet_idx][player_id];
                let total_controlled = caches.controlled_ships.iter().sum::<f64>().max(1.0);
                out[base + 33] = b_norm(if p.owner >= 0 {
                    p.ships / owner_total
                } else {
                    0.0
                });
                out[base + 34] = if p.owner < 0 {
                    s_norm(-future_cost, my_power * 10.0)
                } else {
                    s_norm(p.ships, my_power * 10.0)
                };
                out[base + 35] = if p.owner == player_id as i32 {
                    0.0
                } else {
                    s_norm(p.ships, my_power * 10.0)
                };
                out[base + 36] = b_norm(p.ships / total_controlled);
                out[base + 37] = s_norm(future_cost, CLAMP_FACTOR_18000);
                out[base + 38] = b_norm(p.production / (future_cost + my_eta).max(4.0));
                out[base + 39] = b_norm(my_eta / 100.0);
                out[base + 40] = b_norm(opp_eta / 100.0);
                out[base + 41] = s_norm(opp_eta - my_eta, 100.0);
                out[base + 42] = if p.owner == player_id as i32 {
                    s_norm((caches.vulnerability_25[planet_idx][player_id]).ln(), 3.0)
                } else {
                    0.0
                };
                out[base + 43] = b_norm(
                    quadrant_id_for_player(self.num_agents, player_id, p.init_x, p.init_y) as f64
                        / 3.0,
                );
                out[base + 44] = b_norm(owner_rel as f64 / 4.0);
            }
        }
    }

    fn write_v3_player_block(&self, player_id: usize, out: &mut [f32], caches: &V3StepCaches) {
        let order = player_order(self.num_agents, player_id);
        let total_controlled = caches.controlled_ships.iter().sum::<f64>().max(1.0);
        let total_prod = caches.owned_prod.iter().sum::<f64>().max(1.0);

        let board_half = BOARD_SIZE / 2.0;
        let (xx, xy, yx, yy, ox, oy) = seat_canonical_transform_v3(self.num_agents, player_id);

        for (slot, &pid) in order.iter().enumerate() {
            let base = slot * V3_PLAYER_FEATS;
            if pid == usize::MAX {
                out[base] = -1.0;
                continue;
            }
            let alive = caches.owned_planets[pid] > 0 || caches.fleet_count[pid] > 0;
            out[base] = bin_norm(alive);
            out[base + 1] = b_norm(caches.controlled_ships[pid] / CLAMP_FACTOR_25000);
            out[base + 2] = b_norm(caches.planet_ships[pid] / CLAMP_FACTOR_20000);
            out[base + 3] = b_norm(caches.fleet_ships[pid] / CLAMP_FACTOR_15000);
            out[base + 4] = b_norm(caches.owned_prod[pid] / MAX_TOTAL_PROD);
            out[base + 5] = b_norm(caches.owned_planets[pid] as f64 / V3_MAX_NORMAL_PLANETS as f64);
            out[base + 6] = b_norm(caches.fleet_count[pid] as f64 / 50.0);
            out[base + 7] = b_norm(caches.controlled_ships[pid] / total_controlled);
            out[base + 8] = b_norm(caches.owned_prod[pid] / total_prod);
            out[base + 9] = b_norm(caches.owned_prod[pid] / caches.base.total_prod_all.max(1.0));
            out[base + 10] = b_norm(caches.rank_by_ships[pid] as f64 / 3.0);
            out[base + 11] = b_norm(caches.rank_by_prod[pid] as f64 / 3.0);
            out[base + 12] = bin_norm(caches.rank_by_ships[pid] == 3);
            out[base + 13] = bin_norm(caches.rank_by_ships[pid] == 0);

            // CHANGES
            // let (cx, cy, cr) = caches.centroid[pid];
            // out[base + 14] = s_norm(cx - CENTER, BOARD_SIZE / 2.0);
            // out[base + 15] = s_norm(cy - CENTER, BOARD_SIZE / 2.0);
            // out[base + 16] = b_norm(cr / (BOARD_SIZE / 2.0));

            let (cx, cy, cr) = caches.centroid[pid];
            let rcx = ox + xx * cx + xy * cy;
            let rcy = oy + yx * cx + yy * cy;

            out[base + 14] = rot_norm_v3(rcx, CENTER, board_half);
            out[base + 15] = rot_norm_v3(rcy, CENTER, board_half);
            out[base + 16] = b_norm(cr / 75.0);
            // CHANGES DONE

            let (mcx, mcy, _) = caches.centroid[player_id];
            out[base + 17] = b_norm(dist(cx, cy, mcx, mcy) / 141.5);
            let pair_to_me = caches.player_pair[player_id][pid];
            let pressure_to_me = pair_to_me.pressure;
            let pressure_from_me = pair_to_me.pressure_from_viewer;
            let inbound_to_me = pair_to_me.inbound_to_my_planets;
            let frontier_near = pair_to_me.frontier_ships;
            let hit_25 = pair_to_me.hit_25;
            let hit_50 = pair_to_me.hit_50;
            out[base + 18] = b_norm(pair_to_me.border_adjacency / 12.0);
            out[base + 19] = b_norm(pressure_to_me / CLAMP_FACTOR_5000);
            out[base + 20] = b_norm(pressure_from_me / CLAMP_FACTOR_5000);
            out[base + 21] =
                b_norm((caches.fleet_ships[pid] - pressure_to_me).max(0.0) / CLAMP_FACTOR_10000);
            out[base + 22] = b_norm(inbound_to_me / CLAMP_FACTOR_5000);
            out[base + 23] = b_norm(frontier_near / CLAMP_FACTOR_5000);
            out[base + 24] = b_norm(hit_25 / CLAMP_FACTOR_12000);
            out[base + 25] = b_norm(hit_50 / CLAMP_FACTOR_12000);
            out[base + 26] = 0.0;
            out[base + 27] = 0.0;
        }
    }

    fn write_v3_quadrant_block(&self, player_id: usize, out: &mut [f32], caches: &V3StepCaches) {
        for q in 0..4 {
            let base = q * V3_QUADRANT_FEATS;
            out[base] = b_norm(caches.quadrant_ships[player_id][q] / CLAMP_FACTOR_20000);
            out[base + 1] = b_norm(caches.quadrant_prod[player_id][q] / MAX_TOTAL_PROD);
            out[base + 2] = b_norm(caches.quadrant_planets[player_id][q] as f64 / 20.0);
            let summary = caches.quadrant_summary[player_id][q];
            let neutral_ships = summary.neutral_ships;
            let neutral_prod = summary.neutral_prod;
            let opp_ships = summary.opp_ships;
            let opp_prod = summary.opp_prod;
            out[base + 3] = b_norm(neutral_ships / CLAMP_FACTOR_500);
            out[base + 4] = b_norm(neutral_prod / MAX_TOTAL_PROD);
            out[base + 5] = b_norm(opp_ships[1] / CLAMP_FACTOR_20000);
            out[base + 6] = b_norm(opp_ships[2] / CLAMP_FACTOR_20000);
            out[base + 7] = b_norm(opp_ships[3] / CLAMP_FACTOR_20000);
            out[base + 8] = b_norm(opp_prod[1] / MAX_TOTAL_PROD);
            out[base + 9] = b_norm(opp_prod[2] / MAX_TOTAL_PROD);
            out[base + 10] = b_norm(opp_prod[3] / MAX_TOTAL_PROD);
            let enemy_in_q = opp_ships.iter().sum::<f64>();
            let my_inbound = summary.my_inbound;
            let enemy_inbound = summary.enemy_inbound;
            let enemy_hit_25 = summary.enemy_hit_25;
            let reinforce_25 = summary.reinforce_25;
            let defense = summary.defense;
            let vulnerable = summary.vulnerable_count;
            out[base + 11] = b_norm(my_inbound / CLAMP_FACTOR_5000);
            out[base + 12] = b_norm(enemy_inbound / CLAMP_FACTOR_10000);
            out[base + 13] = b_norm(summary.border_adjacency / 10.0);
            out[base + 14] = b_norm(vulnerable / 10.0);
            out[base + 15] = b_norm(25.0 * enemy_hit_25 / (defense + reinforce_25).max(1.0));
            out[base + 16] = s_norm(
                caches.quadrant_ships[player_id][q] - enemy_in_q,
                caches.quadrant_ships[player_id][q].max(1.0),
            );
            out[base + 17] = b_norm(summary.second_front_risk / CLAMP_FACTOR_20000);
            out[base + 18] = b_norm(enemy_hit_25 / CLAMP_FACTOR_20000);
            out[base + 19] = b_norm(reinforce_25 / CLAMP_FACTOR_20000);
            out[base + 20] = b_norm((neutral_prod + opp_prod.iter().sum::<f64>()) / MAX_TOTAL_PROD);
            out[base + 21] = b_norm(neutral_prod / MAX_TOTAL_PROD);
            out[base + 22] = b_norm(summary.avg_eta_from_me / 100.0);
            out[base + 23] = b_norm(summary.avg_eta_from_enemy / 100.0);
            out[base + 24] = s_norm(summary.avg_eta_from_enemy - summary.avg_eta_from_me, 50.0);
            out[base + 25] = b_norm(summary.sun_fraction);
        }
    }

    fn write_v3_global_block(
        &self,
        player_id: usize,
        v2_globals: &[f32],
        out: &mut [f32],
        caches: &V3StepCaches,
    ) {
        out.fill(0.0);
        out[0] = b_norm(self.step_count as f64 / EPISODE_STEPS as f64);
        out[1] =
            b_norm((EPISODE_STEPS.saturating_sub(self.step_count)) as f64 / EPISODE_STEPS as f64);
        let next_comet = COMET_SPAWN_STEPS
            .iter()
            .copied()
            .find(|s| *s > self.step_count)
            .map(|s| s - self.step_count)
            .unwrap_or(EPISODE_STEPS);
        out[2] = b_norm(next_comet as f64 / EPISODE_STEPS as f64);
        out[3] = b_norm(self.angular_velocity / 0.05);
        out[4] = b_norm(self.num_agents as f64 / 4.0);
        let alive = (0..self.num_agents.min(4))
            .filter(|&p| caches.owned_planets[p] > 0 || caches.fleet_count[p] > 0)
            .count() as f64;
        out[5] = b_norm(alive / 4.0);
        out[6] = b_norm(self.planets.len() as f64 / V3_MAX_NORMAL_PLANETS as f64);
        out[7] = b_norm(caches.base.total_prod_all / MAX_TOTAL_PROD);
        out[8] = b_norm(caches.base.mean_prod / 5.0);
        out[9] = b_norm(self.planets.len() as f64 / caches.base.total_prod_all.max(1.0));
        out[10] = b_norm(
            caches.controlled_ships[player_id]
                / caches.controlled_ships.iter().sum::<f64>().max(1.0),
        );
        out[11] =
            b_norm(caches.owned_prod[player_id] / caches.owned_prod.iter().sum::<f64>().max(1.0));
        out[12] = b_norm(caches.owned_prod[player_id] / caches.base.total_prod_all.max(1.0));
        out[13] =
            b_norm(caches.fleet_ships[player_id] / caches.controlled_ships[player_id].max(1.0));
        out[14] = b_norm(caches.owned_planets[player_id] as f64 / V3_MAX_NORMAL_PLANETS as f64);
        out[15] = b_norm((1.0 + caches.controlled_ships[player_id]).ln() / CLAMP_FACTOR_25000.ln());
        let enemy_ships = caches
            .controlled_ships
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != player_id)
            .map(|(_, v)| *v)
            .sum::<f64>();
        out[16] = b_norm((1.0 + enemy_ships).ln() / CLAMP_FACTOR_25000.ln());
        // CHANGES
        // let (cx, cy, cr) = caches.centroid[player_id];
        // out[17] = s_norm(cx - CENTER, BOARD_SIZE / 2.0);
        // out[18] = s_norm(cy - CENTER, BOARD_SIZE / 2.0);
        // out[19] = b_norm(cr / (BOARD_SIZE / 2.0));

        let board_half = BOARD_SIZE / 2.0;
        let (xx, xy, yx, yy, ox, oy) = seat_canonical_transform_v3(self.num_agents, player_id);

        let (cx, cy, cr) = caches.centroid[player_id];
        let rcx = ox + xx * cx + xy * cy;
        let rcy = oy + yx * cx + yy * cy;

        out[17] = rot_norm_v3(rcx, CENTER, board_half);
        out[18] = rot_norm_v3(rcy, CENTER, board_half);
        out[19] = b_norm(cr / 75.0);
        // CHANGES DONE

        out[20] = b_norm((1.0 + caches.fleet_count[player_id] as f64).ln() / 8.0);
        let my_defense = caches.planet_ships[player_id];
        let my_reinforce_25 = caches.global_reinforce_25[player_id];
        let enemy_hit_25 = caches.global_enemy_hit_25[player_id];
        out[21] =
            b_norm(((enemy_hit_25 / (my_defense + my_reinforce_25).max(1.0)) as f64).ln() / 6.0);
        let neutral_ships = caches.neutral_ships;
        let neutral_prod = caches.neutral_prod;
        out[22] = b_norm(neutral_ships / caches.base.total_ships.max(1.0));
        out[23] = b_norm(neutral_prod / caches.base.total_prod_all.max(1.0));
        let leader = caches
            .controlled_ships
            .iter()
            .copied()
            .fold(1.0_f64, f64::max);
        out[24] = s_norm(caches.controlled_ships[player_id] - leader, leader);
        out[25] = b_norm(caches.controlled_ships[player_id] / leader);
        out[26] = v2_globals.get(24).copied().unwrap_or(0.0);
        out[27] =
            b_norm(caches.enemy_owned_planets[player_id] as f64 / V3_MAX_NORMAL_PLANETS as f64);
        out[28] = 0.0;
        out[29] = 0.0;
    }

    fn write_v3_global_block_direct(
        &self,
        player_id: usize,
        out: &mut [f32],
        caches: &V3StepCaches,
    ) {
        out.fill(0.0);
        out[0] = b_norm(self.step_count as f64 / EPISODE_STEPS as f64);
        out[1] =
            b_norm((EPISODE_STEPS.saturating_sub(self.step_count)) as f64 / EPISODE_STEPS as f64);
        let next_comet = COMET_SPAWN_STEPS
            .iter()
            .copied()
            .find(|s| *s > self.step_count)
            .map(|s| s - self.step_count)
            .unwrap_or(EPISODE_STEPS);
        out[2] = b_norm(next_comet as f64 / EPISODE_STEPS as f64);
        out[3] = b_norm(self.angular_velocity / 0.05);
        out[4] = b_norm(self.num_agents as f64 / 4.0);
        let alive = (0..self.num_agents.min(4))
            .filter(|&p| caches.owned_planets[p] > 0 || caches.fleet_count[p] > 0)
            .count() as f64;
        out[5] = b_norm(alive / 4.0);
        out[6] = b_norm(self.planets.len() as f64 / V3_MAX_NORMAL_PLANETS as f64);
        out[7] = b_norm(caches.base.total_prod_all / MAX_TOTAL_PROD);
        out[8] = b_norm(caches.base.mean_prod / 5.0);
        out[9] = b_norm(self.planets.len() as f64 / caches.base.total_prod_all.max(1.0));
        out[10] = b_norm(
            caches.controlled_ships[player_id]
                / caches.controlled_ships.iter().sum::<f64>().max(1.0),
        );
        out[11] =
            b_norm(caches.owned_prod[player_id] / caches.owned_prod.iter().sum::<f64>().max(1.0));
        out[12] = b_norm(caches.owned_prod[player_id] / caches.base.total_prod_all.max(1.0));
        out[13] =
            b_norm(caches.fleet_ships[player_id] / caches.controlled_ships[player_id].max(1.0));
        out[14] = b_norm(caches.owned_planets[player_id] as f64 / V3_MAX_NORMAL_PLANETS as f64);
        out[15] = b_norm((1.0 + caches.controlled_ships[player_id]).ln() / CLAMP_FACTOR_25000.ln());
        let enemy_ships = caches
            .controlled_ships
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != player_id)
            .map(|(_, v)| *v)
            .sum::<f64>();
        out[16] = b_norm((1.0 + enemy_ships).ln() / CLAMP_FACTOR_25000.ln());
        // CHANGES
        // let (cx, cy, cr) = caches.centroid[player_id];
        // out[17] = s_norm(cx - CENTER, BOARD_SIZE / 2.0);
        // out[18] = s_norm(cy - CENTER, BOARD_SIZE / 2.0);
        // out[19] = b_norm(cr / (BOARD_SIZE / 2.0));

        let board_half = BOARD_SIZE / 2.0;
        let (xx, xy, yx, yy, ox, oy) = seat_canonical_transform_v3(self.num_agents, player_id);

        let (cx, cy, cr) = caches.centroid[player_id];
        let rcx = ox + xx * cx + xy * cy;
        let rcy = oy + yx * cx + yy * cy;

        out[17] = rot_norm_v3(rcx, CENTER, board_half);
        out[18] = rot_norm_v3(rcy, CENTER, board_half);
        out[19] = b_norm(cr / board_half);
        // CHANGES DONE

        out[20] = b_norm((1.0 + caches.fleet_count[player_id] as f64).ln() / 8.0);
        let my_defense = caches.planet_ships[player_id];
        let my_reinforce_25 = reinforce_power_to_player(self, player_id, 25.0, None);
        let enemy_hit_25 = hit_power_to_player(self, player_id, None, 25.0, None);
        out[21] =
            b_norm(((enemy_hit_25 / (my_defense + my_reinforce_25).max(1.0)) as f64).ln() / 6.0);
        let neutral_ships: f64 = self
            .planets
            .iter()
            .filter(|p| p.owner < 0)
            .map(|p| p.ships)
            .sum();
        let neutral_prod: f64 = self
            .planets
            .iter()
            .filter(|p| p.owner < 0)
            .map(|p| p.production)
            .sum();
        out[22] = b_norm(neutral_ships / caches.base.total_ships.max(1.0));
        out[23] = b_norm(neutral_prod / caches.base.total_prod_all.max(1.0));
        let leader = caches
            .controlled_ships
            .iter()
            .copied()
            .fold(1.0_f64, f64::max);
        out[24] = s_norm(caches.controlled_ships[player_id] - leader, leader);
        out[25] = b_norm(caches.controlled_ships[player_id] / leader);
        let total_planet_count = caches.base.total_planet_count.max(1);
        let total_prod_all = caches.base.total_prod_all.max(0.0);
        let prod_per_planet_now = total_prod_all / total_planet_count as f64;
        out[26] =
            ((prod_per_planet_now - self.prod_per_planet_initial) / 5.0).clamp(-1.0, 1.0) as f32;
        out[27] = b_norm(
            (self
                .planets
                .iter()
                .filter(|p| p.owner >= 0 && p.owner != player_id as i32)
                .count() as f64)
                / V3_MAX_NORMAL_PLANETS as f64,
        );
        out[28] = 0.0;
        out[29] = 0.0;
    }

    pub fn compile_v3_action_row_with_caches(
        &self,
        player_id: i32,
        nn_row: &[f32],
        out_buf: &mut [f64],
        caches: &V3StepCaches,
    ) -> u32 {
        debug_assert_eq!(nn_row.len(), V3_ACTION_DIM);
        debug_assert_eq!(out_buf.len(), ACTION_DIM);
        for i in 0..MAX_PLANETS {
            out_buf[i * 3] = -1.0;
            out_buf[i * 3 + 1] = 0.0;
            out_buf[i * 3 + 2] = 0.0;
        }
        let p_idx = if player_id >= 0 && (player_id as usize) < 4 {
            player_id as usize
        } else {
            return 0;
        };
        let mine = &caches.mine[p_idx];
        let enemy = &caches.enemy[p_idx];
        let resolve_target = |logit: usize| -> Option<usize> {
            if logit < V3_MAX_NORMAL_PLANETS {
                mine.get(logit).copied()
            } else if logit < V3_TARGET_INDEX_DIM {
                enemy.get(logit - V3_MAX_NORMAL_PLANETS).copied()
            } else {
                None
            }
        };
        let mut invalid = 0u32;
        let mut slot = 0usize;
        for src_slot in 0..V3_MAX_NORMAL_PLANETS {
            let launch_mode = nn_row[src_slot * 3] as i64;
            if launch_mode <= 0 {
                continue;
            }
            if launch_mode > 2 {
                invalid += 1;
                continue;
            }
            if src_slot >= mine.len() || slot >= MAX_PLANETS {
                invalid += 1;
                continue;
            }
            let src_idx = mine[src_slot];
            let src = &self.planets[src_idx];
            if src.ships < 1.0 {
                invalid += 1;
                continue;
            }
            let target_raw = nn_row[src_slot * 3 + 1] as i64;
            if target_raw < 0 || target_raw as usize >= V3_TARGET_INDEX_DIM {
                invalid += 1;
                continue;
            }
            let Some(tgt_idx) = resolve_target(target_raw as usize) else {
                invalid += 1;
                continue;
            };
            if tgt_idx == src_idx {
                invalid += 1;
                continue;
            }
            let tgt = &self.planets[tgt_idx];
            let bucket_raw = nn_row[src_slot * 3 + 2] as i64;
            if bucket_raw < 0 || bucket_raw as usize >= V3_SHIP_BUCKETS {
                invalid += 1;
                continue;
            }
            let bucket = bucket_raw as usize;
            let eta = dist(src.x, src.y, tgt.x, tgt.y) / SHIP_SPEED;
            let exact_cost = action_target_capture_cost(tgt.ships, tgt.production, tgt.owner, eta);
            let requested = if launch_mode == 1 {
                let pct = V3_TARGET_MODE_PCTS[bucket];
                if pct < 0.0 {
                    exact_cost
                } else {
                    exact_cost * pct
                }
            } else {
                src.ships * V3_SOURCE_MODE_PCTS[bucket]
            };
            if launch_mode == 1 && requested.floor() > src.ships {
                invalid += 1;
                continue;
            }
            let ships = requested.floor().clamp(1.0, src.ships);
            let route = solve_v3_route(self, src, tgt, ships);
            if route.crosses_sun {
                invalid += 1;
                continue;
            }
            out_buf[slot * 3] = src.id as f64;
            out_buf[slot * 3 + 1] = route.angle;
            out_buf[slot * 3 + 2] = ships;
            slot += 1;
        }
        invalid
    }

    pub fn append_v3_comet_evacuations(&self, player_id: usize, out_buf: &mut [f64]) -> u32 {
        if self.comets.is_empty() || player_id >= self.num_agents {
            return 0;
        }
        debug_assert_eq!(out_buf.len(), ACTION_DIM);

        let mut appended = 0u32;
        for comet_idx in 0..self.planets.len() {
            let comet = &self.planets[comet_idx];
            if !comet.is_comet
                || comet.owner != player_id as i32
                || comet.ships < 2.0
                || action_buf_uses_source(out_buf, comet.id)
            {
                continue;
            }
            let Some(remaining_life) = self.comet_remaining_life(comet.id) else {
                continue;
            };
            let ships = comet.ships.floor();
            if ships < 1.0 {
                continue;
            }
            let best_eta = self.best_v3_comet_landing_eta(comet_idx, ships, player_id);
            let threshold = best_eta
                .map(|eta| V3_COMET_EVAC_THRESHOLD.max(eta.ceil() as i64 + 2))
                .unwrap_or(V3_COMET_EVAC_THRESHOLD);
            if remaining_life > threshold {
                continue;
            }
            let Some((angle, _target_idx)) =
                self.choose_v3_comet_evacuate_target(comet_idx, ships, player_id, remaining_life)
            else {
                continue;
            };
            let Some(slot) = first_free_action_slot(out_buf) else {
                break;
            };
            out_buf[slot * 3] = comet.id as f64;
            out_buf[slot * 3 + 1] = angle;
            out_buf[slot * 3 + 2] = ships;
            appended += 1;
        }
        appended
    }

    /// Compile a V2-format NN action row directly into the V3 low-level action buffer.
    /// V2 NN row per source: (launch 0/1, target_logit, bucket_v2).
    /// Conversion: launch >= 0.5 → launch_mode 2 (source-pct); bucket_v3 = clamp(bucket_v2 + 1, 1, 4).
    pub fn compile_v2_nn_row_as_v3_with_caches(
        &self,
        player_id: i32,
        v2_nn_row: &[f32],
        out_buf: &mut [f64],
        caches: &V3StepCaches,
    ) -> u32 {
        debug_assert_eq!(v2_nn_row.len(), V3_ACTION_DIM);
        debug_assert_eq!(out_buf.len(), ACTION_DIM);
        for i in 0..MAX_PLANETS {
            out_buf[i * 3] = -1.0;
            out_buf[i * 3 + 1] = 0.0;
            out_buf[i * 3 + 2] = 0.0;
        }
        let p_idx = if player_id >= 0 && (player_id as usize) < 4 {
            player_id as usize
        } else {
            return 0;
        };
        let mine = &caches.mine[p_idx];
        let enemy = &caches.enemy[p_idx];
        let resolve_target = |logit: usize| -> Option<usize> {
            if logit < V3_MAX_NORMAL_PLANETS {
                mine.get(logit).copied()
            } else if logit < V3_TARGET_INDEX_DIM {
                enemy.get(logit - V3_MAX_NORMAL_PLANETS).copied()
            } else {
                None
            }
        };
        let mut invalid = 0u32;
        let mut slot = 0usize;
        for src_slot in 0..V3_MAX_NORMAL_PLANETS {
            let v2_launch = v2_nn_row[src_slot * 3];
            if v2_launch < 0.5 {
                continue;
            }
            // V2 launch → V3 launch_mode 2 (source-pct mode)
            if src_slot >= mine.len() || slot >= MAX_PLANETS {
                invalid += 1;
                continue;
            }
            let src_idx = mine[src_slot];
            let src = &self.planets[src_idx];
            if src.ships < 1.0 {
                invalid += 1;
                continue;
            }
            let target_raw = v2_nn_row[src_slot * 3 + 1] as i64;
            if target_raw < 0 || target_raw as usize >= V3_TARGET_INDEX_DIM {
                invalid += 1;
                continue;
            }
            let Some(tgt_idx) = resolve_target(target_raw as usize) else {
                invalid += 1;
                continue;
            };
            if tgt_idx == src_idx {
                invalid += 1;
                continue;
            }
            let tgt = &self.planets[tgt_idx];
            // V2 bucket → V3 bucket: clamp(bucket_v2 + 1, 1, 4)
            let v2_bucket = v2_nn_row[src_slot * 3 + 2];
            let v3_bucket = ((v2_bucket + 1.0).clamp(1.0, 4.0)) as usize;
            let bucket = v3_bucket.min(V3_SHIP_BUCKETS - 1);
            // Always source-pct mode (launch_mode == 2)
            let requested = src.ships * V3_SOURCE_MODE_PCTS[bucket];
            let ships = requested.floor().clamp(1.0, src.ships);
            let route = solve_v3_route(self, src, tgt, ships);
            if route.crosses_sun {
                invalid += 1;
                continue;
            }
            out_buf[slot * 3] = src.id as f64;
            out_buf[slot * 3 + 1] = route.angle;
            out_buf[slot * 3 + 2] = ships;
            slot += 1;
        }
        invalid
    }

    pub fn fill_random_v3_opp_actions_with_caches(
        &mut self,
        player_id: i32,
        out: &mut [f32],
        caches: &V3StepCaches,
    ) {
        debug_assert_eq!(out.len(), V3_ACTION_DIM);
        out.iter_mut().for_each(|v| *v = 0.0);
        let p_idx = if player_id >= 0 && (player_id as usize) < 4 {
            player_id as usize
        } else {
            return;
        };
        let mine = &caches.mine[p_idx];
        let enemy = &caches.enemy[p_idx];
        let n_mine = mine.len().min(V3_MAX_NORMAL_PLANETS);
        let n_enemy = enemy.len().min(V3_MAX_NORMAL_PLANETS);
        if n_mine == 0 || n_mine + n_enemy <= 1 {
            return;
        }

        let mut targets = Vec::with_capacity(n_mine + n_enemy);
        for slot in 0..n_mine {
            targets.push(slot);
        }
        for slot in 0..n_enemy {
            targets.push(V3_MAX_NORMAL_PLANETS + slot);
        }

        for src_slot in 0..n_mine {
            if !self.opp_rng.gen_bool(0.5) {
                continue;
            }
            let src_idx = mine[src_slot];
            if self.planets[src_idx].ships < 1.0 {
                continue;
            }
            let mut target = targets[self.opp_rng.gen_range(0..targets.len())];
            if target == src_slot && targets.len() > 1 {
                target =
                    targets[(self.opp_rng.gen_range(0..targets.len() - 1) + 1) % targets.len()];
            }
            out[src_slot * 3] = 2.0;
            out[src_slot * 3 + 1] = target as f32;
            out[src_slot * 3 + 2] = self.opp_rng.gen_range(0..V3_SHIP_BUCKETS) as f32;
        }
    }
}

fn copy_planet_block_v3(src: &[f32], source_indices: &[usize], env: &OrbitEnv, dst: &mut [f32]) {
    let mut dst_slot = 0usize;
    for (src_slot, &planet_idx) in source_indices
        .iter()
        .take(V3_MAX_NORMAL_PLANETS)
        .enumerate()
    {
        if env.planets[planet_idx].is_comet {
            continue;
        }
        if dst_slot >= V3_MAX_NORMAL_PLANETS {
            break;
        }
        let src_base = src_slot * PLANET_FEATS;
        let dst_base = dst_slot * V3_PLANET_FEATS;
        dst[dst_base..dst_base + PLANET_FEATS]
            .copy_from_slice(&src[src_base..src_base + PLANET_FEATS]);
        dst_slot += 1;
    }
    for slot in dst_slot..V3_MAX_NORMAL_PLANETS {
        let base = slot * V3_PLANET_FEATS;
        dst[base] = -1.0;
        for k in 1..V3_PLANET_FEATS {
            dst[base + k] = 0.0;
        }
    }
}

#[inline]
fn action_buf_uses_source(action_buf: &[f64], source_id: usize) -> bool {
    action_buf
        .chunks_exact(3)
        .any(|chunk| chunk[0] >= 0.0 && chunk[0] as usize == source_id && chunk[2] > 0.0)
}

#[inline]
fn first_free_action_slot(action_buf: &[f64]) -> Option<usize> {
    action_buf
        .chunks_exact(3)
        .position(|chunk| chunk[0] < 0.0 || chunk[2] <= 0.0)
}

fn v3_comet_target_value(p: &Planet, eta: f64) -> f64 {
    let center = (18.0 - dist(p.x, p.y, CENTER, CENTER) * 0.25).max(0.0);
    p.production * 8.0 + center + p.ships * 0.15 - eta
}

impl OrbitEnv {
    fn comet_remaining_life(&self, planet_id: usize) -> Option<i64> {
        for group in &self.comets {
            let Some(local_idx) = group.planet_ids.iter().position(|&pid| pid == planet_id) else {
                continue;
            };
            let path = group.paths.get(local_idx)?;
            return Some((path.len() as i64 - group.path_index).max(0));
        }
        None
    }

    fn best_v3_comet_landing_eta(
        &self,
        comet_idx: usize,
        ships: f64,
        player_id: usize,
    ) -> Option<f64> {
        let comet = &self.planets[comet_idx];
        let mut best: Option<f64> = None;
        for (target_idx, target) in self.planets.iter().enumerate() {
            if target_idx == comet_idx || target.is_comet {
                continue;
            }
            let route = solve_v3_route(self, comet, target, ships);
            if route.crosses_sun {
                continue;
            }
            if target.owner == player_id as i32 {
                best = Some(best.map(|b| b.min(route.eta)).unwrap_or(route.eta));
                continue;
            }
            let max_speed_eta = dist(comet.x, comet.y, target.x, target.y) / SHIP_SPEED;
            let cost = action_target_capture_cost(
                target.ships,
                target.production,
                target.owner,
                max_speed_eta,
            );
            if ships + 0.5 >= cost {
                best = Some(best.map(|b| b.min(route.eta)).unwrap_or(route.eta));
            }
        }
        best
    }

    fn choose_v3_comet_evacuate_target(
        &self,
        comet_idx: usize,
        ships: f64,
        player_id: usize,
        remaining_life: i64,
    ) -> Option<(f64, usize)> {
        let comet = &self.planets[comet_idx];

        let mut owned_best: Option<(f64, f64, usize)> = None;
        for (target_idx, target) in self.planets.iter().enumerate() {
            if target_idx == comet_idx || target.is_comet || target.owner != player_id as i32 {
                continue;
            }
            let route = solve_v3_route(self, comet, target, ships);
            if route.crosses_sun {
                continue;
            }
            if owned_best
                .map(|(_, eta, _)| route.eta < eta)
                .unwrap_or(true)
            {
                owned_best = Some((route.angle, route.eta, target_idx));
            }
        }
        if let Some((angle, _eta, target_idx)) = owned_best {
            return Some((angle, target_idx));
        }

        let mut capture_best: Option<(f64, f64, usize)> = None;
        for (target_idx, target) in self.planets.iter().enumerate() {
            if target_idx == comet_idx || target.is_comet || target.owner == player_id as i32 {
                continue;
            }
            let route = solve_v3_route(self, comet, target, ships);
            if route.crosses_sun {
                continue;
            }
            let max_speed_eta = dist(comet.x, comet.y, target.x, target.y) / SHIP_SPEED;
            let cost = action_target_capture_cost(
                target.ships,
                target.production,
                target.owner,
                max_speed_eta,
            );
            if ships + 0.5 < cost {
                continue;
            }
            let score = v3_comet_target_value(target, route.eta);
            if capture_best
                .map(|(_, best_score, _)| score > best_score)
                .unwrap_or(true)
            {
                capture_best = Some((route.angle, score, target_idx));
            }
        }
        if let Some((angle, _score, target_idx)) = capture_best {
            return Some((angle, target_idx));
        }

        let mut fallback_best: Option<(f64, f64, usize)> = None;
        for (target_idx, target) in self.planets.iter().enumerate() {
            if target_idx == comet_idx {
                continue;
            }
            if target.is_comet {
                let target_life = self.comet_remaining_life(target.id).unwrap_or(0);
                if target_life <= remaining_life + 3 {
                    continue;
                }
            }
            let route = solve_v3_route(self, comet, target, ships);
            if route.crosses_sun {
                continue;
            }
            let rank = if target.is_comet {
                route.eta + 1000.0
            } else {
                route.eta
            };
            if fallback_best
                .map(|(_, best_rank, _)| rank < best_rank)
                .unwrap_or(true)
            {
                fallback_best = Some((route.angle, rank, target_idx));
            }
        }
        fallback_best.map(|(angle, _rank, target_idx)| (angle, target_idx))
    }
}

// CHNAGED
// fn player_order(num_agents: usize, player_id: usize) -> [usize; 4] {
//     if num_agents == 2 {
//         [player_id, usize::MAX, usize::MAX, (player_id + 1) % 2]
//     } else {
//         [
//             player_id,
//             (player_id + 1) % 4,
//             (player_id + 3) % 4,
//             (player_id + 2) % 4,
//         ]
//     }
// }

fn player_order(num_agents: usize, player_id: usize) -> [usize; 4] {
    if num_agents == 2 {
        return [player_id, usize::MAX, usize::MAX, (player_id + 1) % 2];
    }

    let (cw_p, ccw_p, diag_p) = seat_relative_owners_v3(num_agents, player_id);

    [
        player_id,
        ccw_p as usize,  // relation id 2
        diag_p as usize, // relation id 3
        cw_p as usize,   // relation id 4
    ]
}

fn target_capture_cost(ships: f64, prod: f64, owner: i32, eta_at_max_speed: f64) -> f64 {
    fast_capture_cost(ships, prod, owner, eta_at_max_speed)
}

pub(crate) fn action_target_capture_cost(
    ships: f64,
    prod: f64,
    owner: i32,
    eta_at_max_speed: f64,
) -> f64 {
    fast_capture_cost(ships, prod, owner, eta_at_max_speed)
}

#[inline(always)]
fn lookup_exact_cost(d: usize, p: usize, b: usize) -> (u16, u16) {
    debug_assert_eq!(
        EXACT_COST_LUT_BYTES.len(),
        EXACT_COST_D * EXACT_COST_P * EXACT_COST_B * EXACT_COST_ENTRY_BYTES
    );

    let d = d.min(EXACT_COST_D - 1);
    let p = p.clamp(1, EXACT_COST_P);
    let b = b.min(EXACT_COST_B - 1);
    let idx = ((d * EXACT_COST_P + (p - 1)) * EXACT_COST_B + b) * EXACT_COST_ENTRY_BYTES;

    let cost = u16::from_le_bytes([EXACT_COST_LUT_BYTES[idx], EXACT_COST_LUT_BYTES[idx + 1]]);
    let threshold =
        u16::from_le_bytes([EXACT_COST_LUT_BYTES[idx + 2], EXACT_COST_LUT_BYTES[idx + 3]]);

    (cost, threshold)
}

#[inline(always)]
fn fast_capture_cost(ships: f64, prod: f64, owner: i32, eta_at_max_speed: f64) -> f64 {
    let b = (ships.max(0.0) + 1.0).ceil() as usize;
    if owner < 0 || eta_at_max_speed <= 0.0 {
        return b as f64;
    }

    let d = (eta_at_max_speed.max(0.0) * SHIP_SPEED).ceil() as usize;
    let p = (prod.round() as usize).clamp(1, EXACT_COST_P);
    if b >= EXACT_COST_B {
        return b as f64 + (p as f64 * d as f64) / SHIP_SPEED;
    }

    lookup_exact_cost(d, p, b).0 as f64
}

#[cfg(test)]
fn self_consistent_capture_cost(ships: f64, prod: f64, owner: i32, eta_at_max_speed: f64) -> f64 {
    let b = ships.max(0.0) + 1.0;
    let p = if owner < 0 { 0.0 } else { prod.max(0.0) };
    if p <= 0.0 || eta_at_max_speed <= 0.0 {
        return b;
    }

    let distance = eta_at_max_speed.max(0.0) * SHIP_SPEED;
    let a = p * distance;
    let fastest_cost = b + a / SHIP_SPEED;
    if fastest_cost >= 1000.0 {
        return fastest_cost;
    }

    let mut lo = fastest_cost;
    let mut hi = (b + a).min(1000.0).max(lo);
    for i in 1..=3 {
        let next_lo = b + a / fleet_speed_v3(hi);
        let next_hi = b + a / fleet_speed_v3(lo);
        lo = next_lo.min(next_hi);
        hi = next_hi.max(next_lo);
        if hi - lo <= 0.5 || i == 3 {
            return hi;
        }
    }
    hi
}

fn nearest_eta_from_player(env: &OrbitEnv, player_id: usize, target_idx: usize) -> f64 {
    let tgt = &env.planets[target_idx];
    env.planets
        .iter()
        .filter(|p| p.owner == player_id as i32 && p.id != tgt.id)
        .map(|p| dist(p.x, p.y, tgt.x, tgt.y) / SHIP_SPEED)
        .fold(100.0, f64::min)
}

fn eta_from_nearest_mine_v3(env: &OrbitEnv, player_id: usize, target_idx: usize) -> f64 {
    if env.planets[target_idx].owner == player_id as i32 {
        0.0
    } else {
        nearest_eta_from_player(env, player_id, target_idx)
    }
}

fn nearest_eta_from_opponent(env: &OrbitEnv, player_id: usize, target_idx: usize) -> f64 {
    let tgt = &env.planets[target_idx];
    env.planets
        .iter()
        .filter(|p| p.owner >= 0 && p.owner != player_id as i32)
        .map(|p| dist(p.x, p.y, tgt.x, tgt.y) / SHIP_SPEED)
        .fold(100.0, f64::min)
}

fn write_board_spec_block(spec: &BoardSpec, player_id: usize, out: &mut [f32]) {
    out[0] = b_norm(spec.economy_cluster as f64 / 3.0);
    out[1] = b_norm(spec.orbit_cluster as f64 / 3.0);
    out[2] = b_norm(spec.spatial_cluster as f64 / 3.0);
    let denom = V3_CLUSTER_DISTANCE_CLIP.ln_1p();
    for i in 0..4 {
        out[3 + i] = b_norm(spec.economy_distances[i].ln_1p() / denom);
        out[7 + i] = b_norm(spec.orbit_distances[i].ln_1p() / denom);
        out[11 + i] = b_norm(spec.spatial_distances[i].ln_1p() / denom);
    }
    let raw = spec.player_raw[player_id.min(3)];
    if V3_USE_START_AWARE_BOARD_SPEC {
        out[15] = b_norm(raw[0] / 5.0);
        out[16] = bin_norm(raw[1] > 0.5);
        out[17] = b_norm(raw[2] / ROTATION_RADIUS_LIMIT);
        out[18] = b_norm(raw[3] / (BOARD_SIZE / 2.0));
        out[19] = b_norm(raw[6] / 15.0);
        out[20] = b_norm(raw[9] / 141.5);
        out[21] = b_norm(raw[8] / 0.05);
        return;
    }
    out[15] = b_norm(raw[3] / 50.0);
    out[16] = b_norm(raw[4] / 4.0);
    out[17] = b_norm(raw[2] / 20.0);
    out[18] = b_norm(raw[7]);
    out[19] = b_norm(raw[8]);
    out[20] = b_norm(raw[6] / 141.5);
    out[21] = b_norm(raw[9]);
}

fn write_expansion_block(candidates: &[ExpansionCandidate], env: &OrbitEnv, out: &mut [f32]) {
    for (i, c) in candidates
        .iter()
        .take(V3_MAX_EXPANSION_CANDIDATES)
        .enumerate()
    {
        let base = i * V3_EXPANSION_FEATS;
        let tgt = &env.planets[c.target_planet_idx];
        out[base] = 1.0;
        out[base + 1] = b_norm(c.target_slot as f64 / V3_TARGET_INDEX_DIM as f64);
        out[base + 2] = b_norm(c.source_slot as f64 / V3_MAX_NORMAL_PLANETS as f64);
        out[base + 3] = b_norm(tgt.production / 5.0);
        out[base + 4] = b_norm(tgt.ships / CLAMP_FACTOR_2500);
        out[base + 5] = b_norm(c.future_cost / CLAMP_FACTOR_5000);
        out[base + 6] = b_norm(c.eta / 100.0);
        out[base + 7] = b_norm(c.opponent_eta / 100.0);
        out[base + 8] = s_norm(c.eta_advantage, 100.0);
        out[base + 9] = b_norm(c.safe_send_fraction);
        out[base + 10] =
            b_norm((1.0 + c.source_vulnerability_after_launch).ln() / CLAMP_FACTOR_4000.ln());
        out[base + 11] = b_norm(c.quadrant_id as f64 / 3.0);
        out[base + 12] = bin_norm(c.path_crosses_sun);
        out[base + 13] = b_norm(c.roi);
    }
    for i in candidates.len()..V3_MAX_EXPANSION_CANDIDATES {
        out[i * V3_EXPANSION_FEATS] = -1.0;
    }
}

fn fleet_eta_to_planet(env: &OrbitEnv, fleet_idx: usize, planet_idx: usize) -> Option<f64> {
    let f = &env.fleets[fleet_idx];
    let p = &env.planets[planet_idx];
    let speed = fleet_speed_v3(f.ships);
    let ux = f.angle.cos();
    let uy = f.angle.sin();
    let mut eta = dist(f.x, f.y, p.x, p.y) / speed;
    for _ in 0..4 {
        let (tx, ty) = env.predict_target_pos(p, eta.max(0.0));
        let vx = tx - f.x;
        let vy = ty - f.y;
        let along = vx * ux + vy * uy;
        if along < 0.0 {
            return None;
        }
        eta = along / speed;
    }
    if eta < 0.0 || eta > 120.0 {
        return None;
    }
    let (tx, ty) = env.predict_target_pos(p, eta.max(0.0));
    let end_x = f.x + ux * speed * eta;
    let end_y = f.y + uy * speed * eta;
    if crosses_sun(f.x, f.y, end_x, end_y) {
        return None;
    }
    if dist(end_x, end_y, tx, ty) <= p.radius + speed {
        Some(eta)
    } else {
        None
    }
}

/// Memoize `fleet_eta_to_planet` for every (fleet, planet) pair once per step,
/// flattened as `fi * n_planets + pi`. The 1.1 broad-phase (segment vs
/// `aabb ± (radius+speed)`) is a proven superset of acceptance, so non-candidate
/// pairs are guaranteed `None` and skip the trig entirely. Candidate pairs store
/// the exact `Option<f64>`, so a table read is bit-identical to calling
/// `fleet_eta_to_planet` directly. Shared by the threat-cache inbound loop and
/// the feature-matrix `hit_power_to_single_planet`, which both probed it before.
fn build_fleet_planet_eta(
    env: &OrbitEnv,
    planet_aabb: &[(f64, f64, f64, f64)],
) -> Vec<Option<f64>> {
    let n_planets = env.planets.len();
    let n_fleets = env.fleets.len();
    let mut table = vec![None; n_fleets * n_planets];
    let use_bp = planet_aabb.len() == n_planets && n_planets <= 64;
    for (fi, f) in env.fleets.iter().enumerate() {
        if f.owner < 0 {
            continue;
        }
        let speed = fleet_speed_v3(f.ships);
        let ux = f.angle.cos();
        let uy = f.angle.sin();
        let reach = speed * 120.0;
        let ex = f.x + ux * reach;
        let ey = f.y + uy * reach;
        for (pi, p) in env.planets.iter().enumerate() {
            if use_bp {
                let bb = planet_aabb[pi];
                let pad = p.radius + speed;
                if !crate::env::segment_aabb_intersect(
                    f.x,
                    f.y,
                    ex,
                    ey,
                    bb.0 - pad,
                    bb.1 - pad,
                    bb.2 + pad,
                    bb.3 + pad,
                ) {
                    continue;
                }
            }
            table[fi * n_planets + pi] = fleet_eta_to_planet(env, fi, pi);
        }
    }
    table
}

fn solve_v3_route(env: &OrbitEnv, src: &Planet, tgt: &Planet, ships: f64) -> V3RoutePlan {
    let ships = ships.max(1.0);
    let speed = fleet_speed_v3(ships);
    let r_offset = src.radius + 0.1;

    // At step 0 the engine's rotation formula evaluates to init_angle + ω·0
    // = init_angle (no movement), so the stored position already equals the
    // end-of-tick position and we need (t-1) to compensate.  At every later
    // step the planet genuinely rotates during the launch tick, so the
    // correct look-ahead is t (the stored pos is 1 angular step behind).
    let predict_offset: f64 = if env.step_count == 0 { -1.0 } else { 0.0 };

    const MAX_INTERCEPT_T: i32 = 250;
    let f_at = |t: f64| -> f64 {
        let (px, py) = env.predict_target_pos(tgt, (t + predict_offset).max(0.0));
        let dx = px - src.x;
        let dy = py - src.y;
        (dx * dx + dy * dy).sqrt() - (r_offset + t * speed)
    };

    let dist_now = dist(src.x, src.y, tgt.x, tgt.y);
    let target_max_speed: f64 = if tgt.is_comet { COMET_SPEED } else { 0.5 };
    let closing = (speed - target_max_speed).max(0.5);
    let t_cap_est =
        (((dist_now - r_offset).max(0.0) / closing).ceil() as i32 + 16).clamp(8, MAX_INTERCEPT_T);

    let mut bracket_lo = 0.0;
    let mut bracket_hi = -1.0;
    let mut f_lo = f_at(0.0);
    for ti in 1..=t_cap_est {
        let t = ti as f64;
        let f = f_at(t);
        if f <= 0.0 {
            bracket_lo = t - 1.0;
            bracket_hi = t;
            f_lo = f_at(bracket_lo);
            break;
        }
    }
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
        0.0
    } else {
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

    let (tx, ty) = if bracket_hi < 0.0 {
        (tgt.x, tgt.y)
    } else {
        env.predict_target_pos(tgt, (intercept_t + predict_offset).max(0.0))
    };
    let angle = (ty - src.y).atan2(tx - src.x);
    let dirx = angle.cos();
    let diry = angle.sin();
    let spawn_x = src.x + dirx * r_offset;
    let spawn_y = src.y + diry * r_offset;
    let flight_steps = if bracket_hi < 0.0 {
        1.0
    } else {
        intercept_t.max(1.0)
    };
    let end_x = spawn_x + dirx * speed * flight_steps;
    let end_y = spawn_y + diry * speed * flight_steps;

    V3RoutePlan {
        angle,
        eta: flight_steps,
        crosses_sun: crosses_sun(spawn_x, spawn_y, end_x, end_y),
    }
}

fn fleet_speed_v3(ships: f64) -> f64 {
    let ships = ships.max(1.0);
    (1.0 + (SHIP_SPEED - 1.0) * (ships.ln() / 1000.0_f64.ln()).powf(1.5)).clamp(1.0, SHIP_SPEED)
}

fn compute_v3_threat_cache(
    env: &OrbitEnv,
    active_agents: usize,
    fleet_eta: &[Option<f64>],
) -> V3ThreatCache {
    let mut cache = V3ThreatCache::default();
    let horizon25_r2 = (25.0 * SHIP_SPEED) * (25.0 * SHIP_SPEED);
    let horizon50_r2 = (50.0 * SHIP_SPEED) * (50.0 * SHIP_SPEED);
    let frontier_r2 = 30.0_f64 * 30.0;
    let n_planets = env.planets.len();

    // Symmetric planet x planet squared-distance matrix, computed once per step.
    // All pairwise-distance threat loops (hit_25/50, reinforce_25, frontier,
    // border_adjacency) below read this instead of recomputing dx*dx+dy*dy for
    // each viewer. (a-b)^2 == (b-a)^2 bit-for-bit, so the symmetric lookup is
    // exact-parity with the original per-pair arithmetic.
    let mut dist2 = vec![0.0f64; n_planets * n_planets];
    for i in 0..n_planets {
        let pi = &env.planets[i];
        for j in (i + 1)..n_planets {
            let pj = &env.planets[j];
            let dx = pi.x - pj.x;
            let dy = pi.y - pj.y;
            let d = dx * dx + dy * dy;
            dist2[i * n_planets + j] = d;
            dist2[j * n_planets + i] = d;
        }
    }

    for viewer in 0..active_agents {
        for (fi, f) in env.fleets.iter().enumerate() {
            if f.owner < 0 || f.owner as usize >= active_agents {
                continue;
            }
            let owner = f.owner as usize;
            let mut hit_any = false;
            let mut hit_q = [false; 4];
            for (pi, p) in env.planets.iter().enumerate() {
                if p.owner != viewer as i32 {
                    continue;
                }
                if fleet_eta[fi * n_planets + pi].is_some() {
                    hit_any = true;
                    let q = quadrant_id_for_player(env.num_agents, viewer, p.init_x, p.init_y);
                    hit_q[q] = true;
                }
            }
            if hit_any {
                cache.inbound_to_player_by_owner_q[viewer][owner][V3_Q_ALL] += f.ships;
            }
            for q in 0..4 {
                if hit_q[q] {
                    cache.inbound_to_player_by_owner_q[viewer][owner][q] += f.ships;
                }
            }
        }

        for (enemy_idx, e) in env.planets.iter().enumerate() {
            if e.owner < 0 || e.owner == viewer as i32 || e.owner as usize >= active_agents {
                continue;
            }
            let owner = e.owner as usize;
            let mut hit25_any = false;
            let mut hit50_any = false;
            let mut hit25_q = [false; 4];
            let mut hit50_q = [false; 4];
            for (pi, p) in env.planets.iter().enumerate() {
                if p.owner != viewer as i32 {
                    continue;
                }
                let d2 = dist2[enemy_idx * n_planets + pi];
                let q = quadrant_id_for_player(env.num_agents, viewer, p.init_x, p.init_y);
                if d2 <= horizon25_r2 {
                    hit25_any = true;
                    hit25_q[q] = true;
                }
                if d2 <= horizon50_r2 {
                    hit50_any = true;
                    hit50_q[q] = true;
                }
            }
            if hit25_any {
                cache.planet_hit_25_by_owner_q[viewer][owner][V3_Q_ALL] += e.ships;
            }
            if hit50_any {
                cache.planet_hit_50_by_owner_q[viewer][owner][V3_Q_ALL] += e.ships;
            }
            for q in 0..4 {
                if hit25_q[q] {
                    cache.planet_hit_25_by_owner_q[viewer][owner][q] += e.ships;
                }
                if hit50_q[q] {
                    cache.planet_hit_50_by_owner_q[viewer][owner][q] += e.ships;
                }
            }
        }

        for (si, src) in env.planets.iter().enumerate() {
            if src.owner != viewer as i32 {
                continue;
            }
            let mut reinforce_any = false;
            let mut reinforce_q = [false; 4];
            for (ti, tgt) in env.planets.iter().enumerate() {
                if tgt.owner != viewer as i32 || si == ti {
                    continue;
                }
                if dist2[si * n_planets + ti] <= horizon25_r2 {
                    reinforce_any = true;
                    let q = quadrant_id_for_player(env.num_agents, viewer, tgt.init_x, tgt.init_y);
                    reinforce_q[q] = true;
                }
            }
            if reinforce_any {
                cache.reinforce_25_by_player_q[viewer][V3_Q_ALL] += src.ships;
            }
            for q in 0..4 {
                if reinforce_q[q] {
                    cache.reinforce_25_by_player_q[viewer][q] += src.ships;
                }
            }
        }

        for other in 0..active_agents {
            if viewer == other {
                continue;
            }
            for f in env.fleets.iter().filter(|f| f.owner == viewer as i32) {
                let near_to = env.planets.iter().any(|p| {
                    if p.owner != other as i32 {
                        return false;
                    }
                    let dx = f.x - p.x;
                    let dy = f.y - p.y;
                    dx * dx + dy * dy < frontier_r2
                });
                if near_to {
                    cache.pressure_between[viewer][other] += f.ships;
                }
            }

            for (pi, p) in env.planets.iter().enumerate() {
                if p.owner != other as i32 {
                    continue;
                }
                let near_viewer = env.planets.iter().enumerate().any(|(mi, m)| {
                    if m.owner != viewer as i32 {
                        return false;
                    }
                    dist2[pi * n_planets + mi] <= frontier_r2
                });
                if near_viewer {
                    cache.frontier_ships[viewer][other] += p.ships;
                }
            }

            for (ai, a) in env.planets.iter().enumerate() {
                if a.owner != viewer as i32 {
                    continue;
                }
                let near_other = env.planets.iter().enumerate().any(|(bi, b)| {
                    if b.owner != other as i32 {
                        return false;
                    }
                    dist2[ai * n_planets + bi] < frontier_r2
                });
                if near_other {
                    cache.border_adjacency[viewer][other] += 1.0;
                }
            }
        }

        for q in 0..4 {
            for (ai, a) in env.planets.iter().enumerate() {
                if a.owner != viewer as i32 {
                    continue;
                }
                if quadrant_id_for_player(env.num_agents, viewer, a.init_x, a.init_y) != q {
                    continue;
                }
                let near_enemy = env.planets.iter().enumerate().any(|(bi, b)| {
                    if b.owner < 0 || b.owner == viewer as i32 {
                        return false;
                    }
                    dist2[ai * n_planets + bi] < frontier_r2
                });
                if near_enemy {
                    cache.border_adjacency_quadrant[viewer][q] += 1.0;
                }
            }
        }
    }

    cache
}

fn inbound_ships_to_player_planets(
    env: &OrbitEnv,
    player_id: usize,
    owner_filter: Option<usize>,
    quadrant: Option<usize>,
) -> f64 {
    let mut total = 0.0;
    for (fi, f) in env.fleets.iter().enumerate() {
        if let Some(owner) = owner_filter {
            if f.owner != owner as i32 {
                continue;
            }
        } else if f.owner < 0 || f.owner == player_id as i32 {
            continue;
        }
        for (pi, p) in env
            .planets
            .iter()
            .enumerate()
            .filter(|(_, p)| p.owner == player_id as i32)
        {
            if quadrant
                .map(|q| quadrant_id_for_player(env.num_agents, player_id, p.init_x, p.init_y) != q)
                .unwrap_or(false)
            {
                continue;
            }
            if fleet_eta_to_planet(env, fi, pi).is_some() {
                total += f.ships;
                break;
            }
        }
    }
    total
}

fn hit_power_to_player(
    env: &OrbitEnv,
    player_id: usize,
    owner_filter: Option<usize>,
    horizon: f64,
    quadrant: Option<usize>,
) -> f64 {
    let mut total = inbound_ships_to_player_planets(env, player_id, owner_filter, quadrant);
    let horizon_r2 = (horizon * SHIP_SPEED) * (horizon * SHIP_SPEED);
    for e in env
        .planets
        .iter()
        .filter(|p| p.owner >= 0 && p.owner != player_id as i32)
    {
        if owner_filter.map(|o| e.owner != o as i32).unwrap_or(false) {
            continue;
        }
        for p in env.planets.iter().filter(|p| p.owner == player_id as i32) {
            if quadrant
                .map(|q| quadrant_id_for_player(env.num_agents, player_id, p.init_x, p.init_y) != q)
                .unwrap_or(false)
            {
                continue;
            }
            let dx = e.x - p.x;
            let dy = e.y - p.y;
            if dx * dx + dy * dy <= horizon_r2 {
                total += e.ships;
                break;
            }
        }
    }
    total
}

fn reinforce_power_to_player(
    env: &OrbitEnv,
    player_id: usize,
    horizon: f64,
    quadrant: Option<usize>,
) -> f64 {
    let horizon_r2 = (horizon * SHIP_SPEED) * (horizon * SHIP_SPEED);
    let mut total = 0.0;
    for src in env.planets.iter().filter(|p| p.owner == player_id as i32) {
        for tgt in env.planets.iter().filter(|p| p.owner == player_id as i32) {
            if src.id == tgt.id {
                continue;
            }
            if quadrant
                .map(|q| {
                    quadrant_id_for_player(env.num_agents, player_id, tgt.init_x, tgt.init_y) != q
                })
                .unwrap_or(false)
            {
                continue;
            }
            let dx = src.x - tgt.x;
            let dy = src.y - tgt.y;
            if dx * dx + dy * dy <= horizon_r2 {
                total += src.ships;
                break;
            }
        }
    }
    total
}

fn planet_vulnerability(env: &OrbitEnv, player_id: usize, planet_idx: usize, horizon: f64) -> f64 {
    let p = &env.planets[planet_idx];
    if p.owner != player_id as i32 {
        return 0.0;
    }
    let enemy_hit = hit_power_to_single_planet(env, player_id, planet_idx, horizon, None);
    let reinforce = reinforce_power_to_single_planet(env, player_id, planet_idx, horizon);
    enemy_hit / (p.ships + reinforce).max(1.0)
}

fn hit_power_to_single_planet(
    env: &OrbitEnv,
    player_id: usize,
    planet_idx: usize,
    horizon: f64,
    fleet_eta: Option<&[Option<f64>]>,
) -> f64 {
    let p = &env.planets[planet_idx];
    let mut total = 0.0;
    let horizon_r2 = (horizon * SHIP_SPEED) * (horizon * SHIP_SPEED);
    let n_planets = env.planets.len();
    for (fi, f) in env
        .fleets
        .iter()
        .enumerate()
        .filter(|(_, f)| f.owner >= 0 && f.owner != player_id as i32)
    {
        let eta = match fleet_eta {
            Some(t) => t[fi * n_planets + planet_idx],
            None => fleet_eta_to_planet(env, fi, planet_idx),
        };
        if eta.map(|e| e <= horizon).unwrap_or(false) {
            total += f.ships;
        }
    }
    for e in env
        .planets
        .iter()
        .filter(|e| e.owner >= 0 && e.owner != player_id as i32)
    {
        let dx = e.x - p.x;
        let dy = e.y - p.y;
        if dx * dx + dy * dy <= horizon_r2 {
            total += e.ships;
        }
    }
    total
}

fn reinforce_power_to_single_planet(
    env: &OrbitEnv,
    player_id: usize,
    planet_idx: usize,
    horizon: f64,
) -> f64 {
    let p = &env.planets[planet_idx];
    let horizon_r2 = (horizon * SHIP_SPEED) * (horizon * SHIP_SPEED);
    env.planets
        .iter()
        .filter(|src| src.owner == player_id as i32 && src.id != p.id)
        .filter(|src| {
            let dx = src.x - p.x;
            let dy = src.y - p.y;
            dx * dx + dy * dy <= horizon_r2
        })
        .map(|src| src.ships)
        .sum()
}

fn ships_near_frontier(env: &OrbitEnv, player_id: usize, opponent_id: usize) -> f64 {
    env.planets
        .iter()
        .filter(|p| p.owner == opponent_id as i32)
        .filter(|p| {
            env.planets.iter().any(|m| {
                if m.owner != player_id as i32 {
                    return false;
                }
                let dx = p.x - m.x;
                let dy = p.y - m.y;
                dx * dx + dy * dy <= 30.0_f64 * 30.0
            })
        })
        .map(|p| p.ships)
        .sum()
}

fn source_reserve(env: &OrbitEnv, player_id: usize, source_idx: usize) -> f64 {
    let p = &env.planets[source_idx];
    let latent = env
        .planets
        .iter()
        .filter(|e| e.owner >= 0 && e.owner != player_id as i32)
        .filter_map(|e| {
            let dx = e.x - p.x;
            let dy = e.y - p.y;
            let d2 = dx * dx + dy * dy;
            if d2 <= (12.0_f64 * SHIP_SPEED) * (12.0_f64 * SHIP_SPEED) {
                Some((e.ships * 0.20).min(30.0))
            } else if d2 <= (18.0_f64 * SHIP_SPEED) * (18.0_f64 * SHIP_SPEED) {
                Some((e.ships * 0.12).min(18.0))
            } else {
                None
            }
        })
        .fold(0.0_f64, f64::max);
    let base: f64 = if p.production >= 4.0 {
        12.0
    } else if p.production >= 2.0 {
        7.0
    } else {
        3.0
    };
    base.max(latent)
}

fn source_vulnerability_after_launch(
    env: &OrbitEnv,
    player_id: usize,
    source_idx: usize,
    ships_sent: f64,
) -> f64 {
    let p = &env.planets[source_idx];
    let remaining = (p.ships - ships_sent).max(0.0);
    let enemy_hit = hit_power_to_single_planet(env, player_id, source_idx, 25.0, None);
    let reinforce = reinforce_power_to_single_planet(env, player_id, source_idx, 25.0);
    enemy_hit / (remaining + reinforce).max(1.0)
}

fn second_front_risk(env: &OrbitEnv, player_id: usize, q: usize) -> f64 {
    if q == 0 {
        return 0.0;
    }
    let home_pressure = hit_power_to_player(env, player_id, None, 25.0, Some(0));
    let q_pressure = hit_power_to_player(env, player_id, None, 25.0, Some(q));
    if home_pressure > 0.0 {
        q_pressure
    } else {
        q_pressure * 0.5
    }
}

fn pressure_between(env: &OrbitEnv, from: usize, to: usize) -> f64 {
    env.fleets
        .iter()
        .filter(|f| f.owner == from as i32)
        .map(|f| {
            let mut near_to = false;
            for p in env.planets.iter().filter(|p| p.owner == to as i32) {
                let dx = f.x - p.x;
                let dy = f.y - p.y;
                if dx * dx + dy * dy < 30.0_f64 * 30.0 {
                    near_to = true;
                    break;
                }
            }
            if near_to {
                f.ships
            } else {
                0.0
            }
        })
        .sum()
}

fn border_adjacency(env: &OrbitEnv, me: usize, other: usize) -> f64 {
    let mut count = 0.0;
    for a in env.planets.iter().filter(|p| p.owner == me as i32) {
        if env.planets.iter().any(|b| {
            if b.owner != other as i32 {
                return false;
            }
            let dx = a.x - b.x;
            let dy = a.y - b.y;
            dx * dx + dy * dy < 30.0_f64 * 30.0
        }) {
            count += 1.0;
        }
    }
    count
}

fn border_adjacency_quadrant(env: &OrbitEnv, player_id: usize, q: usize) -> f64 {
    let mut count = 0.0;
    for a in env.planets.iter().filter(|p| p.owner == player_id as i32) {
        if quadrant_id_for_player(env.num_agents, player_id, a.init_x, a.init_y) != q {
            continue;
        }
        if env.planets.iter().any(|b| {
            if b.owner < 0 || b.owner == player_id as i32 {
                return false;
            }
            let dx = a.x - b.x;
            let dy = a.y - b.y;
            dx * dx + dy * dy < 30.0_f64 * 30.0
        }) {
            count += 1.0;
        }
    }
    count
}

fn avg_eta_to_quadrant(env: &OrbitEnv, player_id: usize, q: usize, from_me: bool) -> f64 {
    let mut source_count = 0usize;
    for s in &env.planets {
        if if from_me {
            s.owner == player_id as i32
        } else {
            s.owner >= 0 && s.owner != player_id as i32
        } {
            source_count += 1;
        }
    }
    if source_count == 0 {
        return 100.0;
    }
    let mut total = 0.0;
    let mut target_count = 0usize;
    for t in env
        .planets
        .iter()
        .filter(|p| quadrant_id_for_player(env.num_agents, player_id, p.init_x, p.init_y) == q)
    {
        target_count += 1;
        let mut best = 100.0_f64;
        for s in &env.planets {
            let is_source = if from_me {
                s.owner == player_id as i32
            } else {
                s.owner >= 0 && s.owner != player_id as i32
            };
            if is_source {
                best = best.min(dist(s.x, s.y, t.x, t.y) / SHIP_SPEED);
            }
        }
        total += best;
    }
    if target_count == 0 {
        100.0
    } else {
        total / target_count as f64
    }
}

fn sun_fraction_quadrant(env: &OrbitEnv, player_id: usize, q: usize) -> f64 {
    let mut blocked = 0usize;
    let mut pairs = 0usize;
    for i in 0..env.planets.len() {
        let a = &env.planets[i];
        if quadrant_id_for_player(env.num_agents, player_id, a.init_x, a.init_y) != q {
            continue;
        }
        for b in env.planets.iter().skip(i + 1) {
            if quadrant_id_for_player(env.num_agents, player_id, b.init_x, b.init_y) != q {
                continue;
            }
            pairs += 1;
            if crosses_sun(a.x, a.y, b.x, b.y) {
                blocked += 1;
            }
        }
    }
    if pairs == 0 {
        0.0
    } else {
        blocked as f64 / pairs as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_cost_lut_has_expected_size_and_entries() {
        assert_eq!(
            EXACT_COST_LUT_BYTES.len(),
            EXACT_COST_D * EXACT_COST_P * EXACT_COST_B * EXACT_COST_ENTRY_BYTES
        );
        assert_eq!(EXACT_COST_LUT_BYTES.len(), 2_800_000);
        assert_eq!(lookup_exact_cost(0, 1, 0), (0, 0));
        assert_eq!(lookup_exact_cost(12, 3, 25), (38, 1));
        assert_eq!(lookup_exact_cost(75, 5, 400), (473, 1));
        assert_eq!(lookup_exact_cost(139, 5, 999), (1115, 0));
    }

    #[test]
    fn fast_capture_cost_uses_ceil_distance_bucket() {
        let ships = 24.0;
        let prod = 3.0;
        let eta = 12.01 / SHIP_SPEED;
        let expected = lookup_exact_cost(13, 3, 25).0 as f64;
        assert_eq!(fast_capture_cost(ships, prod, 1, eta), expected);
    }

    #[test]
    fn fast_capture_cost_handles_neutral_and_closed_form_cases() {
        assert_eq!(fast_capture_cost(24.2, 5.0, -1, 80.0 / SHIP_SPEED), 26.0);

        let d = 120usize;
        let b = 1001usize;
        let p = 5usize;
        let expected = b as f64 + (p as f64 * d as f64) / SHIP_SPEED;
        assert_eq!(
            fast_capture_cost((b - 1) as f64, p as f64, 1, d as f64 / SHIP_SPEED),
            expected
        );
    }

    #[test]
    fn fast_capture_cost_matches_lut_spec_on_integer_grid_samples() {
        for &(d, p, b) in &[(12usize, 3usize, 25usize), (75, 5, 400), (139, 5, 999)] {
            let eta = d as f64 / SHIP_SPEED;
            let fast = fast_capture_cost((b.saturating_sub(1)) as f64, p as f64, 1, eta);
            let exact =
                self_consistent_capture_cost((b.saturating_sub(1)) as f64, p as f64, 1, eta);
            assert_eq!(fast, lookup_exact_cost(d, p, b).0 as f64);
            assert_eq!(fast, exact.ceil());
        }
    }
}
