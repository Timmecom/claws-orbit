use std::cmp::Ordering;

use crate::env::{
    OrbitEnv, Planet, StepCaches, BOARD_SIZE, CENTER, ROTATION_RADIUS_LIMIT, SUN_RADIUS,
};
use crate::rule_agents::{
    cmp_desc_eps, cmp_planet_canonical, dist, fleet_speed, lead_target_angle,
    point_segment_dist_sq, RuleAgent,
};

const LAUNCH_SURFACE_OFFSET: f64 = 0.1;
const TARGET_HIT_SURFACE_OFFSET: f64 = 0.0;

#[derive(Clone, Copy)]
pub(crate) struct ProducerConfig {
    pub(crate) horizon: usize,
    max_sources_per_lane: usize,
    pub(crate) max_offensive_targets: usize,
    pub(crate) max_defensive_targets: usize,
    max_waves_per_turn: usize,
    roi_threshold: f64,
    /// Optional separate ROI bar for capturing *neutral* planets. When `None`
    /// (every pre-existing variant) neutral targets use `roi_threshold` like
    /// everything else, so baselines are byte-for-byte unchanged. When `Some`,
    /// neutral expansion uses this bar while enemy/defense targets keep
    /// `roi_threshold` — letting a variant "expand cheaply, attack only when
    /// very profitable", the FFA-optimal split.
    neutral_roi_threshold: Option<f64>,
    pub(crate) min_ships_to_launch: f64,
    /// FFA anti-leader pressure. 0.0 (every pre-existing variant) weights each
    /// opponent's value-delta equally in score_candidate, so behaviour is
    /// unchanged. When > 0, opponents are weighted by their relative strength,
    /// so the planner prefers moves that deny/attack whoever is ahead and
    /// avoids moves that feed them — the canonical way to win a free-for-all.
    leader_aversion: f64,
    enable_regroup: bool,
    max_regroup_time: f64,
    regroup_pressure_delta_min: f64,
    max_regroup_sources_per_lane: usize,
    max_regroup_targets_per_source: usize,
    regroup_time_penalty_weight: f64,
    /// Warden "don't capture what you can't hold": when true, a capture is
    /// skipped if its target could be retaken immediately (post-capture holding
    /// force < `hold_guard` * the enemy pressure that can still reach it).
    /// Default false, so every pre-existing variant is byte-for-byte unaffected.
    require_holdable: bool,
    /// Holding-force safety factor used when `require_holdable` is set.
    hold_guard: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub enum ProducerVariant {
    #[default]
    Balanced,
    Blitz,
    Longview,
    Swarm,
    Fortress,
    Conservative,
    Wide,
    // --- 4p-focused additions (FFA: attacking is a negative externality) ---
    /// Sharpened Conservative: keep the turtle/banking core but relax just
    /// enough to recover the cheap neutral expansion and finishing-kills the
    /// over-passive Conservative leaves on the table.
    Vulture,
    /// Sharpened Swarm: keep the flood tempo for expansion but stop bleeding
    /// tiny fleets into contested fights that only feed the other two players.
    Landgrab,
    /// Apex: economist economy (cheap neutrals, dear attacks) + explicit
    /// anti-leader pressure. Built to dominate the 4p free-for-all.
    Apex,
    /// Adaptive: a single fast policy that picks its config at runtime from
    /// cheap state (game phase, own lead, board richness). Distils the
    /// SearchProducer teacher's switching tilts (early economy, balance
    /// mid-game, protect when ahead, gamble when behind) without any rollout.
    Adaptive,
    /// Split-ROI economist — the pure FFA policy: grab every profitable
    /// neutral (low neutral bar) but only attack enemies when it's a steal
    /// (high enemy bar). Best-of-both: Swarm economy + Conservative restraint.
    Economist,
    /// Defensive economist: same split, tilted to survive a focus-fire — more
    /// defense, longer horizon, readier regroup, larger banked reserves.
    DefensiveEconomist,
    /// Aggressive economist: same split at max tempo + short horizon — fastest
    /// possible neutral land-grab with a mid enemy bar.
    AggressiveEconomist,
    /// Warden: the FFA "don't lose a planet" doctrine. Phase-switched at runtime
    /// (see warden_config): TURTLE early/contested (defensive economist, only
    /// capture what is safely holdable, anti-leader), then STRIKE once the
    /// position is secure AND a mobile ship surplus has banked (aggressive
    /// economist, still holdable-only). Built for 4-player.
    Warden,
}

fn adapt_env_f64(key: &str, default: f64) -> f64 {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

/// Resolve the Adaptive variant's config from cheap live state. Distils the
/// SearchProducer teacher's switching tilts into a single fast policy:
///   * early game  -> aggressive economy (grab production fast),
///   * behind late -> swarm tempo (gamble to catch up),
///   * ahead  late -> conservative (protect the lead),
///   * otherwise   -> landgrab economy (cheap expansion).
/// Thresholds are env-tunable (ADAPT_EARLY, ADAPT_LEAD) for fast iteration.
pub(crate) fn adaptive_config(env: &OrbitEnv, player: usize) -> ProducerConfig {
    let n = env.num_agents.min(4);
    let mut strength = [0.0f64; 4];
    for p in &env.planets {
        if p.owner >= 0 && (p.owner as usize) < n {
            strength[p.owner as usize] += p.ships + 8.0 * p.production;
        }
    }
    for f in &env.fleets {
        if f.owner >= 0 && (f.owner as usize) < n {
            strength[f.owner as usize] += f.ships;
        }
    }
    let me = strength[player];
    let best_opp = (0..n)
        .filter(|&s| s != player)
        .map(|s| strength[s])
        .fold(0.0, f64::max);
    let rel_lead = (me - best_opp) / (me + best_opp + 1.0);
    let step = env.step_count as f64;

    let early = adapt_env_f64("ADAPT_EARLY", 40.0);
    let lead_thr = adapt_env_f64("ADAPT_LEAD", 0.05);

    let variant = if step < early {
        ProducerVariant::AggressiveEconomist
    } else if rel_lead > lead_thr {
        ProducerVariant::Conservative
    } else if rel_lead < -lead_thr {
        ProducerVariant::Swarm
    } else {
        ProducerVariant::Landgrab
    };
    ProducerConfig::for_variant_players(variant, env.num_agents)
}

/// Resolve the Warden variant's config from cheap live state — the 4-player
/// "don't lose a planet" doctrine, in two phases:
///   * TURTLE (default): defensive economist + anti-leader, capturing only what
///     is safely holdable. The point is to never get punished for losing a
///     planet you paid to take.
///   * STRIKE: once every owned planet is secure (its garrison covers the enemy
///     pressure that can reach it) AND a real mobile surplus has banked, flip to
///     aggressive-economist tempo to expand fast — still holdable-only, so the
///     land grab does not hand planets back.
/// The "moment" to strike is therefore derived, not timed: security + surplus.
/// Thresholds are env-tunable (WARDEN_SECURE, WARDEN_STRIKE, WARDEN_HOLD).
pub(crate) fn warden_config(env: &OrbitEnv, player: usize) -> ProducerConfig {
    let n = env.num_agents.min(4);
    let h = ProducerConfig::balanced(env.num_agents).horizon;
    let positions = build_positions(env, h);
    let pressure = cheap_enemy_pressure(env, player, &positions, h as f64);

    let secure_guard = adapt_env_f64("WARDEN_SECURE", 1.0);
    let mut secure = true;
    let mut surplus = 0.0;
    let mut my_prod = 0.0;
    for (i, p) in env.planets.iter().enumerate() {
        if p.owner == player as i32 {
            my_prod += p.production;
            if p.ships < pressure[i] * secure_guard {
                secure = false; // a planet is at risk — stay home and defend
            }
            surplus += (p.ships - pressure[i]).max(0.0);
        }
    }

    // The moment: secure AND enough banked mobile force to wage expansion
    // (absolute floor, scaled by our own economy so richer boards demand more).
    let strike_floor = adapt_env_f64("WARDEN_STRIKE", 25.0).max(1.0);
    let strike = secure && surplus >= strike_floor.max(my_prod * 4.0);

    let base = if strike {
        ProducerVariant::AggressiveEconomist
    } else {
        ProducerVariant::DefensiveEconomist
    };
    let mut config = ProducerConfig::for_variant_players(base, env.num_agents);
    config.require_holdable = true;
    config.hold_guard = adapt_env_f64("WARDEN_HOLD", 1.0);
    if n >= 3 {
        // Free-for-all: never feed whoever is ahead.
        config.leader_aversion = config.leader_aversion.max(0.35);
    }
    config
}

impl ProducerConfig {
    fn balanced(player_count: usize) -> Self {
        let mut config = Self {
            horizon: 18,
            max_sources_per_lane: 12,
            max_offensive_targets: 12,
            max_defensive_targets: 4,
            max_waves_per_turn: 6,
            roi_threshold: 1.5,
            neutral_roi_threshold: None,
            min_ships_to_launch: 4.0,
            leader_aversion: 0.0,
            enable_regroup: true,
            max_regroup_time: 7.0,
            regroup_pressure_delta_min: 0.25,
            max_regroup_sources_per_lane: 6,
            max_regroup_targets_per_source: 7,
            regroup_time_penalty_weight: 1e-3,
            require_holdable: false,
            hold_guard: 1.0,
        };
        if player_count >= 4 {
            config.horizon = 13;
            config.max_sources_per_lane = 6;
            config.max_defensive_targets = 2;
            config.max_regroup_time = 6.0;
            config.max_regroup_targets_per_source = 8;
        }
        config
    }

    pub(crate) fn for_variant_players(variant: ProducerVariant, player_count: usize) -> Self {
        let mut config = Self::balanced(player_count);
        match variant {
            // Adaptive and Warden resolve their config at runtime (see
            // adaptive_config / warden_config); the static form is the baseline.
            ProducerVariant::Balanced | ProducerVariant::Adaptive | ProducerVariant::Warden => {}
            ProducerVariant::Blitz => {
                config.horizon = if player_count >= 4 { 9 } else { 11 };
                config.max_sources_per_lane = if player_count >= 4 { 7 } else { 16 };
                config.max_offensive_targets = if player_count >= 4 { 10 } else { 18 };
                config.max_defensive_targets = if player_count >= 4 { 1 } else { 2 };
                config.max_waves_per_turn = 8;
                config.roi_threshold = 1.0;
                config.min_ships_to_launch = 6.0;
                config.enable_regroup = false;
            }
            ProducerVariant::Longview => {
                config.horizon = if player_count >= 4 { 17 } else { 24 };
                config.max_sources_per_lane = if player_count >= 4 { 8 } else { 14 };
                config.max_offensive_targets = if player_count >= 4 { 10 } else { 14 };
                config.max_defensive_targets = if player_count >= 4 { 3 } else { 5 };
                config.roi_threshold = 1.7;
                config.max_regroup_time = if player_count >= 4 { 7.0 } else { 9.0 };
            }
            ProducerVariant::Swarm => {
                config.horizon = if player_count >= 4 { 12 } else { 16 };
                config.max_sources_per_lane = if player_count >= 4 { 8 } else { 14 };
                config.max_offensive_targets = if player_count >= 4 { 10 } else { 14 };
                config.max_waves_per_turn = 10;
                config.roi_threshold = 0.9;
                config.min_ships_to_launch = 2.0;
                config.max_regroup_sources_per_lane = if player_count >= 4 { 5 } else { 4 };
            }
            ProducerVariant::Fortress => {
                config.horizon = if player_count >= 4 { 15 } else { 20 };
                config.max_offensive_targets = if player_count >= 4 { 7 } else { 9 };
                config.max_defensive_targets = if player_count >= 4 { 4 } else { 8 };
                config.max_waves_per_turn = 5;
                config.roi_threshold = 1.8;
                config.max_regroup_time = if player_count >= 4 { 8.0 } else { 10.0 };
                config.regroup_pressure_delta_min = 0.1;
                config.max_regroup_sources_per_lane = if player_count >= 4 { 8 } else { 10 };
                config.max_regroup_targets_per_source = if player_count >= 4 { 10 } else { 12 };
            }
            ProducerVariant::Conservative => {
                config.horizon = if player_count >= 4 { 14 } else { 18 };
                config.max_sources_per_lane = if player_count >= 4 { 5 } else { 9 };
                config.max_offensive_targets = if player_count >= 4 { 5 } else { 8 };
                config.max_defensive_targets = if player_count >= 4 { 3 } else { 5 };
                config.max_waves_per_turn = 4;
                config.roi_threshold = 2.25;
                config.min_ships_to_launch = 8.0;
                config.regroup_pressure_delta_min = 0.35;
            }
            ProducerVariant::Wide => {
                config.max_sources_per_lane = if player_count >= 4 { 10 } else { 18 };
                config.max_offensive_targets = if player_count >= 4 { 14 } else { 20 };
                config.max_defensive_targets = if player_count >= 4 { 4 } else { 6 };
                config.max_waves_per_turn = 7;
                config.roi_threshold = 1.4;
                config.max_regroup_sources_per_lane = if player_count >= 4 { 8 } else { 10 };
                config.max_regroup_targets_per_source = if player_count >= 4 { 10 } else { 10 };
            }
            ProducerVariant::Vulture => {
                config.horizon = if player_count >= 4 { 15 } else { 19 };
                config.max_sources_per_lane = if player_count >= 4 { 6 } else { 10 };
                config.max_offensive_targets = if player_count >= 4 { 8 } else { 10 };
                config.max_defensive_targets = if player_count >= 4 { 3 } else { 5 };
                config.max_waves_per_turn = 5;
                config.roi_threshold = if player_count >= 4 { 1.9 } else { 2.0 };
                config.min_ships_to_launch = 6.0;
                config.regroup_pressure_delta_min = 0.3;
            }
            ProducerVariant::Landgrab => {
                config.horizon = if player_count >= 4 { 12 } else { 16 };
                config.max_sources_per_lane = if player_count >= 4 { 9 } else { 14 };
                config.max_offensive_targets = if player_count >= 4 { 8 } else { 12 };
                config.max_defensive_targets = 3;
                config.max_waves_per_turn = 10;
                config.roi_threshold = if player_count >= 4 { 1.15 } else { 1.1 };
                config.min_ships_to_launch = 3.0;
            }
            ProducerVariant::Economist => {
                config.horizon = if player_count >= 4 { 14 } else { 18 };
                config.max_sources_per_lane = if player_count >= 4 { 8 } else { 14 };
                config.max_offensive_targets = if player_count >= 4 { 10 } else { 14 };
                config.max_defensive_targets = 3;
                config.max_waves_per_turn = 8;
                config.roi_threshold = 2.2; // high bar for enemy/defense targets
                config.neutral_roi_threshold = Some(1.0); // grab profitable neutrals
                config.min_ships_to_launch = 3.0;
            }
            ProducerVariant::DefensiveEconomist => {
                config.horizon = if player_count >= 4 { 16 } else { 20 };
                config.max_sources_per_lane = if player_count >= 4 { 7 } else { 12 };
                config.max_offensive_targets = if player_count >= 4 { 8 } else { 12 };
                config.max_defensive_targets = if player_count >= 4 { 4 } else { 6 };
                config.max_waves_per_turn = 6;
                config.roi_threshold = 2.4;
                config.neutral_roi_threshold = Some(1.05);
                config.min_ships_to_launch = 5.0;
                config.regroup_pressure_delta_min = 0.18;
                config.max_regroup_time = if player_count >= 4 { 8.0 } else { 10.0 };
            }
            ProducerVariant::Apex => {
                config.horizon = if player_count >= 4 { 14 } else { 18 };
                config.max_sources_per_lane = if player_count >= 4 { 9 } else { 14 };
                config.max_offensive_targets = if player_count >= 4 { 10 } else { 14 };
                config.max_defensive_targets = 3;
                config.max_waves_per_turn = 9;
                config.roi_threshold = 1.8; // dear enemy/defense bar
                config.neutral_roi_threshold = Some(1.0); // cheap neutral land-grab
                config.min_ships_to_launch = 3.0;
                // TUNING HOOK: APEX_LA / APEX_NROI / APEX_EROI env overrides let
                // us sweep without rebuilding; remove once the config is frozen.
                config.leader_aversion = if player_count >= 4 {
                    std::env::var("APEX_LA")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0.7)
                } else {
                    0.0
                };
                if let Some(n) = std::env::var("APEX_NROI").ok().and_then(|s| s.parse().ok()) {
                    config.neutral_roi_threshold = Some(n);
                }
                if let Some(e) = std::env::var("APEX_EROI").ok().and_then(|s| s.parse().ok()) {
                    config.roi_threshold = e;
                }
            }
            ProducerVariant::AggressiveEconomist => {
                config.horizon = if player_count >= 4 { 11 } else { 15 };
                config.max_sources_per_lane = if player_count >= 4 { 10 } else { 16 };
                config.max_offensive_targets = if player_count >= 4 { 12 } else { 16 };
                config.max_defensive_targets = 2;
                config.max_waves_per_turn = 12;
                config.roi_threshold = 1.8; // mid enemy bar
                config.neutral_roi_threshold = Some(0.85);
                config.min_ships_to_launch = 2.0;
            }
        }
        config
    }
}

#[derive(Clone)]
pub(crate) struct GarrisonStatus {
    pub(crate) owner: Vec<Vec<i32>>,
    pub(crate) ships: Vec<Vec<f64>>,
    pre_owner: Vec<Vec<i32>>,
    pre_ships: Vec<Vec<f64>>,
    arrivals: Vec<Vec<[f64; 4]>>,
}

#[derive(Clone, Debug)]
struct Candidate {
    source_idx: usize,
    target_idx: usize,
    target_short: usize,
    ships: f64,
    angle: f64,
    score: f64,
    is_defense: bool,
}

#[derive(Clone, Debug)]
struct Entry {
    source_idx: usize,
    ships: f64,
    angle: f64,
    valid: bool,
}

#[derive(Clone, Debug)]
struct PlannedLaunch {
    step: usize,
    source_id: usize,
    angle: f64,
    ships: f64,
}

#[derive(Default)]
pub struct Producer {
    variant: ProducerVariant,
    last_step: Option<usize>,
    pending: Vec<PlannedLaunch>,
}

impl Producer {
    pub fn new(variant: ProducerVariant) -> Self {
        Self {
            variant,
            last_step: None,
            pending: Vec::new(),
        }
    }
}

impl RuleAgent for Producer {
    fn act(
        &mut self,
        env: &OrbitEnv,
        player_id: i32,
        caches: &StepCaches,
    ) -> Vec<(usize, f64, f64)> {
        if player_id < 0 || player_id as usize >= env.num_agents {
            return Vec::new();
        }
        if env.step_count == 0 || self.last_step.is_some_and(|last| env.step_count < last) {
            self.reset();
        }
        self.last_step = Some(env.step_count);
        self.reconcile_pending(env);
        let player = player_id as usize;
        let config = match self.variant {
            ProducerVariant::Adaptive => adaptive_config(env, player),
            ProducerVariant::Warden => warden_config(env, player),
            _ => ProducerConfig::for_variant_players(self.variant, env.num_agents),
        };
        let h = config.horizon;
        let p_count = env.planets.len();
        if p_count == 0 || caches.mine[player].is_empty() {
            return Vec::new();
        }

        let positions = build_positions(env, h);
        let alive = vec![vec![true; p_count]; h + 1];
        let arrivals = estimate_existing_arrivals(env, player, &positions, h);
        let status = build_garrison_status(env, &alive, &arrivals, h);
        let mut entries = plan_lite_waves(env, player, caches, &config, &positions, &status);
        if config.enable_regroup {
            let mut used = vec![0.0; p_count];
            for e in &entries {
                if e.valid {
                    used[e.source_idx] += e.ships;
                }
            }
            let pressure = cheap_enemy_pressure(env, player, &positions, config.horizon as f64);
            entries.extend(plan_regroup(
                env, player, &config, &positions, &status, &pressure, &used,
            ));
        }
        disambiguate_duplicate_angles(&mut entries);
        let moves: Vec<(usize, f64, f64)> = entries
            .into_iter()
            .filter(|e| e.valid && e.ships >= 1.0)
            .map(|e| {
                (
                    env.planets[e.source_idx].id,
                    e.angle,
                    e.ships.floor().max(1.0),
                )
            })
            .collect();
        self.pending.extend(
            moves
                .iter()
                .map(|&(source_id, angle, ships)| PlannedLaunch {
                    step: env.step_count,
                    source_id,
                    angle,
                    ships,
                }),
        );
        moves
    }

    fn reset(&mut self) {
        self.last_step = None;
        self.pending.clear();
    }
}

impl Producer {
    fn reconcile_pending(&mut self, env: &OrbitEnv) {
        let step = env.step_count;
        self.pending.retain(|p| {
            if step.saturating_sub(p.step) > 2 {
                return false;
            }
            !env.fleets.iter().any(|f| {
                f.from_planet_id == p.source_id
                    && (f.angle - p.angle).abs() <= 1.0e-4
                    && (f.ships - p.ships).abs() <= 1.0e-3
            })
        });
    }
}

pub(crate) fn build_positions(env: &OrbitEnv, h: usize) -> Vec<Vec<(f64, f64)>> {
    let mut positions = vec![vec![(0.0, 0.0); env.planets.len()]; h + 1];
    for k in 0..=h {
        for (i, p) in env.planets.iter().enumerate() {
            positions[k][i] = if k == 0 {
                (p.x, p.y)
            } else {
                env.predict_target_pos(p, k as f64)
            };
        }
    }
    positions
}

pub(crate) fn estimate_existing_arrivals(
    env: &OrbitEnv,
    player: usize,
    positions: &[Vec<(f64, f64)>],
    h: usize,
) -> Vec<Vec<[f64; 4]>> {
    let p_count = env.planets.len();
    let mut arrivals = vec![vec![[0.0; 4]; h + 1]; p_count];
    let mut planet_order: Vec<usize> = (0..p_count).collect();
    planet_order.sort_by(|&a, &b| cmp_planet_canonical(env, player, a, b));
    for f in &env.fleets {
        if f.owner < 0 || f.owner as usize >= env.num_agents.min(4) {
            continue;
        }
        let speed = fleet_speed(f.ships);
        let mut fx = f.x;
        let mut fy = f.y;
        for k in 1..=h {
            let nx = fx + f.angle.cos() * speed;
            let ny = fy + f.angle.sin() * speed;
            let mut hit_idx = None;
            for &pi in &planet_order {
                let p = &env.planets[pi];
                if p.id == f.from_planet_id {
                    continue;
                }
                let (p0x, p0y) = positions[k - 1][pi];
                let (p1x, p1y) = positions[k][pi];
                if swept_pair_hit(fx, fy, nx, ny, p0x, p0y, p1x, p1y, p.radius) {
                    hit_idx = Some(pi);
                    break;
                }
            }
            if let Some(pi) = hit_idx {
                arrivals[pi][k][f.owner as usize] += f.ships;
                break;
            }
            if nx < 0.0 || nx > BOARD_SIZE || ny < 0.0 || ny > BOARD_SIZE {
                break;
            }
            if point_segment_dist_sq(CENTER, CENTER, fx, fy, nx, ny) < SUN_RADIUS * SUN_RADIUS {
                break;
            }
            fx = nx;
            fy = ny;
        }
    }
    arrivals
}

pub(crate) fn build_garrison_status(
    env: &OrbitEnv,
    alive: &[Vec<bool>],
    arrivals: &[Vec<[f64; 4]>],
    h: usize,
) -> GarrisonStatus {
    let p_count = env.planets.len();
    let mut owner = vec![vec![-1; h + 1]; p_count];
    let mut ships = vec![vec![0.0; h + 1]; p_count];
    let mut pre_owner = vec![vec![-1; h + 1]; p_count];
    let mut pre_ships = vec![vec![0.0; h + 1]; p_count];
    for (pi, p) in env.planets.iter().enumerate() {
        owner[pi][0] = p.owner;
        ships[pi][0] = p.ships;
        pre_owner[pi][0] = p.owner;
        pre_ships[pi][0] = p.ships;
        let mut cur_owner = p.owner;
        let mut cur_ships = p.ships;
        for k in 1..=h {
            if alive[k - 1][pi] && cur_owner >= 0 {
                cur_ships += p.production;
            }
            pre_owner[pi][k] = if alive[k][pi] { cur_owner } else { -1 };
            pre_ships[pi][k] = if alive[k][pi] { cur_ships } else { 0.0 };
            let (survivor_owner, survivor_ships) = per_step_survivor(arrivals[pi][k]);
            if survivor_ships > 0.0 && alive[k][pi] {
                if cur_owner == survivor_owner {
                    cur_ships += survivor_ships;
                } else {
                    cur_ships -= survivor_ships;
                    if cur_ships < 0.0 {
                        cur_owner = survivor_owner;
                        cur_ships = -cur_ships;
                    }
                }
            }
            if !alive[k][pi] {
                cur_owner = -1;
                cur_ships = 0.0;
            }
            owner[pi][k] = cur_owner;
            ships[pi][k] = cur_ships;
        }
    }
    GarrisonStatus {
        owner,
        ships,
        pre_owner,
        pre_ships,
        arrivals: arrivals.to_vec(),
    }
}

fn plan_lite_waves(
    env: &OrbitEnv,
    player: usize,
    caches: &StepCaches,
    config: &ProducerConfig,
    positions: &[Vec<(f64, f64)>],
    status: &GarrisonStatus,
) -> Vec<Entry> {
    let p_count = env.planets.len();
    let sources = candidate_indices(
        env,
        player,
        &(0..p_count)
            .map(|i| {
                env.planets[i].owner == player as i32
                    && env.planets[i].ships >= config.min_ships_to_launch
            })
            .collect::<Vec<_>>(),
        &env.planets.iter().map(|p| p.ships).collect::<Vec<_>>(),
        config.max_sources_per_lane,
    );
    if sources.is_empty() {
        return Vec::new();
    }
    let targets = build_target_shortlist(env, player, caches, config, positions, status, &sources);
    if targets.is_empty() {
        return Vec::new();
    }

    // Warden "don't capture what you can't hold": enemy reach to each planet,
    // used below to reject captures of targets that would be immediately
    // retaken. Gated by `require_holdable` so other variants pay nothing.
    let hold_pressure = if config.require_holdable {
        Some(cheap_enemy_pressure(
            env,
            player,
            positions,
            config.horizon as f64,
        ))
    } else {
        None
    };

    let mut candidates = Vec::with_capacity(sources.len() * targets.len());
    for (target_short, &target_idx) in targets.iter().enumerate() {
        let target_is_mine = env.planets[target_idx].owner == player as i32;
        for &source_idx in &sources {
            if source_idx == target_idx {
                continue;
            }
            let source_ships = env.planets[source_idx].ships;
            let ships = safe_drain(status, source_idx, source_ships, config.horizon, player)
                .floor()
                .min(source_ships)
                .max(0.0);
            if ships < 1.0 {
                continue;
            }
            let Some((angle, eta)) = intercept_angle(
                env,
                player,
                source_idx,
                target_idx,
                ships,
                positions,
                config.horizon,
            ) else {
                continue;
            };
            if eta > config.horizon as f64 {
                continue;
            }
            let k_arr = eta.ceil().clamp(1.0, config.horizon as f64) as usize;
            let floor = capture_floor(status, target_idx, k_arr, player);
            if ships < floor {
                continue;
            }
            // Holdability: the force we keep on the target right after capture
            // (arrivals minus the defenders consumed) plus a few ticks of its own
            // production must cover the enemy pressure that can still reach it,
            // or we are paying to capture a planet we will promptly lose.
            if let Some(ref pr) = hold_pressure {
                if !target_is_mine {
                    let hold_force =
                        (ships - floor + 1.0).max(0.0) + env.planets[target_idx].production * 3.0;
                    if hold_force < pr[target_idx] * config.hold_guard {
                        continue;
                    }
                }
            }
            let score = score_candidate(
                env,
                status,
                source_idx,
                target_idx,
                ships,
                eta,
                player,
                config.leader_aversion,
            );
            candidates.push(Candidate {
                source_idx,
                target_idx,
                target_short,
                ships,
                angle,
                score,
                is_defense: target_is_mine,
            });
        }
    }
    greedy_select(env, player, candidates, targets.len(), config)
}

pub(crate) fn build_target_shortlist(
    env: &OrbitEnv,
    player: usize,
    _caches: &StepCaches,
    config: &ProducerConfig,
    positions: &[Vec<(f64, f64)>],
    status: &GarrisonStatus,
    sources: &[usize],
) -> Vec<usize> {
    let p_count = env.planets.len();
    let mut attack: Vec<(usize, f64)> = (0..p_count)
        .filter(|&i| {
            let p = &env.planets[i];
            p.owner != player as i32 && !p.is_comet
        })
        .map(|i| {
            let prox = sources
                .iter()
                .map(|&s| min_future_dist(positions, s, i, config.horizon))
                .fold(f64::INFINITY, f64::min);
            (i, -prox)
        })
        .collect();
    attack.sort_by(|a, b| {
        cmp_desc_eps(a.1, b.1, 1.0e-9).then_with(|| cmp_planet_canonical(env, player, a.0, b.0))
    });
    let mut out: Vec<usize> = attack
        .into_iter()
        .take(config.max_offensive_targets.min(p_count))
        .map(|(i, _)| i)
        .collect();

    let mut defense: Vec<(usize, f64)> = (0..p_count)
        .filter(|&i| env.planets[i].owner == player as i32)
        .filter_map(|i| {
            let flip = (1..=config.horizon).find(|&k| status.owner[i][k] != player as i32);
            flip.map(|turn| {
                let urgency = env.planets[i].production * (config.horizon - turn) as f64
                    + env.planets[i].ships;
                (i, urgency)
            })
        })
        .collect();
    defense.sort_by(|a, b| {
        cmp_desc_eps(a.1, b.1, 1.0e-9).then_with(|| cmp_planet_canonical(env, player, a.0, b.0))
    });
    for (i, _) in defense
        .into_iter()
        .take(config.max_defensive_targets.min(p_count))
    {
        if !out.contains(&i) {
            out.push(i);
        }
    }
    out
}

fn greedy_select(
    env: &OrbitEnv,
    player: usize,
    candidates: Vec<Candidate>,
    target_count: usize,
    config: &ProducerConfig,
) -> Vec<Entry> {
    let p_count = env.planets.len();
    let mut target_taken = vec![false; target_count];
    let mut defended = vec![false; p_count];
    let mut used_src = vec![false; p_count];
    let mut source_budget: Vec<f64> = env.planets.iter().map(|p| p.ships).collect();
    let mut entries = Vec::new();

    for _ in 0..config.max_waves_per_turn {
        let mut best: Option<&Candidate> = None;
        for cand in &candidates {
            // Neutral expansion may use a separate (typically lower) ROI bar;
            // enemy attacks and defense always use roi_threshold. When
            // neutral_roi_threshold is None this is exactly roi_threshold, so
            // pre-existing variants are unaffected.
            let roi_bar = match config.neutral_roi_threshold {
                Some(n) if !cand.is_defense && env.planets[cand.target_idx].owner < 0 => n,
                _ => config.roi_threshold,
            };
            if !cand.score.is_finite()
                || cand.score <= roi_bar
                || target_taken[cand.target_short]
                || cand.ships > source_budget[cand.source_idx]
                || used_src[cand.target_idx]
                || defended[cand.source_idx]
            {
                continue;
            }
            if best
                .map(|b| producer_candidate_cmp(env, player, cand, b) == Ordering::Less)
                .unwrap_or(true)
            {
                best = Some(cand);
            }
        }
        let Some(cand) = best.cloned() else {
            break;
        };
        source_budget[cand.source_idx] = (source_budget[cand.source_idx] - cand.ships).max(0.0);
        target_taken[cand.target_short] = true;
        used_src[cand.source_idx] = true;
        if cand.is_defense {
            defended[cand.target_idx] = true;
        }
        entries.push(Entry {
            source_idx: cand.source_idx,
            ships: cand.ships,
            angle: cand.angle,
            valid: true,
        });
    }
    entries
}

fn plan_regroup(
    env: &OrbitEnv,
    player: usize,
    config: &ProducerConfig,
    positions: &[Vec<(f64, f64)>],
    status: &GarrisonStatus,
    pressure: &[f64],
    used: &[f64],
) -> Vec<Entry> {
    let p_count = env.planets.len();
    let leftover: Vec<f64> = env
        .planets
        .iter()
        .enumerate()
        .map(|(i, p)| (p.ships - used[i]).max(0.0))
        .collect();
    let src_mask: Vec<bool> = (0..p_count)
        .map(|i| env.planets[i].owner == player as i32 && leftover[i] >= config.min_ships_to_launch)
        .collect();
    let src_idx = candidate_indices(
        env,
        player,
        &src_mask,
        &leftover,
        config.max_regroup_sources_per_lane.min(p_count),
    );
    if src_idx.is_empty() {
        return Vec::new();
    }
    let dst_mask: Vec<bool> = env
        .planets
        .iter()
        .map(|p| p.owner == player as i32 && !p.is_comet)
        .collect();
    let dst_idx = candidate_indices(
        env,
        player,
        &dst_mask,
        pressure,
        config.max_regroup_targets_per_source.min(p_count),
    );
    let mut entries = Vec::new();
    for &src in &src_idx {
        let original = env.planets[src].ships;
        let drain = safe_drain(status, src, original, config.horizon, player);
        let committed = (original - leftover[src]).max(0.0);
        let cap = leftover[src].min((drain - committed).max(0.0)).floor();
        if cap < config.min_ships_to_launch {
            continue;
        }
        let mut best: Option<(usize, f64, f64, f64)> = None;
        for &dst in &dst_idx {
            if src == dst {
                continue;
            }
            let gap = pressure[dst] - pressure[src];
            if gap <= config.regroup_pressure_delta_min {
                continue;
            }
            let Some((angle, eta)) =
                intercept_angle(env, player, src, dst, cap, positions, config.horizon)
            else {
                continue;
            };
            if eta > config.max_regroup_time {
                continue;
            }
            let k = eta.ceil().clamp(0.0, config.horizon as f64) as usize;
            if status.owner[dst][k] != player as i32 {
                continue;
            }
            let score = gap - config.regroup_time_penalty_weight * eta;
            if best
                .map(|(bdst, bs, _, _)| {
                    cmp_desc_eps(score, bs, 1.0e-9)
                        .then_with(|| cmp_planet_canonical(env, player, dst, bdst))
                        == Ordering::Less
                })
                .unwrap_or(true)
            {
                best = Some((dst, score, angle, eta));
            }
        }
        if let Some((_, _, angle, _)) = best {
            entries.push(Entry {
                source_idx: src,
                ships: cap,
                angle,
                valid: true,
            });
        }
    }
    entries
}

pub(crate) fn candidate_indices(
    env: &OrbitEnv,
    player: usize,
    mask: &[bool],
    values: &[f64],
    cap: usize,
) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..env.planets.len()).filter(|&i| mask[i]).collect();
    idx.sort_by(|&a, &b| {
        cmp_desc_eps(values[a], values[b], 1.0e-9)
            .then_with(|| cmp_planet_canonical(env, player, a, b))
    });
    idx.truncate(cap.max(1).min(env.planets.len()));
    idx
}

fn producer_candidate_cmp(env: &OrbitEnv, player: usize, a: &Candidate, b: &Candidate) -> Ordering {
    cmp_desc_eps(a.score, b.score, 1.0e-9)
        .then_with(|| cmp_planet_canonical(env, player, a.target_idx, b.target_idx))
        .then_with(|| cmp_planet_canonical(env, player, a.source_idx, b.source_idx))
        .then_with(|| cmp_desc_eps(a.ships, b.ships, 1.0e-9))
}

fn score_candidate(
    env: &OrbitEnv,
    status: &GarrisonStatus,
    source_idx: usize,
    target_idx: usize,
    ships: f64,
    eta: f64,
    player: usize,
    leader_aversion: f64,
) -> f64 {
    let player_count = env.num_agents.min(4);
    let base_source = flow_terms_planet(env, status, source_idx);
    let base_target = if target_idx == source_idx {
        ([0.0; 4], [0.0; 4])
    } else {
        flow_terms_planet(env, status, target_idx)
    };
    let mut hyp = status.clone();
    hyp.ships[source_idx][0] = (hyp.ships[source_idx][0] - ships).max(0.0);
    let k = eta.ceil() as usize;
    if k > 0 && k < hyp.arrivals[target_idx].len() {
        hyp.arrivals[target_idx][k][player] += ships;
    }
    rerun_planet(env, &mut hyp, source_idx);
    if target_idx != source_idx {
        rerun_planet(env, &mut hyp, target_idx);
    }
    let hyp_source = flow_terms_planet(env, &hyp, source_idx);
    let hyp_target = if target_idx == source_idx {
        ([0.0; 4], [0.0; 4])
    } else {
        flow_terms_planet(env, &hyp, target_idx)
    };
    let mut net_delta = [0.0; 4];
    for a in 0..player_count {
        let prod_delta = hyp_source.0[a] + hyp_target.0[a] - base_source.0[a] - base_target.0[a];
        let combat_delta = hyp_source.1[a] + hyp_target.1[a] - base_source.1[a] - base_target.1[a];
        net_delta[a] = prod_delta - combat_delta;
    }
    let me = net_delta[player];
    let opp: f64 = if leader_aversion > 0.0 {
        // Weight each opponent's delta by their relative strength so denying /
        // attacking the leader counts more and feeding them is penalised more.
        let mut strength = [0.0f64; 4];
        for p in &env.planets {
            if p.owner >= 0 && (p.owner as usize) < 4 {
                strength[p.owner as usize] += p.ships + 4.0 * p.production;
            }
        }
        let n_opp = (player_count - 1).max(1) as f64;
        let mean_opp: f64 = (0..player_count)
            .filter(|&a| a != player)
            .map(|a| strength[a])
            .sum::<f64>()
            / n_opp;
        (0..player_count)
            .filter(|&a| a != player)
            .map(|a| {
                let w = if mean_opp > 0.0 {
                    1.0 + leader_aversion * (strength[a] / mean_opp - 1.0)
                } else {
                    1.0
                };
                w * net_delta[a]
            })
            .sum()
    } else {
        (0..player_count)
            .filter(|&a| a != player)
            .map(|a| net_delta[a])
            .sum()
    };
    me - opp
}

fn rerun_planet(env: &OrbitEnv, status: &mut GarrisonStatus, pi: usize) {
    let h = status.owner[pi].len() - 1;
    let p = &env.planets[pi];
    let mut cur_owner = status.owner[pi][0];
    let mut cur_ships = status.ships[pi][0];
    status.pre_owner[pi][0] = cur_owner;
    status.pre_ships[pi][0] = cur_ships;
    for k in 1..=h {
        if cur_owner >= 0 {
            cur_ships += p.production;
        }
        status.pre_owner[pi][k] = cur_owner;
        status.pre_ships[pi][k] = cur_ships;
        let (survivor_owner, survivor_ships) = per_step_survivor(status.arrivals[pi][k]);
        if survivor_ships > 0.0 {
            if cur_owner == survivor_owner {
                cur_ships += survivor_ships;
            } else {
                cur_ships -= survivor_ships;
                if cur_ships < 0.0 {
                    cur_owner = survivor_owner;
                    cur_ships = -cur_ships;
                }
            }
        }
        status.owner[pi][k] = cur_owner;
        status.ships[pi][k] = cur_ships;
    }
}

fn flow_terms_planet(env: &OrbitEnv, status: &GarrisonStatus, pi: usize) -> ([f64; 4], [f64; 4]) {
    let h = status.owner[pi].len() - 1;
    let prod = env.planets[pi].production;
    let mut produced = [0.0; 4];
    let mut combat_lost = [0.0; 4];
    for k in 1..=h {
        let producing_owner = status.owner[pi][k - 1];
        if producing_owner >= 0 && (producing_owner as usize) < 4 {
            produced[producing_owner as usize] += prod;
        }
        let arrivals = status.arrivals[pi][k];
        let (survivor_owner, survivor_ships) = per_step_survivor(arrivals);
        if survivor_ships <= 0.0 {
            for a in 0..4 {
                combat_lost[a] += arrivals[a];
            }
            continue;
        }
        for a in 0..4 {
            let survived = if a as i32 == survivor_owner {
                survivor_ships
            } else {
                0.0
            };
            combat_lost[a] += (arrivals[a] - survived).max(0.0);
        }
        let prior_owner = status.pre_owner[pi][k];
        let prior_ships = status.pre_ships[pi][k];
        if survivor_owner >= 0 && survivor_owner != prior_owner {
            let loss = prior_ships.min(survivor_ships);
            if survivor_owner >= 0 && (survivor_owner as usize) < 4 {
                combat_lost[survivor_owner as usize] += loss;
            }
            if prior_owner >= 0 && (prior_owner as usize) < 4 {
                combat_lost[prior_owner as usize] += loss;
            }
        }
    }
    (produced, combat_lost)
}

pub(crate) fn safe_drain(
    status: &GarrisonStatus,
    source_idx: usize,
    source_ships: f64,
    horizon: usize,
    player: usize,
) -> f64 {
    let h = horizon.min(status.ships[source_idx].len().saturating_sub(1));
    let mut min_slack = f64::INFINITY;
    for k in 1..=h {
        if status.owner[source_idx][k] == player as i32 && status.ships[source_idx][k] > 0.0 {
            min_slack = min_slack.min(status.ships[source_idx][k]);
        }
    }
    min_slack.min(source_ships).max(0.0)
}

pub(crate) fn capture_floor(
    status: &GarrisonStatus,
    target_idx: usize,
    k: usize,
    player: usize,
) -> f64 {
    if status.owner[target_idx][k] == player as i32 {
        1.0
    } else {
        (status.ships[target_idx][k] + 1.0).max(1.0).ceil()
    }
}

pub(crate) fn cheap_enemy_pressure(
    env: &OrbitEnv,
    player: usize,
    positions: &[Vec<(f64, f64)>],
    horizon: f64,
) -> Vec<f64> {
    let p_count = env.planets.len();
    let mut pressure = vec![0.0; p_count];
    for src in 0..p_count {
        let p = &env.planets[src];
        if p.owner < 0 || p.owner == player as i32 {
            continue;
        }
        let speed = fleet_speed(p.ships.max(1.0));
        let reach = (speed * horizon).max(1e-6);
        for (tgt, value) in pressure.iter_mut().enumerate() {
            if src == tgt {
                continue;
            }
            let d = min_future_dist(positions, src, tgt, 0);
            let decay = (1.0 - d / reach).max(0.0);
            *value += p.ships * decay;
        }
    }
    pressure
}

fn min_future_dist(positions: &[Vec<(f64, f64)>], a: usize, b: usize, h: usize) -> f64 {
    let max_k = h.min(positions.len().saturating_sub(1));
    (0..=max_k)
        .map(|k| {
            let (ax, ay) = positions[k][a];
            let (bx, by) = positions[k][b];
            dist(ax, ay, bx, by)
        })
        .fold(f64::INFINITY, f64::min)
}

pub(crate) fn intercept_angle(
    env: &OrbitEnv,
    player: usize,
    source_idx: usize,
    target_idx: usize,
    ships: f64,
    positions: &[Vec<(f64, f64)>],
    horizon: usize,
) -> Option<(f64, f64)> {
    let (angle, eta_guess) = lead_target_angle(env, source_idx, target_idx, ships);
    let speed = fleet_speed(ships);
    let src = &env.planets[source_idx];
    let sx = src.x + angle.cos() * (src.radius + LAUNCH_SURFACE_OFFSET);
    let sy = src.y + angle.sin() * (src.radius + LAUNCH_SURFACE_OFFSET);
    let eta_cap = eta_guess.ceil().max(1.0).min(horizon as f64) as usize;
    let mut planet_order: Vec<usize> = (0..env.planets.len()).collect();
    planet_order.sort_by(|&a, &b| cmp_planet_canonical(env, player, a, b));
    let mut fx = sx;
    let mut fy = sy;
    for k in 1..=eta_cap.max(1) {
        let nx = fx + angle.cos() * speed;
        let ny = fy + angle.sin() * speed;
        let mut hit = None;
        for &pi in &planet_order {
            let p = &env.planets[pi];
            if pi == source_idx {
                continue;
            }
            let (p0x, p0y) = positions[k - 1][pi];
            let (p1x, p1y) = positions[k][pi];
            if swept_pair_hit(
                fx,
                fy,
                nx,
                ny,
                p0x,
                p0y,
                p1x,
                p1y,
                p.radius + TARGET_HIT_SURFACE_OFFSET,
            ) {
                hit = Some(pi);
                break;
            }
        }
        if let Some(pi) = hit {
            return if pi == target_idx {
                Some((angle, k as f64))
            } else {
                None
            };
        }
        if nx < 0.0 || nx > BOARD_SIZE || ny < 0.0 || ny > BOARD_SIZE {
            return None;
        }
        if point_segment_dist_sq(CENTER, CENTER, fx, fy, nx, ny) < SUN_RADIUS * SUN_RADIUS {
            return None;
        }
        fx = nx;
        fy = ny;
    }
    Some((angle, eta_guess.max(1.0)))
}

fn per_step_survivor(arrivals: [f64; 4]) -> (i32, f64) {
    let mut top_owner = -1;
    let mut top = 0.0;
    let mut second = 0.0;
    for (owner, ships) in arrivals.into_iter().enumerate() {
        if ships > top {
            second = top;
            top = ships;
            top_owner = owner as i32;
        } else if ships > second {
            second = ships;
        }
    }
    if top <= 0.0 || (top - second).abs() < f64::EPSILON {
        (-1, 0.0)
    } else {
        (top_owner, top - second)
    }
}

fn disambiguate_duplicate_angles(entries: &mut [Entry]) {
    for i in 0..entries.len() {
        if !entries[i].valid {
            continue;
        }
        let mut dup_count = 0usize;
        for j in 0..i {
            if entries[j].valid
                && entries[j].source_idx == entries[i].source_idx
                && entries[j].ships == entries[i].ships
                && entries[j].angle == entries[i].angle
            {
                dup_count += 1;
            }
        }
        if dup_count > 0 {
            entries[i].angle += dup_count as f64 * 1.0e-5;
        }
    }
}

fn swept_pair_hit(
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

#[allow(dead_code)]
fn is_rotating(p: &Planet) -> bool {
    if p.is_comet {
        return false;
    }
    let dx = p.init_x - CENTER;
    let dy = p.init_y - CENTER;
    let r = (dx * dx + dy * dy).sqrt();
    r + p.radius < ROTATION_RADIUS_LIMIT
}
