use crate::env::{
    OrbitEnv, Planet, StepCaches, ACTION_DIM, BOARD_SIZE, CENTER, EPISODE_STEPS, SUN_RADIUS,
};
use crate::env_v3::{BoardSpec, V3StepCaches};
use crate::rule_agents::{fleet_speed, lead_target_angle, point_segment_dist_sq};
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::OnceLock;

const QUIET_HORIZONS: [usize; 4] = [3, 8, 21, 55];
const FLEET_HORIZON: usize = 60;
const INITIATIVE_HORIZON: usize = 24;
const FRONTIER_RADIUS: f64 = 30.0;
const TOPK: usize = 5;

/// Calibrated heuristic win-probability profile, bundled at compile time. This
/// is the same `advanced_eval_weights_es.json` the packager ships as
/// `heuristic_profile.json`; copy a freshly-tuned profile over
/// `src/advanced_eval_weights_es.json` and rebuild to update it. The top-level
/// `intercept`/`weights` are the *raw-feature-space* logistic coefficients
/// (the `standardized` block is the equivalent z-scored form), so they apply
/// directly to the raw `EvalTerm.value`s with no runtime standardization.
const DEFAULT_WEIGHT_PROFILE_JSON: &str = include_str!("advanced_eval_weights_es.json");

#[derive(Clone, Debug, Deserialize)]
struct EvalWeightProfile {
    intercept: f64,
    weights: HashMap<String, f64>,
}

static DEFAULT_WEIGHT_PROFILE: OnceLock<Option<EvalWeightProfile>> = OnceLock::new();

fn default_weight_profile() -> Option<&'static EvalWeightProfile> {
    DEFAULT_WEIGHT_PROFILE
        .get_or_init(|| serde_json::from_str(DEFAULT_WEIGHT_PROFILE_JSON).ok())
        .as_ref()
}

/// Apply the calibrated profile over an eval breakdown's raw feature terms:
/// `sigmoid(intercept + Σ wᵢ·valueᵢ)`. Returns `None` only when the bundled
/// profile failed to parse (callers fall back to the built-in `value_01`).
fn opening_boosted_term(name: &str) -> bool {
    matches!(
        name,
        "economy.production_margin_vs_best"
            | "initiative.topk_expansion"
            | "initiative.best_expansion"
            | "initiative.safe_drain"
            | "map.frontier_density"
    )
}

pub(crate) fn calibrated_value_01_with_opening(
    breakdown: &EvalBreakdown,
    opening_active: bool,
    opening_factor: f64,
) -> Option<f64> {
    let profile = default_weight_profile()?;
    let mut raw = profile.intercept;
    for term in &breakdown.terms {
        if let Some(weight) = profile.weights.get(term.name) {
            let mut w = *weight;
            if opening_active && opening_boosted_term(term.name) {
                w *= opening_factor;
            }
            raw += w * term.value;
        }
    }
    Some(sigmoid(raw))
}

fn calibrated_value_01(breakdown: &EvalBreakdown) -> Option<f64> {
    calibrated_value_01_with_opening(breakdown, false, 1.0)
}

#[derive(Clone, Debug)]
pub struct EvalTerm {
    pub name: &'static str,
    pub value: f64,
    pub weight: f64,
    pub contribution: f64,
}

#[derive(Clone, Debug)]
pub struct HorizonLog {
    pub horizon: usize,
    pub value_01: f64,
    pub ship_margin: f64,
    pub prod_margin: f64,
    pub planet_margin: f64,
    pub terminal: bool,
}

#[derive(Clone, Debug)]
pub struct EvalBreakdown {
    pub player: usize,
    pub value_01: f64,
    pub raw_score: f64,
    pub confidence: f64,
    pub terms: Vec<EvalTerm>,
    pub quiet: Vec<HorizonLog>,
    pub omitted: Vec<&'static str>,
}

#[derive(Clone, Copy, Debug)]
pub struct AdvancedEvalConfig {
    pub temperature: f64,
    pub no_op_horizons: [usize; 4],
    pub fleet_horizon: usize,
    pub initiative_horizon: usize,
}

impl Default for AdvancedEvalConfig {
    fn default() -> Self {
        Self {
            temperature: 0.72,
            no_op_horizons: QUIET_HORIZONS,
            fleet_horizon: FLEET_HORIZON,
            initiative_horizon: INITIATIVE_HORIZON,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct StaticSummary {
    ships: [f64; 4],
    planet_ships: [f64; 4],
    fleet_ships: [f64; 4],
    prod: [f64; 4],
    planets: [f64; 4],
    fleets: [f64; 4],
    drizzle: [f64; 4],
    total_ships: f64,
    total_prod: f64,
    total_planets: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct ProjectionSummary {
    prod_gain: [f64; 4],
    prod_loss: [f64; 4],
    ship_kills: [f64; 4],
    ship_losses: [f64; 4],
    overkill: [f64; 4],
    underkill: [f64; 4],
    miss_waste: [f64; 4],
    sun_waste: [f64; 4],
    confirmed_attack: [f64; 4],
    confirmed_reinforce: [f64; 4],
    enemy_inbound_to_owned: [f64; 4],
    friendly_inbound_to_owned: [f64; 4],
    flips_gain: [f64; 4],
    flips_loss: [f64; 4],
    earliest_loss: [usize; 4],
    events: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct InitiativeSummary {
    best_attack: f64,
    topk_attack: f64,
    best_expansion: f64,
    topk_expansion: f64,
    best_defense: f64,
    best_regroup: f64,
    safe_drain: f64,
    multi_threat: f64,
    eta_advantage: f64,
    counterplay: f64,
    overloaded_defense: f64,
    fork_value: f64,
    sun_tax: f64,
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn ratio_margin(mine: f64, opp: f64, total: f64) -> f64 {
    ((mine - opp) / (1.0 + total)).clamp(-1.0, 1.0)
}

#[inline]
fn safe_ln1p_norm(v: f64, scale: f64) -> f64 {
    ((1.0 + v.max(0.0)).ln() / scale.max(1.0).ln()).clamp(0.0, 1.0)
}

#[inline]
fn dist2(ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let dx = ax - bx;
    let dy = ay - by;
    dx * dx + dy * dy
}

#[inline]
fn dist(ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    dist2(ax, ay, bx, by).sqrt()
}

#[inline]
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
    let b = 2.0 * (d0x * dvx + d0y * dvy);
    let c = d0x * d0x + d0y * d0y - r * r;
    if a < 1e-12 {
        return c <= 0.0;
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return false;
    }
    let sq = disc.sqrt();
    let t1 = (-b - sq) / (2.0 * a);
    let t2 = (-b + sq) / (2.0 * a);
    t2 >= 0.0 && t1 <= 1.0
}

fn static_summary(env: &OrbitEnv) -> StaticSummary {
    let mut s = StaticSummary::default();
    let n = env.num_agents.min(4);
    for p in &env.planets {
        s.total_prod += p.production;
        s.total_planets += 1.0;
        if p.owner >= 0 && (p.owner as usize) < n {
            let o = p.owner as usize;
            s.ships[o] += p.ships;
            s.planet_ships[o] += p.ships;
            s.prod[o] += p.production;
            s.planets[o] += 1.0;
        }
    }
    for f in &env.fleets {
        if f.owner >= 0 && (f.owner as usize) < n {
            let o = f.owner as usize;
            s.ships[o] += f.ships;
            s.fleet_ships[o] += f.ships;
            s.fleets[o] += 1.0;
            let ships = f.ships.max(1.0);
            s.drizzle[o] += (1.0 - ((ships.ln() / 1000.0_f64.ln()).clamp(0.0, 1.0))).max(0.0);
        }
    }
    s.total_ships = s.ships[..n].iter().sum::<f64>().max(1.0);
    s
}

fn strongest_other(values: &[f64; 4], player: usize, n: usize) -> f64 {
    let mut best = 0.0;
    for i in 0..n {
        if i != player && values[i] > best {
            best = values[i];
        }
    }
    best
}

fn soft_other(values: &[f64; 4], player: usize, n: usize, total: f64) -> f64 {
    let scale = 8.0 / (1.0 + total);
    let mut wsum = 0.0;
    let mut acc = 0.0;
    for i in 0..n {
        if i == player {
            continue;
        }
        let w = (scale * values[i]).exp();
        wsum += w;
        acc += w * values[i];
    }
    if wsum > 0.0 {
        acc / wsum
    } else {
        0.0
    }
}

fn static_value_01(env: &OrbitEnv, player: usize) -> (f64, f64, f64, bool) {
    if player >= env.num_agents {
        return (0.0, 0.0, 0.0, env.done);
    }
    if env.done {
        let winner = env.unique_score_winner();
        return (
            if winner == Some(player) { 1.0 } else { 0.0 },
            0.0,
            0.0,
            true,
        );
    }
    let n = env.num_agents.min(4);
    let s = static_summary(env);
    let opp_s = strongest_other(&s.ships, player, n);
    let opp_p = strongest_other(&s.prod, player, n);
    let opp_pl = strongest_other(&s.planets, player, n);
    let ship_margin = ratio_margin(s.ships[player], opp_s, s.total_ships);
    let prod_margin = ratio_margin(s.prod[player], opp_p, s.total_prod.max(1.0));
    let planet_margin = ratio_margin(s.planets[player], opp_pl, s.total_planets.max(1.0));
    let raw = 2.2 * ship_margin + 3.0 * prod_margin + 0.8 * planet_margin;
    (sigmoid(raw), ship_margin, prod_margin, false)
}

fn positions(env: &OrbitEnv, h: usize) -> Vec<Vec<(f64, f64)>> {
    let mut out = vec![vec![(0.0, 0.0); env.planets.len()]; h + 1];
    for k in 0..=h {
        for (i, p) in env.planets.iter().enumerate() {
            out[k][i] = if k == 0 {
                (p.x, p.y)
            } else if p.is_comet {
                (p.x, p.y)
            } else {
                env.predict_target_pos(p, k as f64)
            };
        }
    }
    out
}

fn per_step_survivor(arrivals: [f64; 4]) -> (i32, f64, f64) {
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
        (-1, 0.0, top)
    } else {
        (top_owner, top - second, second)
    }
}

fn resolve_fleets(env: &OrbitEnv, horizon: usize) -> ProjectionSummary {
    let n = env.num_agents.min(4);
    let p_count = env.planets.len();
    let pos = positions(env, horizon);
    let mut arrivals = vec![vec![[0.0; 4]; horizon + 1]; p_count];
    let mut out = ProjectionSummary {
        earliest_loss: [usize::MAX; 4],
        ..Default::default()
    };
    let mut order: Vec<usize> = (0..p_count).collect();
    order.sort_by_key(|&i| env.planets[i].id);

    for f in &env.fleets {
        if f.owner < 0 || (f.owner as usize) >= n {
            continue;
        }
        let owner = f.owner as usize;
        let speed = fleet_speed(f.ships);
        let mut fx = f.x;
        let mut fy = f.y;
        let mut resolved = false;
        for k in 1..=horizon {
            let nx = fx + f.angle.cos() * speed;
            let ny = fy + f.angle.sin() * speed;
            for &pi in &order {
                let p = &env.planets[pi];
                if p.id == f.from_planet_id {
                    continue;
                }
                let (p0x, p0y) = pos[k - 1][pi];
                let (p1x, p1y) = pos[k][pi];
                if swept_pair_hit(fx, fy, nx, ny, p0x, p0y, p1x, p1y, p.radius) {
                    arrivals[pi][k][owner] += f.ships;
                    let planet_owner = env.planets[pi].owner;
                    if planet_owner == f.owner {
                        out.confirmed_reinforce[owner] += f.ships;
                        out.friendly_inbound_to_owned[owner] += f.ships;
                    } else {
                        out.confirmed_attack[owner] += f.ships;
                        if planet_owner >= 0 && (planet_owner as usize) < n {
                            out.enemy_inbound_to_owned[planet_owner as usize] += f.ships;
                        }
                    }
                    resolved = true;
                    break;
                }
            }
            if resolved {
                break;
            }
            if nx < 0.0 || nx > BOARD_SIZE || ny < 0.0 || ny > BOARD_SIZE {
                out.miss_waste[owner] += f.ships;
                break;
            }
            if point_segment_dist_sq(CENTER, CENTER, fx, fy, nx, ny) < SUN_RADIUS * SUN_RADIUS {
                out.sun_waste[owner] += f.ships;
                break;
            }
            fx = nx;
            fy = ny;
            if k == horizon {
                out.miss_waste[owner] += 0.15 * f.ships;
            }
        }
    }

    for pi in 0..p_count {
        let p = &env.planets[pi];
        let mut owner = p.owner;
        let mut ships = p.ships;
        for k in 1..=horizon {
            if owner >= 0 {
                ships += p.production;
            }
            let prior_owner = owner;
            let prior_ships = ships;
            let incoming = arrivals[pi][k];
            let incoming_total: f64 = incoming.iter().sum();
            if incoming_total <= 0.0 {
                continue;
            }
            out.events += 1;
            let (survivor_owner, survivor_ships, second) = per_step_survivor(incoming);
            for a in 0..n {
                let survived = if survivor_owner == a as i32 {
                    survivor_ships
                } else {
                    0.0
                };
                out.ship_losses[a] += (incoming[a] - survived).max(0.0);
                for b in 0..n {
                    if b != a {
                        out.ship_kills[a] += incoming[b].min(incoming[a].max(survived));
                    }
                }
            }
            if survivor_ships <= 0.0 {
                continue;
            }
            if owner == survivor_owner {
                ships += survivor_ships;
                out.overkill[survivor_owner as usize] += second.max(0.0);
            } else {
                let before_owner = owner;
                ships -= survivor_ships;
                if ships < 0.0 {
                    owner = survivor_owner;
                    ships = -ships;
                    if owner >= 0 && (owner as usize) < n {
                        out.flips_gain[owner as usize] += 1.0;
                        if before_owner >= 0 && (before_owner as usize) < n {
                            out.prod_gain[owner as usize] += p.production;
                            out.prod_loss[before_owner as usize] += p.production;
                            out.flips_loss[before_owner as usize] += 1.0;
                            out.earliest_loss[before_owner as usize] =
                                out.earliest_loss[before_owner as usize].min(k);
                        }
                    }
                } else if survivor_owner >= 0 && (survivor_owner as usize) < n {
                    out.underkill[survivor_owner as usize] += ships.max(0.0);
                }
                if before_owner >= 0 && (before_owner as usize) < n {
                    out.ship_losses[before_owner as usize] += prior_ships.min(survivor_ships);
                }
            }
            let _ = prior_owner;
        }
    }
    out
}

fn quiet_curve(env: &OrbitEnv, config: AdvancedEvalConfig, player: usize) -> Vec<HorizonLog> {
    let mut logs = Vec::with_capacity(config.no_op_horizons.len());
    for &h in &config.no_op_horizons {
        let mut clone = env.clone();
        let mut empty = [[0.0_f64; ACTION_DIM]; 4];
        for p in 0..clone.num_agents.min(4) {
            for slot in 0..(ACTION_DIM / 3) {
                empty[p][slot * 3] = -1.0;
            }
        }
        for _ in 0..h {
            if clone.done {
                break;
            }
            let refs: Vec<&[f64]> = (0..clone.num_agents).map(|p| &empty[p][..]).collect();
            clone.step(&refs);
        }
        let (value_01, ship_margin, prod_margin, terminal) = static_value_01(&clone, player);
        let st = static_summary(&clone);
        let opp_pl = strongest_other(&st.planets, player, clone.num_agents.min(4));
        let planet_margin = ratio_margin(st.planets[player], opp_pl, st.total_planets.max(1.0));
        logs.push(HorizonLog {
            horizon: h,
            value_01,
            ship_margin,
            prod_margin,
            planet_margin,
            terminal,
        });
    }
    logs
}

fn quiet_curves_all(env: &OrbitEnv, config: AdvancedEvalConfig) -> Vec<Vec<HorizonLog>> {
    let n = env.num_agents.min(4);
    let mut logs: Vec<Vec<HorizonLog>> = (0..n)
        .map(|_| Vec::with_capacity(config.no_op_horizons.len()))
        .collect();
    for &h in &config.no_op_horizons {
        let mut clone = env.clone();
        let mut empty = [[0.0_f64; ACTION_DIM]; 4];
        for p in 0..clone.num_agents.min(4) {
            for slot in 0..(ACTION_DIM / 3) {
                empty[p][slot * 3] = -1.0;
            }
        }
        for _ in 0..h {
            if clone.done {
                break;
            }
            let refs: Vec<&[f64]> = (0..clone.num_agents).map(|p| &empty[p][..]).collect();
            clone.step(&refs);
        }
        let st = static_summary(&clone);
        for player in 0..n {
            let (value_01, ship_margin, prod_margin, terminal) = static_value_01(&clone, player);
            let opp_pl = strongest_other(&st.planets, player, n);
            let planet_margin = ratio_margin(st.planets[player], opp_pl, st.total_planets.max(1.0));
            logs[player].push(HorizonLog {
                horizon: h,
                value_01,
                ship_margin,
                prod_margin,
                planet_margin,
                terminal,
            });
        }
    }
    logs
}

fn nearest_eta(env: &OrbitEnv, src: usize, tgt: usize, ships: f64) -> Option<f64> {
    if src == tgt || ships < 1.0 {
        return None;
    }
    let (_angle, eta) = lead_target_angle(env, src, tgt, ships);
    if !eta.is_finite() || eta <= 0.0 {
        return None;
    }
    let a = &env.planets[src];
    let b = &env.planets[tgt];
    if point_segment_dist_sq(CENTER, CENTER, a.x, a.y, b.x, b.y) < SUN_RADIUS * SUN_RADIUS {
        return Some(eta * 1.4 + 6.0);
    }
    Some(eta)
}

fn planet_value(p: &Planet, phase: f64) -> f64 {
    let future = (1.0 - phase).clamp(0.0, 1.0) * 45.0 + 8.0;
    p.production * future + p.ships * 0.35 + if p.is_comet { 12.0 } else { 0.0 }
}

fn initiative_for_player(
    env: &OrbitEnv,
    player: usize,
    caches: &StepCaches,
    projection: &ProjectionSummary,
    horizon: usize,
) -> InitiativeSummary {
    let n = env.num_agents.min(4);
    let phase = (env.step_count as f64 / EPISODE_STEPS as f64).clamp(0.0, 1.0);
    let mine = &caches.mine[player];
    let enemy = &caches.enemy[player];
    let mut attacks = Vec::new();
    let mut expansions = Vec::new();
    let mut defenses = Vec::new();
    let mut regroups = Vec::new();
    let mut fork_value = 0.0;
    let mut sun_tax = 0.0;
    let mut safe_drain_total = 0.0;
    let mut overloaded = 0.0;
    let mut eta_adv_sum = 0.0;
    let mut eta_adv_count = 0.0;

    for &src_idx in mine {
        let src = &env.planets[src_idx];
        if src.ships < 1.0 {
            continue;
        }
        let local_enemy_pressure = env
            .planets
            .iter()
            .filter(|p| p.owner >= 0 && p.owner != player as i32)
            .map(|p| {
                let d = dist(src.x, src.y, p.x, p.y).max(1.0);
                p.ships / d
            })
            .sum::<f64>();
        let reserve = (src.production * 3.0 + local_enemy_pressure * 2.0).clamp(1.0, 35.0);
        let safe_drain = (src.ships - reserve).max(0.0);
        safe_drain_total += safe_drain;

        let mut fork_targets = 0usize;
        for &tgt_idx in enemy {
            if src_idx == tgt_idx {
                continue;
            }
            let tgt = &env.planets[tgt_idx];
            let target_value = planet_value(tgt, phase);
            let capture_floor = if tgt.owner == player as i32 {
                1.0
            } else {
                tgt.ships + tgt.production * 3.0 + 1.0
            };
            let send = safe_drain.min(src.ships).min(capture_floor * 1.25);
            if send < capture_floor.min(src.ships).min(1.0) {
                continue;
            }
            let Some(eta) = nearest_eta(env, src_idx, tgt_idx, send.max(1.0)) else {
                continue;
            };
            if eta > horizon as f64 {
                continue;
            }
            let own_cost = send / (target_value + 1.0);
            let eta_decay = 1.0 / (1.0 + eta / 12.0);
            let owner_factor = if tgt.owner < 0 { 0.62 } else { 1.0 };
            let mut best_enemy_eta = f64::INFINITY;
            for other in 0..n {
                if other == player {
                    continue;
                }
                for &e_src_idx in &caches.mine[other] {
                    let e_src = &env.planets[e_src_idx];
                    if e_src.ships < 1.0 {
                        continue;
                    }
                    if let Some(e_eta) = nearest_eta(env, e_src_idx, tgt_idx, e_src.ships.max(1.0))
                    {
                        best_enemy_eta = best_enemy_eta.min(e_eta);
                    }
                }
            }
            let eta_adv = if best_enemy_eta.is_finite() {
                ((best_enemy_eta - eta) / horizon as f64).clamp(-1.0, 1.0)
            } else {
                0.5
            };
            eta_adv_sum += eta_adv;
            eta_adv_count += 1.0;
            let sun = point_segment_dist_sq(CENTER, CENTER, src.x, src.y, tgt.x, tgt.y)
                < SUN_RADIUS * SUN_RADIUS;
            if sun {
                sun_tax += target_value * 0.01;
            }
            let score = owner_factor * target_value * eta_decay * (1.0 + eta_adv)
                - capture_floor * (0.18 + own_cost)
                - if sun { 4.0 } else { 0.0 };
            if tgt.owner < 0 {
                expansions.push(score);
            } else {
                attacks.push(score);
            }
            if score > 8.0 {
                fork_targets += 1;
            }
        }
        if fork_targets >= 2 {
            fork_value += (fork_targets as f64 - 1.0) * safe_ln1p_norm(src.ships, 100.0);
        }

        if projection.earliest_loss[player] != usize::MAX {
            let urgency = 1.0 / projection.earliest_loss[player].max(1) as f64;
            defenses.push(src.ships.min(safe_drain + reserve) * urgency);
            overloaded += urgency;
        }

        for &dst_idx in mine {
            if src_idx == dst_idx {
                continue;
            }
            let dst = &env.planets[dst_idx];
            let pressure_gap = env
                .planets
                .iter()
                .filter(|p| p.owner >= 0 && p.owner != player as i32)
                .map(|e| 1.0 / (1.0 + dist(e.x, e.y, dst.x, dst.y)))
                .sum::<f64>()
                - local_enemy_pressure * 0.1;
            if pressure_gap <= 0.0 || safe_drain < 4.0 {
                continue;
            }
            if let Some(eta) = nearest_eta(env, src_idx, dst_idx, safe_drain) {
                if eta <= 10.0 {
                    regroups.push(pressure_gap * safe_drain / (1.0 + eta));
                }
            }
        }
    }

    attacks.sort_by(|a, b| b.total_cmp(a));
    expansions.sort_by(|a, b| b.total_cmp(a));
    defenses.sort_by(|a, b| b.total_cmp(a));
    regroups.sort_by(|a, b| b.total_cmp(a));
    let sum_top = |xs: &[f64]| -> f64 { xs.iter().take(TOPK).copied().filter(|v| *v > 0.0).sum() };
    InitiativeSummary {
        best_attack: attacks.first().copied().unwrap_or(0.0).max(0.0),
        topk_attack: sum_top(&attacks),
        best_expansion: expansions.first().copied().unwrap_or(0.0).max(0.0),
        topk_expansion: sum_top(&expansions),
        best_defense: defenses.first().copied().unwrap_or(0.0).max(0.0),
        best_regroup: regroups.first().copied().unwrap_or(0.0).max(0.0),
        safe_drain: safe_drain_total,
        multi_threat: attacks.iter().filter(|&&v| v > 8.0).count() as f64
            + 0.5 * expansions.iter().filter(|&&v| v > 8.0).count() as f64,
        eta_advantage: if eta_adv_count > 0.0 {
            eta_adv_sum / eta_adv_count
        } else {
            0.0
        },
        counterplay: 0.0,
        overloaded_defense: overloaded,
        fork_value,
        sun_tax,
    }
}

fn add_term(terms: &mut Vec<EvalTerm>, name: &'static str, value: f64, weight: f64) -> f64 {
    let contribution = value * weight;
    terms.push(EvalTerm {
        name,
        value,
        weight,
        contribution,
    });
    contribution
}

pub fn advanced_eval(
    env: &OrbitEnv,
    board_spec: Option<&BoardSpec>,
    v3_caches: Option<&V3StepCaches>,
    player: usize,
    config: AdvancedEvalConfig,
) -> EvalBreakdown {
    let n = env.num_agents.min(4);
    if player >= n {
        return EvalBreakdown {
            player,
            value_01: 0.0,
            raw_score: -20.0,
            confidence: 1.0,
            terms: Vec::new(),
            quiet: Vec::new(),
            omitted: vec!["invalid_player"],
        };
    }
    if env.done {
        let winner = env.unique_score_winner();
        return EvalBreakdown {
            player,
            value_01: if winner == Some(player) { 1.0 } else { 0.0 },
            raw_score: if winner == Some(player) { 20.0 } else { -20.0 },
            confidence: 1.0,
            terms: vec![EvalTerm {
                name: "terminal_unique_ship_winner",
                value: if winner == Some(player) { 1.0 } else { -1.0 },
                weight: 20.0,
                contribution: if winner == Some(player) { 20.0 } else { -20.0 },
            }],
            quiet: Vec::new(),
            omitted: Vec::new(),
        };
    }

    let local_base;
    let base = if let Some(c) = v3_caches {
        &c.base
    } else {
        local_base = env.compute_step_caches();
        &local_base
    };
    let static_s = static_summary(env);
    let projection = resolve_fleets(env, config.fleet_horizon);
    let quiet = quiet_curve(env, config, player);
    let mine_init =
        initiative_for_player(env, player, base, &projection, config.initiative_horizon);
    let mut opp_best_init = 0.0;
    let mut opp_pressure_sum = 0.0;
    for other in 0..n {
        if other == player {
            continue;
        }
        let init = initiative_for_player(env, other, base, &projection, config.initiative_horizon);
        opp_best_init = f64::max(
            opp_best_init,
            init.best_attack + 0.35 * init.best_expansion + 0.20 * init.multi_threat,
        );
        opp_pressure_sum += init.best_attack + init.best_expansion * 0.25;
    }

    let mut terms = Vec::with_capacity(96);
    let mut raw = 0.0;
    raw += add_term(
        &mut terms,
        "calibration.untuned_runtime_intercept",
        1.0,
        if n >= 4 { 1.18 } else { 0.42 },
    );
    let opp_ship = strongest_other(&static_s.ships, player, n);
    let opp_prod = strongest_other(&static_s.prod, player, n);
    let opp_planets = strongest_other(&static_s.planets, player, n);
    let soft_ship = soft_other(&static_s.ships, player, n, static_s.total_ships);
    let soft_prod = soft_other(&static_s.prod, player, n, static_s.total_prod);
    let soft_planets = soft_other(&static_s.planets, player, n, static_s.total_planets);

    raw += add_term(
        &mut terms,
        "material.ship_margin_vs_best",
        ratio_margin(static_s.ships[player], opp_ship, static_s.total_ships),
        2.10,
    );
    raw += add_term(
        &mut terms,
        "material.ship_margin_vs_soft_others",
        ratio_margin(static_s.ships[player], soft_ship, static_s.total_ships),
        0.70,
    );
    raw += add_term(
        &mut terms,
        "material.log_ship_share",
        safe_ln1p_norm(static_s.ships[player], static_s.total_ships)
            - safe_ln1p_norm(opp_ship, static_s.total_ships),
        0.55,
    );
    raw += add_term(
        &mut terms,
        "material.fleet_ship_share",
        ratio_margin(
            static_s.fleet_ships[player],
            strongest_other(&static_s.fleet_ships, player, n),
            static_s.total_ships,
        ),
        0.35,
    );
    raw += add_term(
        &mut terms,
        "material.fragmentation_penalty",
        static_s.drizzle[player] / (1.0 + static_s.fleets[player]),
        -0.22,
    );

    raw += add_term(
        &mut terms,
        "economy.production_margin_vs_best",
        ratio_margin(
            static_s.prod[player],
            opp_prod,
            static_s.total_prod.max(1.0),
        ),
        3.20,
    );
    raw += add_term(
        &mut terms,
        "economy.production_margin_vs_soft_others",
        ratio_margin(
            static_s.prod[player],
            soft_prod,
            static_s.total_prod.max(1.0),
        ),
        0.90,
    );
    raw += add_term(
        &mut terms,
        "control.planet_margin",
        ratio_margin(
            static_s.planets[player],
            opp_planets,
            static_s.total_planets.max(1.0),
        ),
        0.80,
    );
    raw += add_term(
        &mut terms,
        "control.planet_margin_vs_soft_others",
        ratio_margin(
            static_s.planets[player],
            soft_planets,
            static_s.total_planets.max(1.0),
        ),
        0.30,
    );

    let enemy_inbound = projection.enemy_inbound_to_owned[player];
    let friendly_inbound = projection.friendly_inbound_to_owned[player];
    raw += add_term(
        &mut terms,
        "fleets.confirmed_attack",
        ratio_margin(
            projection.confirmed_attack[player],
            strongest_other(&projection.confirmed_attack, player, n),
            static_s.total_ships,
        ),
        1.15,
    );
    raw += add_term(
        &mut terms,
        "fleets.confirmed_reinforce",
        friendly_inbound / (1.0 + static_s.ships[player]),
        0.45,
    );
    raw += add_term(
        &mut terms,
        "fleets.enemy_inbound_penalty",
        enemy_inbound / (1.0 + static_s.ships[player]),
        -1.35,
    );
    raw += add_term(
        &mut terms,
        "fleets.sun_waste",
        projection.sun_waste[player] / (1.0 + static_s.ships[player]),
        -1.15,
    );
    raw += add_term(
        &mut terms,
        "fleets.miss_waste",
        projection.miss_waste[player] / (1.0 + static_s.ships[player]),
        -0.55,
    );
    raw += add_term(
        &mut terms,
        "combat.net_kill_ratio",
        ratio_margin(
            projection.ship_kills[player] - projection.ship_losses[player],
            0.0,
            static_s.total_ships,
        ),
        1.00,
    );
    raw += add_term(
        &mut terms,
        "combat.projected_prod_swing",
        ratio_margin(
            projection.prod_gain[player] - projection.prod_loss[player],
            0.0,
            static_s.total_prod.max(1.0),
        ),
        2.40,
    );
    raw += add_term(
        &mut terms,
        "combat.flip_swing",
        (projection.flips_gain[player] - projection.flips_loss[player]) / 8.0,
        0.75,
    );
    raw += add_term(
        &mut terms,
        "combat.overkill_waste",
        projection.overkill[player] / (1.0 + static_s.ships[player]),
        -0.28,
    );
    raw += add_term(
        &mut terms,
        "combat.underkill_shortfall",
        projection.underkill[player] / (1.0 + static_s.ships[player]),
        -0.35,
    );
    raw += add_term(
        &mut terms,
        "defense.earliest_loss",
        if projection.earliest_loss[player] == usize::MAX {
            0.0
        } else {
            1.0 / projection.earliest_loss[player].max(1) as f64
        },
        -2.10,
    );

    if let Some(c) = v3_caches {
        raw += add_term(
            &mut terms,
            "v3.enemy_hit_25",
            c.global_enemy_hit_25[player] / (1.0 + static_s.ships[player]),
            -0.85,
        );
        raw += add_term(
            &mut terms,
            "v3.reinforce_25",
            c.global_reinforce_25[player] / (1.0 + static_s.ships[player]),
            0.35,
        );
        raw += add_term(
            &mut terms,
            "v3.frontier_pressure",
            {
                let mut pressure = 0.0;
                for other in 0..n {
                    if other != player {
                        pressure += c.threat.pressure_between[other][player];
                    }
                }
                pressure / (1.0 + static_s.ships[player])
            },
            -0.40,
        );
        let mut q_balance = 0.0;
        for q in 0..4 {
            q_balance += c.quadrant_prod[player][q]
                - (0..n)
                    .filter(|&o| o != player)
                    .map(|o| c.quadrant_prod[o][q])
                    .fold(0.0, f64::max);
        }
        raw += add_term(
            &mut terms,
            "spatial.quadrant_prod_balance",
            q_balance / (1.0 + static_s.total_prod),
            0.90,
        );
    } else {
        let _ = board_spec;
    }

    raw += add_term(
        &mut terms,
        "initiative.best_attack",
        mine_init.best_attack / 100.0,
        1.10,
    );
    raw += add_term(
        &mut terms,
        "initiative.topk_attack",
        mine_init.topk_attack / 300.0,
        0.70,
    );
    raw += add_term(
        &mut terms,
        "initiative.best_expansion",
        mine_init.best_expansion / 100.0,
        0.95,
    );
    raw += add_term(
        &mut terms,
        "initiative.topk_expansion",
        mine_init.topk_expansion / 300.0,
        0.40,
    );
    raw += add_term(
        &mut terms,
        "initiative.best_defense",
        mine_init.best_defense / 40.0,
        0.35,
    );
    raw += add_term(
        &mut terms,
        "initiative.best_regroup",
        mine_init.best_regroup / 30.0,
        0.25,
    );
    raw += add_term(
        &mut terms,
        "initiative.safe_drain",
        mine_init.safe_drain / (1.0 + static_s.planet_ships[player]),
        0.55,
    );
    raw += add_term(
        &mut terms,
        "initiative.multi_threat",
        (mine_init.multi_threat / 6.0).clamp(0.0, 1.5),
        0.65,
    );
    raw += add_term(
        &mut terms,
        "initiative.eta_advantage",
        mine_init.eta_advantage,
        0.60,
    );
    raw += add_term(
        &mut terms,
        "initiative.fork_value",
        mine_init.fork_value / 4.0,
        0.30,
    );
    raw += add_term(
        &mut terms,
        "initiative.sun_tax",
        mine_init.sun_tax / 20.0,
        -0.30,
    );
    raw += add_term(
        &mut terms,
        "initiative.opponent_counterplay",
        opp_best_init / 120.0,
        -1.05,
    );
    raw += add_term(
        &mut terms,
        "initiative.coalition_pressure",
        if n >= 4 {
            opp_pressure_sum / 250.0
        } else {
            0.0
        },
        -0.65,
    );
    raw += add_term(
        &mut terms,
        "initiative.overloaded_defense",
        mine_init.overloaded_defense,
        -0.45,
    );
    raw += add_term(
        &mut terms,
        "initiative.counterplay_reserved",
        mine_init.counterplay / 100.0,
        -0.10,
    );

    if !quiet.is_empty() {
        let initial = static_value_01(env, player).0;
        let min_q = quiet
            .iter()
            .map(|h| h.value_01)
            .fold(f64::INFINITY, f64::min);
        let last_q = quiet.last().map(|h| h.value_01).unwrap_or(initial);
        let slope = last_q - initial;
        let drawdown = (initial - min_q).max(0.0);
        let terminal_win = quiet.iter().any(|h| h.terminal && h.value_01 >= 0.999);
        let terminal_loss = quiet.iter().any(|h| h.terminal && h.value_01 <= 0.001);
        raw += add_term(&mut terms, "quiet.slope", slope, 2.50);
        raw += add_term(&mut terms, "quiet.drawdown", drawdown, -2.20);
        raw += add_term(
            &mut terms,
            "quiet.terminal_win",
            if terminal_win { 1.0 } else { 0.0 },
            4.00,
        );
        raw += add_term(
            &mut terms,
            "quiet.terminal_loss",
            if terminal_loss { 1.0 } else { 0.0 },
            -4.00,
        );
        raw += add_term(
            &mut terms,
            "quiet.safe_to_wait",
            if drawdown < 0.04 && slope >= -0.02 {
                1.0
            } else {
                0.0
            },
            0.35,
        );
        raw += add_term(
            &mut terms,
            "quiet.must_act_now",
            if drawdown > 0.18 { 1.0 } else { 0.0 },
            -0.75,
        );
    }

    let phase = env.step_count as f64 / EPISODE_STEPS as f64;
    raw += add_term(
        &mut terms,
        "phase.endgame_ship_leader",
        if static_s.ships[player] > opp_ship {
            phase
        } else {
            -phase
        },
        0.85,
    );
    if n >= 4 {
        let leader_gap = static_s.ships[player] - opp_ship;
        raw += add_term(
            &mut terms,
            "fourp.no_second_place_discount",
            if leader_gap > 0.0 {
                0.0
            } else {
                leader_gap / static_s.total_ships
            },
            1.10,
        );
    }
    raw += add_term(
        &mut terms,
        "map.frontier_density",
        frontier_density(env, player) / (1.0 + static_s.planets[player]),
        0.18,
    );

    let value_01 = sigmoid(raw / config.temperature.max(0.05));
    let disagreement = terms
        .iter()
        .filter(|t| t.contribution.signum() != raw.signum() && t.contribution.abs() > 0.05)
        .count() as f64;
    let confidence = (1.0 - 0.05 * disagreement).clamp(0.25, 1.0);
    EvalBreakdown {
        player,
        value_01,
        raw_score: raw,
        confidence,
        terms,
        quiet,
        omitted: vec![
            "learned_weights_not_tuned_yet",
            "exact_multi_turn_best_response_search",
            "replay_calibrated_temperature",
        ],
    }
}

fn advanced_eval_from_shared(
    env: &OrbitEnv,
    v3_caches: Option<&V3StepCaches>,
    player: usize,
    config: AdvancedEvalConfig,
    static_s: StaticSummary,
    projection: &ProjectionSummary,
    quiet: Vec<HorizonLog>,
    mine_init: InitiativeSummary,
    all_init: &[InitiativeSummary],
) -> EvalBreakdown {
    let n = env.num_agents.min(4);
    if player >= n {
        return EvalBreakdown {
            player,
            value_01: 0.0,
            raw_score: -20.0,
            confidence: 1.0,
            terms: Vec::new(),
            quiet: Vec::new(),
            omitted: vec!["invalid_player"],
        };
    }
    if env.done {
        let winner = env.unique_score_winner();
        return EvalBreakdown {
            player,
            value_01: if winner == Some(player) { 1.0 } else { 0.0 },
            raw_score: if winner == Some(player) { 20.0 } else { -20.0 },
            confidence: 1.0,
            terms: vec![EvalTerm {
                name: "terminal_unique_ship_winner",
                value: if winner == Some(player) { 1.0 } else { -1.0 },
                weight: 20.0,
                contribution: if winner == Some(player) { 20.0 } else { -20.0 },
            }],
            quiet: Vec::new(),
            omitted: Vec::new(),
        };
    }

    let mut opp_best_init = 0.0;
    let mut opp_pressure_sum = 0.0;
    for other in 0..n {
        if other == player {
            continue;
        }
        let init = all_init[other];
        opp_best_init = f64::max(
            opp_best_init,
            init.best_attack + 0.35 * init.best_expansion + 0.20 * init.multi_threat,
        );
        opp_pressure_sum += init.best_attack + init.best_expansion * 0.25;
    }

    let mut terms = Vec::with_capacity(96);
    let mut raw = 0.0;
    raw += add_term(
        &mut terms,
        "calibration.untuned_runtime_intercept",
        1.0,
        if n >= 4 { 1.18 } else { 0.42 },
    );
    let opp_ship = strongest_other(&static_s.ships, player, n);
    let opp_prod = strongest_other(&static_s.prod, player, n);
    let opp_planets = strongest_other(&static_s.planets, player, n);
    let soft_ship = soft_other(&static_s.ships, player, n, static_s.total_ships);
    let soft_prod = soft_other(&static_s.prod, player, n, static_s.total_prod);
    let soft_planets = soft_other(&static_s.planets, player, n, static_s.total_planets);

    raw += add_term(
        &mut terms,
        "material.ship_margin_vs_best",
        ratio_margin(static_s.ships[player], opp_ship, static_s.total_ships),
        2.10,
    );
    raw += add_term(
        &mut terms,
        "material.ship_margin_vs_soft_others",
        ratio_margin(static_s.ships[player], soft_ship, static_s.total_ships),
        0.70,
    );
    raw += add_term(
        &mut terms,
        "material.log_ship_share",
        safe_ln1p_norm(static_s.ships[player], static_s.total_ships)
            - safe_ln1p_norm(opp_ship, static_s.total_ships),
        0.55,
    );
    raw += add_term(
        &mut terms,
        "material.fleet_ship_share",
        ratio_margin(
            static_s.fleet_ships[player],
            strongest_other(&static_s.fleet_ships, player, n),
            static_s.total_ships,
        ),
        0.35,
    );
    raw += add_term(
        &mut terms,
        "material.fragmentation_penalty",
        static_s.drizzle[player] / (1.0 + static_s.fleets[player]),
        -0.22,
    );

    raw += add_term(
        &mut terms,
        "economy.production_margin_vs_best",
        ratio_margin(
            static_s.prod[player],
            opp_prod,
            static_s.total_prod.max(1.0),
        ),
        3.20,
    );
    raw += add_term(
        &mut terms,
        "economy.production_margin_vs_soft_others",
        ratio_margin(
            static_s.prod[player],
            soft_prod,
            static_s.total_prod.max(1.0),
        ),
        0.90,
    );
    raw += add_term(
        &mut terms,
        "control.planet_margin",
        ratio_margin(
            static_s.planets[player],
            opp_planets,
            static_s.total_planets.max(1.0),
        ),
        0.80,
    );
    raw += add_term(
        &mut terms,
        "control.planet_margin_vs_soft_others",
        ratio_margin(
            static_s.planets[player],
            soft_planets,
            static_s.total_planets.max(1.0),
        ),
        0.30,
    );

    let enemy_inbound = projection.enemy_inbound_to_owned[player];
    let friendly_inbound = projection.friendly_inbound_to_owned[player];
    raw += add_term(
        &mut terms,
        "fleets.confirmed_attack",
        ratio_margin(
            projection.confirmed_attack[player],
            strongest_other(&projection.confirmed_attack, player, n),
            static_s.total_ships,
        ),
        1.15,
    );
    raw += add_term(
        &mut terms,
        "fleets.confirmed_reinforce",
        friendly_inbound / (1.0 + static_s.ships[player]),
        0.45,
    );
    raw += add_term(
        &mut terms,
        "fleets.enemy_inbound_penalty",
        enemy_inbound / (1.0 + static_s.ships[player]),
        -1.35,
    );
    raw += add_term(
        &mut terms,
        "fleets.sun_waste",
        projection.sun_waste[player] / (1.0 + static_s.ships[player]),
        -1.15,
    );
    raw += add_term(
        &mut terms,
        "fleets.miss_waste",
        projection.miss_waste[player] / (1.0 + static_s.ships[player]),
        -0.55,
    );
    raw += add_term(
        &mut terms,
        "combat.net_kill_ratio",
        ratio_margin(
            projection.ship_kills[player] - projection.ship_losses[player],
            0.0,
            static_s.total_ships,
        ),
        1.00,
    );
    raw += add_term(
        &mut terms,
        "combat.projected_prod_swing",
        ratio_margin(
            projection.prod_gain[player] - projection.prod_loss[player],
            0.0,
            static_s.total_prod.max(1.0),
        ),
        2.40,
    );
    raw += add_term(
        &mut terms,
        "combat.flip_swing",
        (projection.flips_gain[player] - projection.flips_loss[player]) / 8.0,
        0.75,
    );
    raw += add_term(
        &mut terms,
        "combat.overkill_waste",
        projection.overkill[player] / (1.0 + static_s.ships[player]),
        -0.28,
    );
    raw += add_term(
        &mut terms,
        "combat.underkill_shortfall",
        projection.underkill[player] / (1.0 + static_s.ships[player]),
        -0.35,
    );
    raw += add_term(
        &mut terms,
        "defense.earliest_loss",
        if projection.earliest_loss[player] == usize::MAX {
            0.0
        } else {
            1.0 / projection.earliest_loss[player].max(1) as f64
        },
        -2.10,
    );

    if let Some(c) = v3_caches {
        raw += add_term(
            &mut terms,
            "v3.enemy_hit_25",
            c.global_enemy_hit_25[player] / (1.0 + static_s.ships[player]),
            -0.85,
        );
        raw += add_term(
            &mut terms,
            "v3.reinforce_25",
            c.global_reinforce_25[player] / (1.0 + static_s.ships[player]),
            0.35,
        );
        raw += add_term(
            &mut terms,
            "v3.frontier_pressure",
            {
                let mut pressure = 0.0;
                for other in 0..n {
                    if other != player {
                        pressure += c.threat.pressure_between[other][player];
                    }
                }
                pressure / (1.0 + static_s.ships[player])
            },
            -0.40,
        );
        let mut q_balance = 0.0;
        for q in 0..4 {
            q_balance += c.quadrant_prod[player][q]
                - (0..n)
                    .filter(|&o| o != player)
                    .map(|o| c.quadrant_prod[o][q])
                    .fold(0.0, f64::max);
        }
        raw += add_term(
            &mut terms,
            "spatial.quadrant_prod_balance",
            q_balance / (1.0 + static_s.total_prod),
            0.90,
        );
    }

    raw += add_term(
        &mut terms,
        "initiative.best_attack",
        mine_init.best_attack / 100.0,
        1.10,
    );
    raw += add_term(
        &mut terms,
        "initiative.topk_attack",
        mine_init.topk_attack / 300.0,
        0.70,
    );
    raw += add_term(
        &mut terms,
        "initiative.best_expansion",
        mine_init.best_expansion / 100.0,
        0.95,
    );
    raw += add_term(
        &mut terms,
        "initiative.topk_expansion",
        mine_init.topk_expansion / 300.0,
        0.40,
    );
    raw += add_term(
        &mut terms,
        "initiative.best_defense",
        mine_init.best_defense / 40.0,
        0.35,
    );
    raw += add_term(
        &mut terms,
        "initiative.best_regroup",
        mine_init.best_regroup / 30.0,
        0.25,
    );
    raw += add_term(
        &mut terms,
        "initiative.safe_drain",
        mine_init.safe_drain / (1.0 + static_s.planet_ships[player]),
        0.55,
    );
    raw += add_term(
        &mut terms,
        "initiative.multi_threat",
        (mine_init.multi_threat / 6.0).clamp(0.0, 1.5),
        0.65,
    );
    raw += add_term(
        &mut terms,
        "initiative.eta_advantage",
        mine_init.eta_advantage,
        0.60,
    );
    raw += add_term(
        &mut terms,
        "initiative.fork_value",
        mine_init.fork_value / 4.0,
        0.30,
    );
    raw += add_term(
        &mut terms,
        "initiative.sun_tax",
        mine_init.sun_tax / 20.0,
        -0.30,
    );
    raw += add_term(
        &mut terms,
        "initiative.opponent_counterplay",
        opp_best_init / 120.0,
        -1.05,
    );
    raw += add_term(
        &mut terms,
        "initiative.coalition_pressure",
        if n >= 4 {
            opp_pressure_sum / 250.0
        } else {
            0.0
        },
        -0.65,
    );
    raw += add_term(
        &mut terms,
        "initiative.overloaded_defense",
        mine_init.overloaded_defense,
        -0.45,
    );
    raw += add_term(
        &mut terms,
        "initiative.counterplay_reserved",
        mine_init.counterplay / 100.0,
        -0.10,
    );

    if !quiet.is_empty() {
        let initial = static_value_01(env, player).0;
        let min_q = quiet
            .iter()
            .map(|h| h.value_01)
            .fold(f64::INFINITY, f64::min);
        let last_q = quiet.last().map(|h| h.value_01).unwrap_or(initial);
        let slope = last_q - initial;
        let drawdown = (initial - min_q).max(0.0);
        let terminal_win = quiet.iter().any(|h| h.terminal && h.value_01 >= 0.999);
        let terminal_loss = quiet.iter().any(|h| h.terminal && h.value_01 <= 0.001);
        raw += add_term(&mut terms, "quiet.slope", slope, 2.50);
        raw += add_term(&mut terms, "quiet.drawdown", drawdown, -2.20);
        raw += add_term(
            &mut terms,
            "quiet.terminal_win",
            if terminal_win { 1.0 } else { 0.0 },
            4.00,
        );
        raw += add_term(
            &mut terms,
            "quiet.terminal_loss",
            if terminal_loss { 1.0 } else { 0.0 },
            -4.00,
        );
        raw += add_term(
            &mut terms,
            "quiet.safe_to_wait",
            if drawdown < 0.04 && slope >= -0.02 {
                1.0
            } else {
                0.0
            },
            0.35,
        );
        raw += add_term(
            &mut terms,
            "quiet.must_act_now",
            if drawdown > 0.18 { 1.0 } else { 0.0 },
            -0.75,
        );
    }

    let phase = env.step_count as f64 / EPISODE_STEPS as f64;
    let opp_ship = strongest_other(&static_s.ships, player, n);
    raw += add_term(
        &mut terms,
        "phase.endgame_ship_leader",
        if static_s.ships[player] > opp_ship {
            phase
        } else {
            -phase
        },
        0.85,
    );
    if n >= 4 {
        let leader_gap = static_s.ships[player] - opp_ship;
        raw += add_term(
            &mut terms,
            "fourp.no_second_place_discount",
            if leader_gap > 0.0 {
                0.0
            } else {
                leader_gap / static_s.total_ships
            },
            1.10,
        );
    }
    raw += add_term(
        &mut terms,
        "map.frontier_density",
        frontier_density(env, player) / (1.0 + static_s.planets[player]),
        0.18,
    );

    let value_01 = sigmoid(raw / config.temperature.max(0.05));
    let disagreement = terms
        .iter()
        .filter(|t| t.contribution.signum() != raw.signum() && t.contribution.abs() > 0.05)
        .count() as f64;
    let confidence = (1.0 - 0.05 * disagreement).clamp(0.25, 1.0);
    EvalBreakdown {
        player,
        value_01,
        raw_score: raw,
        confidence,
        terms,
        quiet,
        omitted: vec![
            "learned_weights_not_tuned_yet",
            "exact_multi_turn_best_response_search",
            "replay_calibrated_temperature",
        ],
    }
}

pub fn advanced_eval_all(
    env: &OrbitEnv,
    v3_caches: &V3StepCaches,
    config: AdvancedEvalConfig,
) -> Vec<EvalBreakdown> {
    let n = env.num_agents.min(4);
    let static_s = static_summary(env);
    let projection = resolve_fleets(env, config.fleet_horizon);
    let quiet = quiet_curves_all(env, config);
    let all_init: Vec<InitiativeSummary> = (0..n)
        .map(|player| {
            initiative_for_player(
                env,
                player,
                &v3_caches.base,
                &projection,
                config.initiative_horizon,
            )
        })
        .collect();
    (0..n)
        .map(|player| {
            advanced_eval_from_shared(
                env,
                Some(v3_caches),
                player,
                config,
                static_s,
                &projection,
                quiet[player].clone(),
                all_init[player],
                &all_init,
            )
        })
        .collect()
}

fn frontier_density(env: &OrbitEnv, player: usize) -> f64 {
    let r2 = FRONTIER_RADIUS * FRONTIER_RADIUS;
    let mut total = 0.0;
    for p in &env.planets {
        if p.owner != player as i32 {
            continue;
        }
        for q in &env.planets {
            if q.owner >= 0 && q.owner != player as i32 && dist2(p.x, p.y, q.x, q.y) <= r2 {
                total += 1.0;
            }
        }
    }
    total
}

pub fn advanced_score_state(env: &OrbitEnv, board_spec: &BoardSpec, player_id: i32) -> f32 {
    if player_id < 0 || player_id as usize >= env.num_agents {
        return -1.0;
    }
    if env.done {
        return env.rewards[player_id as usize];
    }
    let caches = env.compute_v3_step_caches_for_player(board_spec, player_id as usize);
    let b = advanced_eval(
        env,
        Some(board_spec),
        Some(&caches),
        player_id as usize,
        AdvancedEvalConfig::default(),
    );
    (2.0 * b.value_01 - 1.0).clamp(-1.0, 1.0) as f32
}

/// Calibrated heuristic board value for `player_id`, rescaled from the
/// profile's `[0, 1]` win-probability into `[-1, 1]` for stable training. Used
/// as an opt-in dense *terminal* reward when an episode is horizon-truncated
/// (the opener-agent setup); a real terminal returns the exact ±1 win/loss.
///
/// Distinct from [`advanced_score_state`] on purpose: that function feeds MCTS
/// rollout scoring and must keep its existing (un-calibrated) value, so this
/// calibrated path is kept separate and never alters search behavior.
pub fn heuristic_win_value_pm1(env: &OrbitEnv, board_spec: &BoardSpec, player_id: i32) -> f32 {
    if player_id < 0 || player_id as usize >= env.num_agents {
        return -1.0;
    }
    let player = player_id as usize;
    if env.done {
        return if env.unique_score_winner() == Some(player) {
            1.0
        } else {
            -1.0
        };
    }
    let caches = env.compute_v3_step_caches_for_player(board_spec, player);
    let b = advanced_eval(
        env,
        Some(board_spec),
        Some(&caches),
        player,
        AdvancedEvalConfig::default(),
    );
    let value_01 = calibrated_value_01(&b).unwrap_or(b.value_01);
    (2.0 * value_01 - 1.0).clamp(-1.0, 1.0) as f32
}
