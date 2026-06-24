pub mod bleed_advanced;
pub mod bleed_basic;
pub mod bleed_mid;
pub mod greedy_expand;
pub mod penguin;
pub mod pressure;
pub mod producer;
pub mod producer_coordinated;
pub mod producer_phalanx;
pub mod search_producer;
pub mod v2_ported;

use std::cmp::Ordering;

use crate::env::{OrbitEnv, StepCaches, BOARD_SIZE, CENTER, SHIP_SPEED, SUN_RADIUS};

const ACTION_ANGLE_QUANTIZATION: f64 = 1.0e10;

pub trait RuleAgent: Send + Sync {
    fn act(
        &mut self,
        env: &OrbitEnv,
        player_id: i32,
        caches: &StepCaches,
    ) -> Vec<(usize, f64, f64)>;

    fn reset(&mut self) {}

    fn act_into(
        &mut self,
        env: &OrbitEnv,
        player_id: i32,
        caches: &StepCaches,
        out: &mut Vec<(usize, f64, f64)>,
    ) {
        out.clear();
        out.extend(self.act(env, player_id, caches));
    }
}

pub fn get_rule_agent(name: &str) -> Box<dyn RuleAgent> {
    match name {
        "bleed_basic" => Box::new(bleed_basic::BleedBasic),
        "bleed_mid" | "bleed_03b" => Box::new(bleed_mid::BleedMid),
        "bleed_advanced" | "bleed_03h" => Box::new(bleed_advanced::BleedAdvanced),
        "pressure" => Box::new(pressure::PressureAgent),
        "penguin" => Box::new(penguin::Penguin::default()),
        "producer" | "producer_lite" | "the_producer" => Box::new(producer::Producer::default()),
        "producer_blitz" => Box::new(producer::Producer::new(producer::ProducerVariant::Blitz)),
        "producer_longview" => {
            Box::new(producer::Producer::new(producer::ProducerVariant::Longview))
        }
        "producer_swarm" => Box::new(producer::Producer::new(producer::ProducerVariant::Swarm)),
        "producer_fortress" => {
            Box::new(producer::Producer::new(producer::ProducerVariant::Fortress))
        }
        "producer_conservative" => Box::new(producer::Producer::new(
            producer::ProducerVariant::Conservative,
        )),
        "producer_wide" => Box::new(producer::Producer::new(producer::ProducerVariant::Wide)),
        "producer_coordinated" => Box::new(producer_coordinated::ProducerCoordinated::new(
            producer::ProducerVariant::default(),
        )),
        "producer_phalanx" => Box::new(producer_phalanx::ProducerPhalanx::new(
            producer::ProducerVariant::default(),
        )),
        "producer_warden" => Box::new(producer::Producer::new(producer::ProducerVariant::Warden)),
        "producer_vulture" => Box::new(producer::Producer::new(producer::ProducerVariant::Vulture)),
        "producer_landgrab" => {
            Box::new(producer::Producer::new(producer::ProducerVariant::Landgrab))
        }
        "producer_apex" => Box::new(producer::Producer::new(producer::ProducerVariant::Apex)),
        "search_producer" => Box::new(search_producer::SearchProducer::default()),
        "search_producer_full" => Box::new(search_producer::SearchProducer::new(
            search_producer::SearchMode::Full,
        )),
        "search_producer_lite_warden" => Box::new(search_producer::SearchProducer::new(
            search_producer::SearchMode::LiteWarden,
        )),
        "search_producer_phalanx" => Box::new(search_producer::SearchProducer::new(
            search_producer::SearchMode::Phalanx,
        )),
        "search_producer_lite" => Box::new(search_producer::SearchProducer::new(
            search_producer::SearchMode::Lite,
        )),
        "producer_adaptive" => {
            Box::new(producer::Producer::new(producer::ProducerVariant::Adaptive))
        }
        "producer_economist" => Box::new(producer::Producer::new(
            producer::ProducerVariant::Economist,
        )),
        "producer_defensive_economist" => Box::new(producer::Producer::new(
            producer::ProducerVariant::DefensiveEconomist,
        )),
        "producer_aggressive_economist" | "aggressive_producer" => Box::new(
            producer::Producer::new(producer::ProducerVariant::AggressiveEconomist),
        ),
        "greedy_expand" => Box::new(greedy_expand::GreedyExpand),
        // V2-ported rule agents
        "noop" => Box::new(v2_ported::Noop),
        "noop_terrible" => Box::new(v2_ported::NoopTerrible),
        "random" => Box::new(v2_ported::Random),
        "starter" => Box::new(v2_ported::Starter { min_ships: 40.0 }),
        "starter_20" => Box::new(v2_ported::Starter { min_ships: 20.0 }),
        "rand_starter" => Box::new(v2_ported::RandStarter { starter_prob: 0.5 }),
        "rand_starter_better" => Box::new(v2_ported::RandStarter { starter_prob: 0.8 }),
        "farthest_target" => Box::new(v2_ported::FarthestTarget),
        "weakest_source" => Box::new(v2_ported::WeakestSource),
        "strongest_enemy_suicide" => Box::new(v2_ported::StrongestEnemySuicide),
        "center_obsessed" => Box::new(v2_ported::CenterObsessed),
        "edge_obsessed" => Box::new(v2_ported::EdgeObsessed),
        "one_ship_neutral" => Box::new(v2_ported::OneShipNeutral),
        "one_ship_enemy" => Box::new(v2_ported::OneShipEnemy),
        "one_more_planet_shuttle" => Box::new(v2_ported::OneMorePlanetShuttle),
        "opener" => Box::new(v2_ported::Opener),
        "greedy_neutral_starter" => Box::new(v2_ported::GreedyNeutralStarter),
        "high_prod_starter" => Box::new(v2_ported::HighProdStarter),
        "safe_reserve_starter" => Box::new(v2_ported::SafeReserveStarter),
        "multi_source_focus_starter" => Box::new(v2_ported::MultiSourceFocusStarter),
        "anti_starter_defender" => Box::new(v2_ported::AntiStarterDefender),
        "anti_neutral_rusher" => Box::new(v2_ported::AntiNeutralRusher),
        "trap_weak_source" => Box::new(v2_ported::TrapWeakSource),
        "center_controller" => Box::new(v2_ported::CenterController),
        "edge_raider" => Box::new(v2_ported::EdgeRaider),
        "pressure_balancer" => Box::new(v2_ported::PressureBalancer),
        other => panic!("unknown rule agent: {other}"),
    }
}

pub(crate) fn dist(ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let dx = ax - bx;
    let dy = ay - by;
    (dx * dx + dy * dy).sqrt()
}

#[inline]
pub(crate) fn cmp_f64_eps(a: f64, b: f64, eps: f64) -> Ordering {
    let d = a - b;
    if d.abs() <= eps {
        Ordering::Equal
    } else if d < 0.0 {
        Ordering::Less
    } else {
        Ordering::Greater
    }
}

#[inline]
pub(crate) fn cmp_desc_eps(a: f64, b: f64, eps: f64) -> Ordering {
    cmp_f64_eps(b, a, eps)
}

#[inline]
pub(crate) fn canonical_xy(env: &OrbitEnv, player: usize, planet_idx: usize) -> (f64, f64) {
    let p = &env.planets[planet_idx];
    if env.num_agents == 2 && player == 1 {
        (BOARD_SIZE - p.init_x, BOARD_SIZE - p.init_y)
    } else if env.num_agents >= 4 {
        match player {
            1 => (p.init_y, BOARD_SIZE - p.init_x),
            2 => (BOARD_SIZE - p.init_y, p.init_x),
            3 => (BOARD_SIZE - p.init_x, BOARD_SIZE - p.init_y),
            _ => (p.init_x, p.init_y),
        }
    } else {
        (p.init_x, p.init_y)
    }
}

pub(crate) fn cmp_planet_canonical(env: &OrbitEnv, player: usize, a: usize, b: usize) -> Ordering {
    let ka = canonical_xy(env, player, a);
    let kb = canonical_xy(env, player, b);
    let q = |value: f64| (value * ACTION_ANGLE_QUANTIZATION).round() as i64;
    q(ka.0)
        .cmp(&q(kb.0))
        .then_with(|| q(ka.1).cmp(&q(kb.1)))
        .then_with(|| {
            env.planets[a]
                .production
                .total_cmp(&env.planets[b].production)
        })
        .then_with(|| env.planets[a].ships.total_cmp(&env.planets[b].ships))
}

pub(crate) fn canonicalize_action_angle(env: &OrbitEnv, player: usize, angle: f64) -> f64 {
    if !angle.is_finite() {
        return angle;
    }
    let rotation = if env.num_agents == 2 && player == 1 {
        std::f64::consts::PI
    } else if env.num_agents >= 4 {
        match player {
            1 => -std::f64::consts::FRAC_PI_2,
            2 => std::f64::consts::FRAC_PI_2,
            3 => std::f64::consts::PI,
            _ => 0.0,
        }
    } else {
        0.0
    };
    let canonical = normalize_angle(angle - rotation);
    let quantized = (canonical * ACTION_ANGLE_QUANTIZATION).round() / ACTION_ANGLE_QUANTIZATION;
    normalize_angle(quantized + rotation)
}

pub(crate) fn mirrored_source_id_2p(env: &OrbitEnv, source_id: usize) -> Option<usize> {
    let source = env.planets.iter().find(|p| p.id == source_id)?;
    env.planets
        .iter()
        .filter(|p| p.owner == 1 - source.owner)
        .min_by(|a, b| {
            let error = |p: &&crate::env::Planet| {
                (p.init_x - (BOARD_SIZE - source.init_x)).abs()
                    + (p.init_y - (BOARD_SIZE - source.init_y)).abs()
                    + (p.radius - source.radius).abs()
                    + (p.production - source.production).abs()
            };
            error(&a).total_cmp(&error(&b))
        })
        .and_then(|p| {
            let error = (p.init_x - (BOARD_SIZE - source.init_x)).abs()
                + (p.init_y - (BOARD_SIZE - source.init_y)).abs()
                + (p.radius - source.radius).abs()
                + (p.production - source.production).abs();
            (error <= 1.0e-7).then_some(p.id)
        })
}

fn normalize_angle(angle: f64) -> f64 {
    (angle + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI
}

pub(crate) fn nearest_target_angle(env: &OrbitEnv, src_idx: usize, tgt_idx: usize) -> f64 {
    let src = &env.planets[src_idx];
    let tgt = &env.planets[tgt_idx];
    (tgt.y - src.y).atan2(tgt.x - src.x)
}

pub(crate) fn fleet_speed(ships: f64) -> f64 {
    let ships = ships.max(1.0);
    (1.0 + (SHIP_SPEED - 1.0) * (ships.ln() / 1000.0_f64.ln()).powf(1.5)).clamp(1.0, SHIP_SPEED)
}

pub(crate) fn lead_target_angle(
    env: &OrbitEnv,
    src_idx: usize,
    tgt_idx: usize,
    ships: f64,
) -> (f64, f64) {
    let src = &env.planets[src_idx];
    let tgt = &env.planets[tgt_idx];
    let speed = fleet_speed(ships);
    // Match the engine's rotation timeline: at step 0 the planet does NOT move
    // during the launch tick (orbit_wars.py rotates by `init_angle + ω·step`,
    // which is a no-op at step 0), so a fleet arriving in `eta` flight-ticks
    // meets the target after only `eta - 1` rotation steps. At every later step
    // the planet rotates during the launch tick, so the look-ahead is `eta`.
    // This mirrors `compile_v3_action_row_with_caches`'s `predict_offset`.
    let predict_offset = if env.step_count == 0 { -1.0 } else { 0.0 };
    let mut eta = dist(src.x, src.y, tgt.x, tgt.y) / speed;
    for _ in 0..8 {
        let (tx, ty) = env.predict_target_pos(tgt, (eta + predict_offset).max(0.0));
        let angle = (ty - src.y).atan2(tx - src.x);
        let spawn_x = src.x + angle.cos() * (src.radius + 0.1);
        let spawn_y = src.y + angle.sin() * (src.radius + 0.1);
        eta = dist(spawn_x, spawn_y, tx, ty) / speed;
    }
    let (tx, ty) = env.predict_target_pos(tgt, (eta + predict_offset).max(0.0));
    ((ty - src.y).atan2(tx - src.x), eta)
}

pub(crate) fn point_segment_dist_sq(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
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

pub(crate) fn safe_intercept_angle(
    env: &OrbitEnv,
    src_idx: usize,
    target_idx: usize,
    ships: f64,
) -> Option<(f64, f64)> {
    if src_idx >= env.planets.len()
        || target_idx >= env.planets.len()
        || src_idx == target_idx
        || !ships.is_finite()
        || ships < 1.0
    {
        return None;
    }
    let src = &env.planets[src_idx];
    let (angle, eta_guess) = lead_target_angle(env, src_idx, target_idx, ships);
    let speed = fleet_speed(ships);
    let offset = src.radius + 0.1;
    let mut fx = src.x + angle.cos() * offset;
    let mut fy = src.y + angle.sin() * offset;
    // Same step-0 rotation alignment as `lead_target_angle`: the planet is
    // frozen during the launch tick at step 0, then rotates one step per tick.
    // (At step > 0, predict_target_pos(_, 0) already returns the current
    // position, so this is equivalent to the previous `tick == 0` special case
    // while additionally fixing the opening move.)
    let predict_offset = if env.step_count == 0 { -1.0 } else { 0.0 };
    let eta_cap = eta_guess.ceil().max(1.0).min(250.0) as usize;
    for tick in 0..eta_cap {
        let nx = fx + angle.cos() * speed;
        let ny = fy + angle.sin() * speed;
        for (planet_idx, planet) in env.planets.iter().enumerate() {
            if planet_idx == src_idx {
                continue;
            }
            let (p0x, p0y) =
                env.predict_target_pos(planet, (tick as f64 + predict_offset).max(0.0));
            let (p1x, p1y) =
                env.predict_target_pos(planet, (tick as f64 + 1.0 + predict_offset).max(0.0));
            if swept_route_hit(fx, fy, nx, ny, p0x, p0y, p1x, p1y, planet.radius) {
                return (planet_idx == target_idx).then_some((angle, tick as f64 + 1.0));
            }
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
    None
}

fn swept_route_hit(
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
    p0x: f64,
    p0y: f64,
    p1x: f64,
    p1y: f64,
    radius: f64,
) -> bool {
    let d0x = ax - p0x;
    let d0y = ay - p0y;
    let dvx = (bx - ax) - (p1x - p0x);
    let dvy = (by - ay) - (p1y - p0y);
    let a = dvx * dvx + dvy * dvy;
    let b = 2.0 * (d0x * dvx + d0y * dvy);
    let c = d0x * d0x + d0y * d0y - radius * radius;
    if a < 1e-12 {
        return c <= 0.0;
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return false;
    }
    let root = disc.sqrt();
    let t1 = (-b - root) / (2.0 * a);
    let t2 = (-b + root) / (2.0 * a);
    t2 >= 0.0 && t1 <= 1.0
}
