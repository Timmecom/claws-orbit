pub mod bleed_advanced;
pub mod bleed_basic;
pub mod bleed_mid;
pub mod greedy_expand;
pub mod pressure;
pub mod v2_ported;

use crate::env::{OrbitEnv, StepCaches, SHIP_SPEED};

pub trait RuleAgent: Send + Sync {
    fn act(&self, env: &OrbitEnv, player_id: i32, caches: &StepCaches) -> Vec<(usize, f64, f64)>;

    fn act_into(
        &self,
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
    let mut eta = dist(src.x, src.y, tgt.x, tgt.y) / speed;
    for _ in 0..8 {
        let (tx, ty) = env.predict_target_pos(tgt, eta.max(0.0));
        let angle = (ty - src.y).atan2(tx - src.x);
        let spawn_x = src.x + angle.cos() * (src.radius + 0.1);
        let spawn_y = src.y + angle.sin() * (src.radius + 0.1);
        eta = dist(spawn_x, spawn_y, tx, ty) / speed;
    }
    let (tx, ty) = env.predict_target_pos(tgt, eta.max(0.0));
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
