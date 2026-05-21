pub mod bleed_advanced;
pub mod bleed_basic;
pub mod bleed_mid;
pub mod greedy_expand;
pub mod pressure;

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
    for _ in 0..4 {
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
