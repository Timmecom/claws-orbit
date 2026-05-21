use crate::env::{OrbitEnv, StepCaches};
use crate::rule_agents::{dist, nearest_target_angle, RuleAgent};

pub struct PressureAgent;

impl RuleAgent for PressureAgent {
    fn act(&self, env: &OrbitEnv, player_id: i32, caches: &StepCaches) -> Vec<(usize, f64, f64)> {
        if player_id < 0 || player_id as usize >= env.num_agents {
            return Vec::new();
        }
        let player = player_id as usize;
        let mut moves = Vec::new();
        for &src_idx in &caches.mine[player] {
            let src = &env.planets[src_idx];
            if src.ships < 15.0 {
                continue;
            }
            let mut best: Option<(usize, f64)> = None;
            for &tgt_idx in &caches.enemy[player] {
                let tgt = &env.planets[tgt_idx];
                if tgt.owner < 0 {
                    continue;
                }
                let d = dist(src.x, src.y, tgt.x, tgt.y);
                if best.map(|(_, bd)| d < bd).unwrap_or(true) {
                    best = Some((tgt_idx, d));
                }
            }
            if let Some((tgt_idx, _)) = best {
                moves.push((
                    src.id,
                    nearest_target_angle(env, src_idx, tgt_idx),
                    src.ships * 0.5,
                ));
            }
        }
        moves
    }
}
