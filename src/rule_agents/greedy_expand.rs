use crate::env::{OrbitEnv, StepCaches};
use crate::rule_agents::{
    cmp_f64_eps, cmp_planet_canonical, dist, nearest_target_angle, RuleAgent,
};

pub struct GreedyExpand;

impl RuleAgent for GreedyExpand {
    fn act(
        &mut self,
        env: &OrbitEnv,
        player_id: i32,
        caches: &StepCaches,
    ) -> Vec<(usize, f64, f64)> {
        if player_id < 0 || player_id as usize >= env.num_agents {
            return Vec::new();
        }
        let player = player_id as usize;
        let mut moves = Vec::new();
        for &src_idx in &caches.mine[player] {
            let src = &env.planets[src_idx];
            if src.ships < 8.0 {
                continue;
            }
            let mut best: Option<(usize, f64)> = None;
            for &tgt_idx in &caches.enemy[player] {
                let tgt = &env.planets[tgt_idx];
                if tgt.owner >= 0 {
                    continue;
                }
                let score = dist(src.x, src.y, tgt.x, tgt.y) + tgt.ships / tgt.production.max(0.5);
                if best
                    .map(|(best_idx, bs)| {
                        cmp_f64_eps(score, bs, 1.0e-9)
                            .then_with(|| cmp_planet_canonical(env, player, tgt_idx, best_idx))
                            == std::cmp::Ordering::Less
                    })
                    .unwrap_or(true)
                {
                    best = Some((tgt_idx, score));
                }
            }
            if let Some((tgt_idx, _)) = best {
                let tgt = &env.planets[tgt_idx];
                let ships = (tgt.ships + 1.0).min(src.ships * 0.75).max(1.0);
                moves.push((src.id, nearest_target_angle(env, src_idx, tgt_idx), ships));
            }
        }
        moves
    }
}
