use crate::env::{OrbitEnv, StepCaches, CENTER, ROTATION_RADIUS_LIMIT};
use crate::rule_agents::{dist, nearest_target_angle, RuleAgent};
use rand::Rng;

// ─── helpers ───────────────────────────────────────────────────────────────

fn is_rotating(p: &crate::env::Planet) -> bool {
    if p.is_comet {
        return false;
    }
    let dx = p.init_x - CENTER;
    let dy = p.init_y - CENTER;
    let r = (dx * dx + dy * dy).sqrt();
    r + p.radius < ROTATION_RADIUS_LIMIT
}

fn is_neutral(p: &crate::env::Planet) -> bool {
    p.owner < 0
}

fn is_enemy_of(p: &crate::env::Planet, player: usize) -> bool {
    p.owner >= 0 && p.owner as usize != player
}

fn is_non_mine(p: &crate::env::Planet, player: usize) -> bool {
    p.owner != player as i32
}

fn is_static_target(p: &crate::env::Planet, player: usize) -> bool {
    is_non_mine(p, player) && (!is_rotating(p) || p.is_comet)
}

fn dist_to_center(p: &crate::env::Planet) -> f64 {
    let dx = p.x - CENTER;
    let dy = p.y - CENTER;
    dx * dx + dy * dy
}

fn bucket_frac(bucket: u32) -> f64 {
    match bucket {
        0 => 0.25,
        1 => 0.50,
        2 => 0.75,
        _ => 1.00,
    }
}

fn rand_bucket(choices: &[(u32, f64)]) -> u32 {
    let mut rng = rand::thread_rng();
    let r: f64 = rng.gen();
    let mut cumulative = 0.0;
    for &(bucket, prob) in choices {
        cumulative += prob;
        if r < cumulative {
            return bucket;
        }
    }
    choices.last().unwrap().0
}

fn inbound_enemy_ships(
    _env: &OrbitEnv,
    caches: &StepCaches,
    planet_idx: usize,
    player: usize,
) -> f64 {
    let counts = &caches.inbound[planet_idx];
    let total: u32 = counts[0] + counts[1] + counts[2] + counts[3] + counts[4];
    let friendly = if player < 4 { counts[player] } else { 0 };
    (total - friendly) as f64
}

#[allow(dead_code)]
fn inbound_friendly_ships(
    _env: &OrbitEnv,
    caches: &StepCaches,
    planet_idx: usize,
    player: usize,
) -> f64 {
    if player < 4 {
        caches.inbound[planet_idx][player] as f64
    } else {
        0.0
    }
}

// ─── Noop ──────────────────────────────────────────────────────────────────

pub struct Noop;

impl RuleAgent for Noop {
    fn act(
        &mut self,
        _env: &OrbitEnv,
        _player_id: i32,
        _caches: &StepCaches,
    ) -> Vec<(usize, f64, f64)> {
        Vec::new()
    }
}

// ─── NoopTerrible: 99% noop, 1% starter ───────────────────────────────────

pub struct NoopTerrible;

impl RuleAgent for NoopTerrible {
    fn act(
        &mut self,
        env: &OrbitEnv,
        player_id: i32,
        caches: &StepCaches,
    ) -> Vec<(usize, f64, f64)> {
        let mut rng = rand::thread_rng();
        if rng.gen::<f64>() < 0.01 {
            Starter { min_ships: 40.0 }.act(env, player_id, caches)
        } else {
            Vec::new()
        }
    }
}

// ─── Random ────────────────────────────────────────────────────────────────

pub struct Random;

impl RuleAgent for Random {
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
        let mut rng = rand::thread_rng();
        let mut moves = Vec::new();

        for &src_idx in &caches.mine[player] {
            let src = &env.planets[src_idx];
            if src.ships < 1.0 {
                continue;
            }
            if rng.gen::<f64>() < 0.5 {
                continue;
            }
            let targets: Vec<usize> = caches.enemy[player]
                .iter()
                .copied()
                .filter(|&t| {
                    let tgt = &env.planets[t];
                    dist(src.x, src.y, tgt.x, tgt.y) > src.radius + tgt.radius + 0.5
                })
                .collect();
            if targets.is_empty() {
                continue;
            }
            let tgt_idx = targets[rng.gen_range(0..targets.len())];
            let bucket = rng.gen_range(0..4u32);
            let ships = (src.ships * bucket_frac(bucket)).floor().max(1.0);
            let angle = nearest_target_angle(env, src_idx, tgt_idx);
            moves.push((src.id, angle, ships));
        }
        moves
    }
}

// ─── Starter (with configurable min_ships) ─────────────────────────────────

pub struct Starter {
    pub min_ships: f64,
}

impl RuleAgent for Starter {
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
            if src.ships < self.min_ships {
                continue;
            }
            let mut best: Option<(usize, f64)> = None;
            for &tgt_idx in &caches.enemy[player] {
                let tgt = &env.planets[tgt_idx];
                if !is_static_target(tgt, player) {
                    continue;
                }
                let d = dist(src.x, src.y, tgt.x, tgt.y);
                if best.map(|(_, bd)| d < bd).unwrap_or(true) {
                    best = Some((tgt_idx, d));
                }
            }
            if let Some((tgt_idx, _)) = best {
                let angle = nearest_target_angle(env, src_idx, tgt_idx);
                moves.push((src.id, angle, src.ships));
            }
        }
        moves
    }
}

// ─── RandStarter: P(starter) blend ─────────────────────────────────────────

pub struct RandStarter {
    pub starter_prob: f64,
}

impl RuleAgent for RandStarter {
    fn act(
        &mut self,
        env: &OrbitEnv,
        player_id: i32,
        caches: &StepCaches,
    ) -> Vec<(usize, f64, f64)> {
        let mut rng = rand::thread_rng();
        if rng.gen::<f64>() < self.starter_prob {
            Starter { min_ships: 40.0 }.act(env, player_id, caches)
        } else {
            Random.act(env, player_id, caches)
        }
    }
}

// ─── FarthestTarget ────────────────────────────────────────────────────────

pub struct FarthestTarget;

impl RuleAgent for FarthestTarget {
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
            if src.ships < 1.0 {
                continue;
            }
            let mut best: Option<(usize, f64)> = None;
            for &tgt_idx in &caches.enemy[player] {
                let tgt = &env.planets[tgt_idx];
                let d = dist(src.x, src.y, tgt.x, tgt.y);
                if best.map(|(_, bd)| d > bd).unwrap_or(true) {
                    best = Some((tgt_idx, d));
                }
            }
            if let Some((tgt_idx, _)) = best {
                let angle = nearest_target_angle(env, src_idx, tgt_idx);
                moves.push((src.id, angle, src.ships));
            }
        }
        moves
    }
}

// ─── WeakestSource ─────────────────────────────────────────────────────────

pub struct WeakestSource;

impl RuleAgent for WeakestSource {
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
        let mine = &caches.mine[player];
        if mine.is_empty() {
            return Vec::new();
        }

        let src_idx = *mine
            .iter()
            .filter(|&&i| env.planets[i].ships >= 1.0)
            .min_by(|&&a, &&b| {
                env.planets[a]
                    .ships
                    .partial_cmp(&env.planets[b].ships)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(&mine[0]);

        let src = &env.planets[src_idx];
        if src.ships < 1.0 {
            return Vec::new();
        }

        let mut best: Option<(usize, f64)> = None;
        for &tgt_idx in &caches.enemy[player] {
            let tgt = &env.planets[tgt_idx];
            let d = dist(src.x, src.y, tgt.x, tgt.y);
            if best.map(|(_, bd)| d < bd).unwrap_or(true) {
                best = Some((tgt_idx, d));
            }
        }
        if let Some((tgt_idx, _)) = best {
            let angle = nearest_target_angle(env, src_idx, tgt_idx);
            vec![(src.id, angle, src.ships)]
        } else {
            Vec::new()
        }
    }
}

// ─── StrongestEnemySuicide ─────────────────────────────────────────────────

pub struct StrongestEnemySuicide;

impl RuleAgent for StrongestEnemySuicide {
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

        let strongest = caches.enemy[player]
            .iter()
            .copied()
            .filter(|&i| is_enemy_of(&env.planets[i], player))
            .max_by(|&a, &b| {
                env.planets[a]
                    .ships
                    .partial_cmp(&env.planets[b].ships)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

        let Some(tgt_idx) = strongest else {
            return Vec::new();
        };

        let mut moves = Vec::new();
        for &src_idx in &caches.mine[player] {
            let src = &env.planets[src_idx];
            if src.ships < 1.0 {
                continue;
            }
            let angle = nearest_target_angle(env, src_idx, tgt_idx);
            moves.push((src.id, angle, src.ships));
        }
        moves
    }
}

// ─── CenterObsessed ───────────────────────────────────────────────────────

pub struct CenterObsessed;

impl RuleAgent for CenterObsessed {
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

        let closest_to_center = caches.enemy[player].iter().copied().min_by(|&a, &b| {
            dist_to_center(&env.planets[a])
                .partial_cmp(&dist_to_center(&env.planets[b]))
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let Some(tgt_idx) = closest_to_center else {
            return Vec::new();
        };

        let mut moves = Vec::new();
        for &src_idx in &caches.mine[player] {
            let src = &env.planets[src_idx];
            if src.ships < 1.0 {
                continue;
            }
            let angle = nearest_target_angle(env, src_idx, tgt_idx);
            moves.push((src.id, angle, src.ships * 0.25));
        }
        moves
    }
}

// ─── EdgeObsessed ──────────────────────────────────────────────────────────

pub struct EdgeObsessed;

impl RuleAgent for EdgeObsessed {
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
            if src.ships < 1.0 {
                continue;
            }
            let best = caches.enemy[player].iter().copied().max_by(|&a, &b| {
                dist_to_center(&env.planets[a])
                    .partial_cmp(&dist_to_center(&env.planets[b]))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            if let Some(tgt_idx) = best {
                let angle = nearest_target_angle(env, src_idx, tgt_idx);
                moves.push((src.id, angle, src.ships * 0.25));
            }
        }
        moves
    }
}

// ─── OneShipNeutral ────────────────────────────────────────────────────────

pub struct OneShipNeutral;

impl RuleAgent for OneShipNeutral {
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
            if src.ships < 1.0 {
                continue;
            }
            let best = caches.enemy[player]
                .iter()
                .copied()
                .filter(|&i| {
                    is_neutral(&env.planets[i]) && is_static_target(&env.planets[i], player)
                })
                .min_by(|&a, &b| {
                    let da = dist(src.x, src.y, env.planets[a].x, env.planets[a].y);
                    let db = dist(src.x, src.y, env.planets[b].x, env.planets[b].y);
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                });
            if let Some(tgt_idx) = best {
                let angle = nearest_target_angle(env, src_idx, tgt_idx);
                moves.push((src.id, angle, src.ships * 0.25));
            }
        }
        moves
    }
}

// ─── OneShipEnemy ──────────────────────────────────────────────────────────

pub struct OneShipEnemy;

impl RuleAgent for OneShipEnemy {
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
            if src.ships < 1.0 {
                continue;
            }
            let best = caches.enemy[player]
                .iter()
                .copied()
                .filter(|&i| is_enemy_of(&env.planets[i], player))
                .min_by(|&a, &b| {
                    let da = dist(src.x, src.y, env.planets[a].x, env.planets[a].y);
                    let db = dist(src.x, src.y, env.planets[b].x, env.planets[b].y);
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                });
            if let Some(tgt_idx) = best {
                let angle = nearest_target_angle(env, src_idx, tgt_idx);
                moves.push((src.id, angle, src.ships * 0.25));
            }
        }
        moves
    }
}

// ─── Opener ────────────────────────────────────────────────────────────────

pub struct Opener;

impl RuleAgent for Opener {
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

        let mut best: Option<(f64, usize, usize, f64)> = None; // (dist, src, tgt, ships)

        for &src_idx in &caches.mine[player] {
            let src = &env.planets[src_idx];
            if src.ships < 1.0 {
                continue;
            }
            for &tgt_idx in &caches.enemy[player] {
                let tgt = &env.planets[tgt_idx];
                if !is_neutral(tgt) || !is_static_target(tgt, player) {
                    continue;
                }
                let desired = (tgt.ships as i64) - 1;
                if desired <= 0 {
                    continue;
                }
                // Check if any bucket fraction gives exactly desired ships
                let mut found_ships: Option<f64> = None;
                for bucket in 0..4u32 {
                    let sent = (src.ships * bucket_frac(bucket)).floor() as i64;
                    if sent == desired {
                        found_ships = Some(sent as f64);
                        break;
                    }
                }
                if let Some(ships) = found_ships {
                    let d = dist(src.x, src.y, tgt.x, tgt.y);
                    if best.map(|(bd, _, _, _)| d < bd).unwrap_or(true) {
                        best = Some((d, src_idx, tgt_idx, ships));
                    }
                }
            }
        }

        if let Some((_, src_idx, tgt_idx, ships)) = best {
            let angle = nearest_target_angle(env, src_idx, tgt_idx);
            vec![(env.planets[src_idx].id, angle, ships)]
        } else {
            Vec::new()
        }
    }
}

// ─── OneMorePlanetShuttle ──────────────────────────────────────────────────

pub struct OneMorePlanetShuttle;

impl RuleAgent for OneMorePlanetShuttle {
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
        let mine = &caches.mine[player];
        let n_owned = mine.len();

        if n_owned == 0 || n_owned >= 3 {
            return Vec::new();
        }

        // Find strongest launchable source
        let src_idx = match mine
            .iter()
            .copied()
            .filter(|&i| env.planets[i].ships >= 1.0)
            .max_by(|&a, &b| {
                env.planets[a]
                    .ships
                    .partial_cmp(&env.planets[b].ships)
                    .unwrap_or(std::cmp::Ordering::Equal)
            }) {
            Some(i) => i,
            None => return Vec::new(),
        };
        let src = &env.planets[src_idx];

        if n_owned == 1 {
            // Attack nearest neutral/static
            let best = caches.enemy[player]
                .iter()
                .copied()
                .filter(|&i| {
                    is_neutral(&env.planets[i]) && is_static_target(&env.planets[i], player)
                })
                .min_by(|&a, &b| {
                    let da = dist(src.x, src.y, env.planets[a].x, env.planets[a].y);
                    let db = dist(src.x, src.y, env.planets[b].x, env.planets[b].y);
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                });
            if let Some(tgt_idx) = best {
                let angle = nearest_target_angle(env, src_idx, tgt_idx);
                return vec![(src.id, angle, src.ships)];
            }
        } else {
            // 2 owned: shuttle from stronger to weaker
            let tgt_idx = mine
                .iter()
                .copied()
                .filter(|&i| i != src_idx)
                .min_by(|&a, &b| {
                    env.planets[a]
                        .ships
                        .partial_cmp(&env.planets[b].ships)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
            if let Some(tgt_idx) = tgt_idx {
                let angle = nearest_target_angle(env, src_idx, tgt_idx);
                return vec![(src.id, angle, src.ships * 0.25)];
            }
        }
        Vec::new()
    }
}

// ─── GreedyNeutralStarter ──────────────────────────────────────────────────

pub struct GreedyNeutralStarter;

impl RuleAgent for GreedyNeutralStarter {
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
        let mut rng = rand::thread_rng();
        let min_ships: f64 = rng.gen_range(35.0..75.0);
        let bucket = rand_bucket(&[(2, 0.35), (3, 0.65)]);
        let mut moves = Vec::new();

        for &src_idx in &caches.mine[player] {
            let src = &env.planets[src_idx];
            if src.ships < min_ships {
                continue;
            }
            let mut best: Option<(usize, f64)> = None;
            for &tgt_idx in &caches.enemy[player] {
                let tgt = &env.planets[tgt_idx];
                if !is_neutral(tgt) || !is_static_target(tgt, player) {
                    continue;
                }
                let d = dist(src.x, src.y, tgt.x, tgt.y);
                let score = 1.25 * tgt.production
                    - 0.30 * tgt.ships
                    - 0.35 * d * d / 2500.0 // normalize dist_sq roughly
                    + rng.gen_range(-0.03..0.03);
                if best.map(|(_, bs)| score > bs).unwrap_or(true) {
                    best = Some((tgt_idx, score));
                }
            }
            if let Some((tgt_idx, _)) = best {
                let angle = nearest_target_angle(env, src_idx, tgt_idx);
                let ships = (src.ships * bucket_frac(bucket)).floor().max(1.0);
                moves.push((src.id, angle, ships));
            }
        }
        moves
    }
}

// ─── HighProdStarter ───────────────────────────────────────────────────────

pub struct HighProdStarter;

impl RuleAgent for HighProdStarter {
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
        let mut rng = rand::thread_rng();
        let min_ships: f64 = rng.gen_range(50.0..130.0);

        let total_prod: f64 = env
            .planets
            .iter()
            .map(|p| p.production)
            .sum::<f64>()
            .max(1.0);
        let mut moves = Vec::new();

        for &src_idx in &caches.mine[player] {
            let src = &env.planets[src_idx];
            if src.ships < min_ships {
                continue;
            }
            let mut best: Option<(usize, f64)> = None;
            for &tgt_idx in &caches.enemy[player] {
                let tgt = &env.planets[tgt_idx];
                let d = dist(src.x, src.y, tgt.x, tgt.y);
                let prod_share = tgt.production / total_prod;
                let score = 1.80 * prod_share + 1.20 * tgt.production - 0.15 * d * d / 2500.0;
                if best.map(|(_, bs)| score > bs).unwrap_or(true) {
                    best = Some((tgt_idx, score));
                }
            }
            if let Some((tgt_idx, _)) = best {
                let angle = nearest_target_angle(env, src_idx, tgt_idx);
                moves.push((src.id, angle, src.ships));
            }
        }
        moves
    }
}

// ─── SafeReserveStarter ────────────────────────────────────────────────────

pub struct SafeReserveStarter;

impl RuleAgent for SafeReserveStarter {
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
        let mut rng = rand::thread_rng();
        let min_ships: f64 = rng.gen_range(90.0..180.0);
        let bucket = rand_bucket(&[(1, 0.55), (2, 0.45)]);
        let mut moves = Vec::new();

        for &src_idx in &caches.mine[player] {
            let src = &env.planets[src_idx];
            if src.ships < min_ships {
                continue;
            }
            let mut best: Option<(usize, f64)> = None;
            for &tgt_idx in &caches.enemy[player] {
                let tgt = &env.planets[tgt_idx];
                if !is_neutral(tgt) || !is_static_target(tgt, player) {
                    continue;
                }
                let d = dist(src.x, src.y, tgt.x, tgt.y);
                let score = 0.90 * tgt.production - 0.70 * d * d / 2500.0;
                if best.map(|(_, bs)| score > bs).unwrap_or(true) {
                    best = Some((tgt_idx, score));
                }
            }
            if let Some((tgt_idx, _)) = best {
                let angle = nearest_target_angle(env, src_idx, tgt_idx);
                let ships = (src.ships * bucket_frac(bucket)).floor().max(1.0);
                moves.push((src.id, angle, ships));
            }
        }
        moves
    }
}

// ─── MultiSourceFocusStarter ───────────────────────────────────────────────

pub struct MultiSourceFocusStarter;

impl RuleAgent for MultiSourceFocusStarter {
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
        let mut rng = rand::thread_rng();
        let min_ships: f64 = rng.gen_range(45.0..110.0);

        // Pick one best global target
        let best_target = caches.enemy[player]
            .iter()
            .copied()
            .filter(|&i| {
                let p = &env.planets[i];
                is_static_target(p, player) && (is_neutral(p) || true)
            })
            .max_by(|&a, &b| {
                let pa = &env.planets[a];
                let pb = &env.planets[b];
                let sa = 1.50 * pa.production - 0.20 * pa.ships;
                let sb = 1.50 * pb.production - 0.20 * pb.ships;
                sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
            });

        let Some(tgt_idx) = best_target else {
            return Vec::new();
        };

        let mut moves = Vec::new();
        for &src_idx in &caches.mine[player] {
            let src = &env.planets[src_idx];
            if src.ships < min_ships {
                continue;
            }
            let angle = nearest_target_angle(env, src_idx, tgt_idx);
            moves.push((src.id, angle, src.ships));
        }
        moves
    }
}

// ─── AntiStarterDefender ──────────────────────────────────────────────────

pub struct AntiStarterDefender;

impl RuleAgent for AntiStarterDefender {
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
        let mut rng = rand::thread_rng();
        let min_ships: f64 = rng.gen_range(70.0..180.0);
        let bucket = rand_bucket(&[(0, 0.45), (1, 0.40), (2, 0.15)]);
        let pressure_threshold: f64 = rng.gen_range(1.0..6.0);

        let mut moves = Vec::new();
        for &src_idx in &caches.mine[player] {
            let src = &env.planets[src_idx];
            if src.ships < min_ships {
                continue;
            }
            // Target: own planets under enemy inbound pressure
            let mut best: Option<(usize, f64)> = None;
            for &tgt_idx in &caches.mine[player] {
                if tgt_idx == src_idx {
                    continue;
                }
                let enemy_in = inbound_enemy_ships(env, caches, tgt_idx, player);
                if enemy_in < pressure_threshold {
                    continue;
                }
                let d = dist(src.x, src.y, env.planets[tgt_idx].x, env.planets[tgt_idx].y);
                let score = 1.60 * enemy_in - 0.30 * d * d / 2500.0;
                if best.map(|(_, bs)| score > bs).unwrap_or(true) {
                    best = Some((tgt_idx, score));
                }
            }
            if let Some((tgt_idx, _)) = best {
                let angle = nearest_target_angle(env, src_idx, tgt_idx);
                let ships = (src.ships * bucket_frac(bucket)).floor().max(1.0);
                moves.push((src.id, angle, ships));
            }
        }
        moves
    }
}

// ─── AntiNeutralRusher ─────────────────────────────────────────────────────

pub struct AntiNeutralRusher;

impl RuleAgent for AntiNeutralRusher {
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
        let mut rng = rand::thread_rng();
        let min_ships: f64 = rng.gen_range(45.0..120.0);
        let bucket = rand_bucket(&[(2, 0.25), (3, 0.75)]);
        let mut moves = Vec::new();

        for &src_idx in &caches.mine[player] {
            let src = &env.planets[src_idx];
            if src.ships < min_ships {
                continue;
            }
            let mut best: Option<(usize, f64)> = None;
            for &tgt_idx in &caches.enemy[player] {
                let tgt = &env.planets[tgt_idx];
                if !is_enemy_of(tgt, player) {
                    continue;
                }
                let d = dist(src.x, src.y, tgt.x, tgt.y);
                let enemy_in = inbound_enemy_ships(env, caches, tgt_idx, player);
                let score = 1.10 * tgt.production + 0.70 * enemy_in - 0.45 * d * d / 2500.0;
                if best.map(|(_, bs)| score > bs).unwrap_or(true) {
                    best = Some((tgt_idx, score));
                }
            }
            if let Some((tgt_idx, _)) = best {
                let angle = nearest_target_angle(env, src_idx, tgt_idx);
                let ships = (src.ships * bucket_frac(bucket)).floor().max(1.0);
                moves.push((src.id, angle, ships));
            }
        }
        moves
    }
}

// ─── TrapWeakSource ────────────────────────────────────────────────────────

pub struct TrapWeakSource;

impl RuleAgent for TrapWeakSource {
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
        let mut rng = rand::thread_rng();
        let lo: f64 = rng.gen_range(25.0..45.0);
        let hi: f64 = rng.gen_range(90.0..160.0);
        let bucket = rand_bucket(&[(0, 0.75), (1, 0.25)]);
        let mut moves = Vec::new();

        for &src_idx in &caches.mine[player] {
            let src = &env.planets[src_idx];
            if src.ships < lo || src.ships > hi {
                continue;
            }
            let mut best: Option<(usize, f64)> = None;
            for &tgt_idx in &caches.enemy[player] {
                let tgt = &env.planets[tgt_idx];
                let d = dist(src.x, src.y, tgt.x, tgt.y);
                let score = -0.90 * d * d / 2500.0 + 0.35 * tgt.production;
                if best.map(|(_, bs)| score > bs).unwrap_or(true) {
                    best = Some((tgt_idx, score));
                }
            }
            if let Some((tgt_idx, _)) = best {
                let angle = nearest_target_angle(env, src_idx, tgt_idx);
                let ships = (src.ships * bucket_frac(bucket)).floor().max(1.0);
                moves.push((src.id, angle, ships));
            }
        }
        moves
    }
}

// ─── CenterController ──────────────────────────────────────────────────────

pub struct CenterController;

impl RuleAgent for CenterController {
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
        let mut rng = rand::thread_rng();
        let min_ships: f64 = rng.gen_range(40.0..140.0);
        let bucket = rand_bucket(&[(1, 0.25), (2, 0.35), (3, 0.40)]);
        let mut moves = Vec::new();

        for &src_idx in &caches.mine[player] {
            let src = &env.planets[src_idx];
            if src.ships < min_ships {
                continue;
            }
            let mut best: Option<(usize, f64)> = None;
            for &tgt_idx in &caches.enemy[player] {
                let tgt = &env.planets[tgt_idx];
                let d = dist(src.x, src.y, tgt.x, tgt.y);
                let dtc = dist_to_center(tgt);
                let score = -1.20 * dtc / 2500.0 - 0.20 * d * d / 2500.0 + 0.55 * tgt.production;
                if best.map(|(_, bs)| score > bs).unwrap_or(true) {
                    best = Some((tgt_idx, score));
                }
            }
            if let Some((tgt_idx, _)) = best {
                let angle = nearest_target_angle(env, src_idx, tgt_idx);
                let ships = (src.ships * bucket_frac(bucket)).floor().max(1.0);
                moves.push((src.id, angle, ships));
            }
        }
        moves
    }
}

// ─── EdgeRaider ────────────────────────────────────────────────────────────

pub struct EdgeRaider;

impl RuleAgent for EdgeRaider {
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
        let mut rng = rand::thread_rng();
        let min_ships: f64 = rng.gen_range(35.0..130.0);
        let bucket = rand_bucket(&[(0, 0.45), (1, 0.25), (3, 0.30)]);
        let mut moves = Vec::new();

        for &src_idx in &caches.mine[player] {
            let src = &env.planets[src_idx];
            if src.ships < min_ships {
                continue;
            }
            let mut best: Option<(usize, f64)> = None;
            for &tgt_idx in &caches.enemy[player] {
                let tgt = &env.planets[tgt_idx];
                let d = dist(src.x, src.y, tgt.x, tgt.y);
                let dtc = dist_to_center(tgt);
                let score = 1.30 * dtc / 2500.0 + 0.45 * tgt.production - 0.05 * d * d / 2500.0;
                if best.map(|(_, bs)| score > bs).unwrap_or(true) {
                    best = Some((tgt_idx, score));
                }
            }
            if let Some((tgt_idx, _)) = best {
                let angle = nearest_target_angle(env, src_idx, tgt_idx);
                let ships = (src.ships * bucket_frac(bucket)).floor().max(1.0);
                moves.push((src.id, angle, ships));
            }
        }
        moves
    }
}

// ─── PressureBalancer ──────────────────────────────────────────────────────

pub struct PressureBalancer;

impl RuleAgent for PressureBalancer {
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
        let mut rng = rand::thread_rng();
        let min_ships: f64 = rng.gen_range(40.0..150.0);

        // Determine advantage state
        let my_ships = caches.ships_per[player];
        let my_prod = caches.prod_per[player];
        let total_ships: f64 = caches.ships_per.iter().sum::<f64>().max(1.0);
        let total_prod: f64 = caches.prod_per.iter().sum::<f64>().max(1.0);
        let ship_share = my_ships / total_ships;
        let prod_share = my_prod / total_prod;

        let ahead =
            ship_share > rng.gen_range(0.30..0.40) || prod_share > rng.gen_range(0.30..0.45);
        let behind = ship_share < rng.gen_range(0.15..0.25);

        let mut moves = Vec::new();
        for &src_idx in &caches.mine[player] {
            let src = &env.planets[src_idx];
            if src.ships < min_ships {
                continue;
            }

            let mut best: Option<(usize, f64)> = None;
            for &tgt_idx in &caches.enemy[player] {
                let tgt = &env.planets[tgt_idx];
                let d = dist(src.x, src.y, tgt.x, tgt.y);

                let eligible = if ahead {
                    is_enemy_of(tgt, player)
                } else if behind {
                    is_neutral(tgt) && is_static_target(tgt, player)
                } else {
                    true // non_mine
                };
                if !eligible {
                    continue;
                }

                let enemy_in = inbound_enemy_ships(env, caches, tgt_idx, player);
                let score = if ahead {
                    1.10 * tgt.production + 0.65 * enemy_in - 0.35 * d * d / 2500.0
                } else if behind {
                    1.25 * tgt.production - 0.55 * d * d / 2500.0
                } else {
                    0.75 * tgt.production - 0.35 * d * d / 2500.0 + rng.gen_range(-0.05..0.05)
                };

                if best.map(|(_, bs)| score > bs).unwrap_or(true) {
                    best = Some((tgt_idx, score));
                }
            }

            if let Some((tgt_idx, _)) = best {
                let angle = nearest_target_angle(env, src_idx, tgt_idx);
                let bucket = if ahead {
                    3
                } else if behind {
                    1
                } else {
                    rng.gen_range(0..4u32)
                };
                let ships = (src.ships * bucket_frac(bucket)).floor().max(1.0);
                moves.push((src.id, angle, ships));
            }
        }
        moves
    }
}
