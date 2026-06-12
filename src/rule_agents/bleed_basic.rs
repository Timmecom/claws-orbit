use std::cmp::Ordering;

use crate::env::{OrbitEnv, StepCaches, SHIP_SPEED};
use crate::rule_agents::{
    cmp_desc_eps, cmp_planet_canonical, dist, safe_intercept_angle, RuleAgent,
};

const SAFETY_HORIZON: f64 = 25.0;
const MIN_ATTACK_LAUNCH: f64 = 4.0;
const MIN_DEFENSE_LAUNCH: f64 = 1.0;
const MAX_ACTIONS: usize = 8;

#[derive(Clone, Debug)]
struct SourceBudget {
    idx: usize,
    locked: f64,
    free: f64,
}

#[derive(Clone, Debug)]
struct Candidate {
    source_idx: usize,
    target_idx: usize,
    ships: f64,
    angle: f64,
    score: f64,
    emergency: bool,
}

pub struct BleedBasic;

impl RuleAgent for BleedBasic {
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

        let mut budgets: Vec<SourceBudget> = mine
            .iter()
            .map(|&idx| {
                let p = &env.planets[idx];
                let reserve = latent_reserve(env, player, idx);
                SourceBudget {
                    idx,
                    locked: reserve.min(p.ships).max(0.0),
                    free: (p.ships - reserve).max(0.0),
                }
            })
            .collect();

        let mut emergency = defense_candidates(env, player, mine, &budgets, true);
        let mut candidates = defense_candidates(env, player, mine, &budgets, false);
        candidates.extend(expansion_candidates(env, player, caches, &budgets));
        candidates.extend(enemy_candidates(env, player, caches, &budgets));

        emergency.sort_by(|a, b| sort_candidate(env, player, a, b));
        candidates.sort_by(|a, b| sort_candidate(env, player, a, b));
        emergency.extend(candidates);

        let mut out = Vec::new();
        let mut used_targets = Vec::new();
        for c in emergency {
            if out.len() >= MAX_ACTIONS {
                break;
            }
            if !c.emergency && (c.score <= 0.0 || used_targets.contains(&c.target_idx)) {
                continue;
            }
            let Some(b) = budgets.iter_mut().find(|b| b.idx == c.source_idx) else {
                continue;
            };
            let spendable = if c.emergency {
                b.locked + b.free
            } else {
                b.free
            };
            if spendable + 1e-6 < c.ships {
                continue;
            }
            let ships = c.ships.floor().max(1.0);
            let Some((angle, _)) = safe_intercept_angle(env, c.source_idx, c.target_idx, ships)
            else {
                continue;
            };
            if c.emergency {
                let from_free = b.free.min(c.ships);
                b.free -= from_free;
                b.locked = (b.locked - (c.ships - from_free)).max(0.0);
            } else {
                b.free -= c.ships;
            }
            used_targets.push(c.target_idx);
            out.push((env.planets[c.source_idx].id, angle, ships));
        }
        out
    }
}

fn sort_candidate(env: &OrbitEnv, player: usize, a: &Candidate, b: &Candidate) -> Ordering {
    b.emergency
        .cmp(&a.emergency)
        .then_with(|| cmp_desc_eps(a.score, b.score, 1.0e-9))
        .then_with(|| cmp_planet_canonical(env, player, a.target_idx, b.target_idx))
        .then_with(|| cmp_planet_canonical(env, player, a.source_idx, b.source_idx))
        .then_with(|| cmp_desc_eps(a.ships, b.ships, 1.0e-9))
}

fn latent_reserve(env: &OrbitEnv, player: usize, source_idx: usize) -> f64 {
    let src = &env.planets[source_idx];
    let base: f64 = if src.production >= 4.0 {
        12.0
    } else if src.production >= 2.0 {
        7.0
    } else {
        3.0
    };
    let threat = env
        .planets
        .iter()
        .filter(|p| p.owner >= 0 && p.owner != player as i32)
        .filter_map(|e| {
            let eta = dist(e.x, e.y, src.x, src.y) / SHIP_SPEED;
            if eta <= 12.0 {
                Some((e.ships * 0.20).min(30.0))
            } else if eta <= 18.0 {
                Some((e.ships * 0.12).min(18.0))
            } else {
                None
            }
        })
        .fold(0.0_f64, f64::max);
    base.max(threat)
}

fn incoming_need(env: &OrbitEnv, player: usize, target_idx: usize, horizon: f64) -> f64 {
    let target = &env.planets[target_idx];
    let incoming: f64 = env
        .fleets
        .iter()
        .filter(|f| f.owner >= 0 && f.owner != player as i32)
        .filter(|f| {
            let along = (target.x - f.x) * f.angle.cos() + (target.y - f.y) * f.angle.sin();
            along >= 0.0 && along / SHIP_SPEED <= horizon
        })
        .filter(|f| {
            let end_x = f.x + f.angle.cos() * dist(f.x, f.y, target.x, target.y);
            let end_y = f.y + f.angle.sin() * dist(f.x, f.y, target.x, target.y);
            dist(end_x, end_y, target.x, target.y) <= target.radius + SHIP_SPEED
        })
        .map(|f| f.ships)
        .sum();
    (incoming - (target.ships + target.production * horizon.min(SAFETY_HORIZON))).max(0.0)
}

fn defense_candidates(
    env: &OrbitEnv,
    player: usize,
    mine: &[usize],
    budgets: &[SourceBudget],
    emergency_only: bool,
) -> Vec<Candidate> {
    let mut out = Vec::new();
    for &target_idx in mine {
        let need = incoming_need(
            env,
            player,
            target_idx,
            if emergency_only { 8.0 } else { SAFETY_HORIZON },
        );
        if need <= 0.0 {
            continue;
        }
        for b in budgets {
            if b.idx == target_idx {
                continue;
            }
            let src = &env.planets[b.idx];
            let tgt = &env.planets[target_idx];
            let eta = dist(src.x, src.y, tgt.x, tgt.y) / SHIP_SPEED;
            if eta > SAFETY_HORIZON {
                continue;
            }
            let ships = (need + 1.0).min((b.locked + b.free).max(0.0));
            if ships < MIN_DEFENSE_LAUNCH {
                continue;
            }
            let Some((angle, _)) = safe_intercept_angle(env, b.idx, target_idx, ships) else {
                continue;
            };
            out.push(Candidate {
                source_idx: b.idx,
                target_idx,
                ships,
                angle,
                score: 10_000.0 + tgt.production * 50.0 - eta,
                emergency: emergency_only,
            });
        }
    }
    out
}

fn expansion_candidates(
    env: &OrbitEnv,
    player: usize,
    caches: &StepCaches,
    budgets: &[SourceBudget],
) -> Vec<Candidate> {
    let mut out = Vec::new();
    for &target_idx in &caches.enemy[player] {
        let tgt = &env.planets[target_idx];
        if tgt.owner >= 0 {
            continue;
        }
        for b in budgets {
            if b.free < MIN_ATTACK_LAUNCH {
                continue;
            }
            let src = &env.planets[b.idx];
            let eta = dist(src.x, src.y, tgt.x, tgt.y) / SHIP_SPEED;
            let cost = tgt.ships + tgt.production * eta + 1.0;
            let ships = cost.min(b.free);
            if ships < MIN_ATTACK_LAUNCH || ships + 0.5 < cost {
                continue;
            }
            let Some((angle, _)) = safe_intercept_angle(env, b.idx, target_idx, ships) else {
                continue;
            };
            let score =
                tgt.production * 90.0 + position_value(tgt.x, tgt.y) - ships * 1.2 - eta * 0.8;
            out.push(Candidate {
                source_idx: b.idx,
                target_idx,
                ships,
                angle,
                score,
                emergency: false,
            });
        }
    }
    out
}

fn enemy_candidates(
    env: &OrbitEnv,
    player: usize,
    caches: &StepCaches,
    budgets: &[SourceBudget],
) -> Vec<Candidate> {
    let mut out = Vec::new();
    for &target_idx in &caches.enemy[player] {
        let tgt = &env.planets[target_idx];
        if tgt.owner < 0 {
            continue;
        }
        for b in budgets {
            if b.free < MIN_ATTACK_LAUNCH {
                continue;
            }
            let src = &env.planets[b.idx];
            let eta = dist(src.x, src.y, tgt.x, tgt.y) / SHIP_SPEED;
            let cost = tgt.ships + tgt.production * eta + 2.0;
            let ships = cost.min(b.free);
            if ships < MIN_ATTACK_LAUNCH || ships + 0.5 < cost {
                continue;
            }
            let Some((angle, _)) = safe_intercept_angle(env, b.idx, target_idx, ships) else {
                continue;
            };
            let score = tgt.production * 130.0 + tgt.ships * 0.35 + position_value(tgt.x, tgt.y)
                - ships * 1.25
                - eta;
            out.push(Candidate {
                source_idx: b.idx,
                target_idx,
                ships,
                angle,
                score,
                emergency: false,
            });
        }
    }
    out
}

fn position_value(x: f64, y: f64) -> f64 {
    (30.0 - dist(x, y, 50.0, 50.0) * 0.25).max(0.0)
}
