use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use crate::env::{
    OrbitEnv, Planet, StepCaches, CENTER, EPISODE_STEPS, MAX_PLANETS, SHIP_SPEED, SUN_RADIUS,
};
use crate::rule_agents::{dist, fleet_speed, lead_target_angle, point_segment_dist_sq, RuleAgent};

const IMMEDIATE_DEFENSE_HORIZON: i32 = 8;
const SAFETY_HORIZON: i32 = 60;
const SOURCE_SAFETY_HORIZON: i32 = 35;
const OPENING_WINDOW: usize = 30;
const ENDGAME_WINDOW: usize = 60;
const MIN_ATTACK_LAUNCH: f64 = 4.0;
const MIN_DEFENSE_LAUNCH: f64 = 1.0;
const HAMMER_STACK_MIN: f64 = 60.0;
const GROWING_HAMMER_STACK_MIN: f64 = 38.0;
const HAMMER_ETA_TO_HIGH_VALUE: f64 = 18.0;
const COUNTER_HAMMER_BONUS: f64 = 135.0;
const OPENING_PRIORITY_BONUS: f64 = 85.0;
const FOUNDATION_ANCHOR_BONUS: f64 = 180.0;
const ENEMY_RECAPTURE_BONUS: f64 = 140.0;
const ENEMY_FRESH_GAIN_BONUS: f64 = 90.0;

#[derive(Clone, Debug)]
struct Safety {
    loss_turn: Option<i32>,
    deficit: f64,
    defense_need: f64,
    importance: f64,
    abandon_ok: bool,
}

#[derive(Clone, Debug)]
struct Surplus {
    locked: f64,
    elastic: f64,
    free: f64,
}

#[derive(Clone, Debug)]
struct Candidate {
    kind: CandidateKind,
    source_idx: usize,
    target_idx: usize,
    ships: f64,
    angle: f64,
    eta: f64,
    score: f64,
    uses_elastic: bool,
    locked_fraction: f64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum CandidateKind {
    Defense,
    ImmediateDefense,
    Neutral,
    OpeningPriorityNeutral,
    FoundationAnchor,
    Enemy,
    HardRecapture,
    FreshEnemyGain,
    CounterHammer,
    Endgame,
}

pub struct BleedAdvanced;

impl RuleAgent for BleedAdvanced {
    fn act(&self, env: &OrbitEnv, player_id: i32, caches: &StepCaches) -> Vec<(usize, f64, f64)> {
        if player_id < 0 || player_id as usize >= env.num_agents {
            return Vec::new();
        }
        let player = player_id as usize;
        let mine = &caches.mine[player];
        if mine.is_empty() {
            return Vec::new();
        }

        let incoming = build_incoming(env);
        let safety = project_safety(env, player_id, mine, &incoming);
        let surplus = build_surplus(env, mine, &safety);
        let board_mode = classify_board(env, player_id);

        let mut emergency =
            emergency_defense_candidates(env, player_id, mine, &incoming, &safety, &surplus);
        let mut candidates = Vec::with_capacity(256);
        candidates.append(&mut defense_candidates(
            env, player_id, mine, &incoming, &safety, &surplus,
        ));
        candidates.append(&mut neutral_candidates(
            env, player_id, mine, caches, &safety, &surplus, board_mode,
        ));
        candidates.append(&mut enemy_candidates(
            env, player_id, mine, caches, &safety, &surplus, board_mode,
        ));
        candidates.append(&mut hammer_candidates(
            env, player_id, mine, caches, &safety, &surplus,
        ));
        candidates.append(&mut endgame_candidates(
            env, player_id, mine, caches, &safety, &surplus,
        ));

        select_candidates(
            env,
            player_id,
            emergency.as_mut_slice(),
            candidates,
            &safety,
            &surplus,
        )
    }
}

fn build_incoming(env: &OrbitEnv) -> Vec<Vec<(i32, i32, f64)>> {
    let mut incoming = vec![Vec::new(); env.planets.len()];
    for f in &env.fleets {
        let speed = fleet_speed(f.ships);
        let mut best: Option<(usize, i32)> = None;
        for (idx, p) in env.planets.iter().enumerate() {
            if p.id == f.from_planet_id {
                continue;
            }
            let eta = (dist(f.x, f.y, p.x, p.y) / speed).ceil() as i32;
            if eta < 1 || eta > SAFETY_HORIZON + 40 {
                continue;
            }
            let (px, py) = env.predict_target_pos(p, eta as f64);
            let end_x = f.x + f.angle.cos() * speed * eta as f64;
            let end_y = f.y + f.angle.sin() * speed * eta as f64;
            if dist(end_x, end_y, px, py) <= p.radius + speed {
                if best.map(|(_, b_eta)| eta < b_eta).unwrap_or(true) {
                    best = Some((idx, eta));
                }
            }
        }
        if let Some((idx, eta)) = best {
            incoming[idx].push((eta, f.owner, f.ships));
        }
    }
    incoming
}

fn project_safety(
    env: &OrbitEnv,
    player_id: i32,
    mine: &[usize],
    incoming: &[Vec<(i32, i32, f64)>],
) -> HashMap<usize, Safety> {
    let mut map = HashMap::new();
    for &idx in mine {
        let p = &env.planets[idx];
        let (loss_turn, deficit) = net_threat(
            p,
            incoming.get(idx).map(Vec::as_slice).unwrap_or(&[]),
            player_id,
            SAFETY_HORIZON,
        );
        let importance = planet_importance(env, p);
        let defense_need = if let Some(t) = loss_turn {
            let projected = p.ships + p.production * (t.max(0) as f64);
            (deficit + 1.0).max((projected * 0.15).ceil())
        } else {
            0.0
        };
        let abandon_ok = p.production <= 1.0 && importance < 45.0 && p.ships < 20.0;
        map.insert(
            p.id,
            Safety {
                loss_turn,
                deficit,
                defense_need,
                importance,
                abandon_ok,
            },
        );
    }
    map
}

fn build_surplus(
    env: &OrbitEnv,
    mine: &[usize],
    safety: &HashMap<usize, Safety>,
) -> HashMap<usize, Surplus> {
    let mut map = HashMap::new();
    for &idx in mine {
        let p = &env.planets[idx];
        let s = safety.get(&p.id);
        let reserve = if let Some(s) = s {
            if s.loss_turn.is_some() && !s.abandon_ok {
                s.defense_need + 2.0
            } else {
                latent_reserve(env, p)
            }
        } else {
            latent_reserve(env, p)
        };
        let locked = reserve.min(p.ships).max(0.0);
        let extra = (p.ships - locked).max(0.0);
        let elastic = (extra * if p.production >= 3.0 { 0.35 } else { 0.20 }).floor();
        let free = (extra - elastic).max(0.0);
        map.insert(
            p.id,
            Surplus {
                locked,
                elastic,
                free,
            },
        );
    }
    map
}

fn latent_reserve(env: &OrbitEnv, p: &Planet) -> f64 {
    let mut reserve: f64 = if p.production >= 4.0 {
        12.0
    } else if p.production >= 2.0 {
        7.0
    } else {
        3.0
    };
    for e in env
        .planets
        .iter()
        .filter(|q| q.owner >= 0 && q.owner != p.owner)
    {
        let eta = dist(e.x, e.y, p.x, p.y) / SHIP_SPEED;
        if eta <= 12.0 {
            reserve = reserve.max((e.ships * 0.20).min(30.0));
        } else if eta <= 18.0 {
            reserve = reserve.max((e.ships * 0.12).min(18.0));
        }
    }
    reserve
}

fn net_threat(
    p: &Planet,
    incoming: &[(i32, i32, f64)],
    player_id: i32,
    horizon: i32,
) -> (Option<i32>, f64) {
    let mut owner = p.owner;
    let mut ships = p.ships;
    let mut earliest = None;
    let mut deficit: f64 = 0.0;
    for turn in 1..=horizon {
        if owner >= 0 {
            ships += p.production;
        }
        let mut by_owner: HashMap<i32, f64> = HashMap::new();
        for &(arrival, fleet_owner, count) in incoming {
            if arrival == turn {
                *by_owner.entry(fleet_owner).or_insert(0.0) += count;
            }
        }
        if !by_owner.is_empty() {
            let previous = owner;
            let (new_owner, new_ships) = resolve_arrivals(owner, ships, &by_owner);
            owner = new_owner;
            ships = new_ships;
            if previous == player_id && owner != player_id {
                if earliest.is_none() {
                    earliest = Some(turn);
                }
                deficit = deficit.max(ships);
            }
        }
    }
    (earliest, deficit)
}

fn resolve_arrivals(owner: i32, ships: f64, by_owner: &HashMap<i32, f64>) -> (i32, f64) {
    let mut groups: Vec<(i32, f64)> = by_owner
        .iter()
        .map(|(o, s)| (*o, *s))
        .filter(|(_, s)| *s > 0.0)
        .collect();
    groups.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    if groups.is_empty() {
        return (owner, ships);
    }
    let top = groups[0];
    let second = groups.get(1).map(|x| x.1).unwrap_or(0.0);
    if (top.1 - second).abs() < f64::EPSILON {
        return (owner, ships);
    }
    let survivor = top.1 - second;
    if top.0 == owner {
        return (owner, ships + survivor);
    }
    let remaining = ships - survivor;
    if remaining < 0.0 {
        (top.0, -remaining)
    } else {
        (owner, remaining)
    }
}

fn planet_importance(env: &OrbitEnv, p: &Planet) -> f64 {
    let remaining =
        (EPISODE_STEPS.saturating_sub(env.step_count)).min(SAFETY_HORIZON as usize) as f64;
    let center_bonus = (18.0 - dist(p.x, p.y, CENTER, CENTER) * 0.25).max(0.0);
    let reach_bonus = env
        .planets
        .iter()
        .filter(|e| e.owner >= 0 && e.owner != p.owner && dist(e.x, e.y, p.x, p.y) < 35.0)
        .count() as f64
        * 4.0;
    (p.production * remaining + center_bonus + reach_bonus - if p.is_comet { 10.0 } else { 0.0 })
        .max(0.0)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BoardMode {
    TempoRich,
    FortifiedContested,
    Default,
}

fn classify_board(env: &OrbitEnv, player_id: i32) -> BoardMode {
    let total_prod: f64 = env.planets.iter().map(|p| p.production).sum();
    let neutral_ships: f64 = env
        .planets
        .iter()
        .filter(|p| p.owner < 0)
        .map(|p| p.ships)
        .sum();
    let high_neutral = env
        .planets
        .iter()
        .filter(|p| p.owner < 0 && p.production >= 3.0 && p.ships <= 18.0)
        .count();
    let my_home = env.planets.iter().find(|p| p.owner == player_id);
    let enemy_home = env
        .planets
        .iter()
        .find(|p| p.owner >= 0 && p.owner != player_id);
    let home_dist = match (my_home, enemy_home) {
        (Some(a), Some(b)) => dist(a.x, a.y, b.x, b.y),
        _ => 100.0,
    };
    if total_prod >= 90.0 && high_neutral >= 3 && neutral_ships / total_prod.max(1.0) < 5.5 {
        BoardMode::TempoRich
    } else if home_dist < 55.0 && neutral_ships / total_prod.max(1.0) > 4.5 {
        BoardMode::FortifiedContested
    } else {
        BoardMode::Default
    }
}

fn emergency_defense_candidates(
    env: &OrbitEnv,
    player_id: i32,
    mine: &[usize],
    incoming: &[Vec<(i32, i32, f64)>],
    safety: &HashMap<usize, Safety>,
    surplus: &HashMap<usize, Surplus>,
) -> Vec<Candidate> {
    let mut out = Vec::new();
    for &target_idx in mine {
        let target = &env.planets[target_idx];
        let Some(safe) = safety.get(&target.id) else {
            continue;
        };
        if safe.loss_turn.is_none()
            || safe.loss_turn.unwrap() > IMMEDIATE_DEFENSE_HORIZON
            || safe.abandon_ok
        {
            continue;
        }
        if let Some(c) = best_defense_candidate(
            env, player_id, mine, target_idx, incoming, safety, surplus, true,
        ) {
            out.push(c);
        }
    }
    out
}

fn defense_candidates(
    env: &OrbitEnv,
    player_id: i32,
    mine: &[usize],
    incoming: &[Vec<(i32, i32, f64)>],
    safety: &HashMap<usize, Safety>,
    surplus: &HashMap<usize, Surplus>,
) -> Vec<Candidate> {
    let mut out = Vec::new();
    for &target_idx in mine {
        let target = &env.planets[target_idx];
        let Some(safe) = safety.get(&target.id) else {
            continue;
        };
        if safe.loss_turn.is_none() || safe.abandon_ok {
            continue;
        }
        if let Some(c) = best_defense_candidate(
            env, player_id, mine, target_idx, incoming, safety, surplus, false,
        ) {
            out.push(c);
        }
    }
    out
}

fn best_defense_candidate(
    env: &OrbitEnv,
    _player_id: i32,
    mine: &[usize],
    target_idx: usize,
    _incoming: &[Vec<(i32, i32, f64)>],
    safety: &HashMap<usize, Safety>,
    surplus: &HashMap<usize, Surplus>,
    emergency: bool,
) -> Option<Candidate> {
    let target = &env.planets[target_idx];
    let safe = safety.get(&target.id)?;
    let need = safe
        .defense_need
        .max(if emergency { MIN_DEFENSE_LAUNCH } else { 2.0 });
    let mut best = None;
    for &src_idx in mine {
        if src_idx == target_idx {
            continue;
        }
        let src = &env.planets[src_idx];
        let budget = surplus_budget(src, surplus, true, 0.0);
        if budget < need {
            continue;
        }
        let ships = need.min(budget).floor();
        let (angle, eta) = lead_target_angle(env, src_idx, target_idx, ships);
        if let Some(loss) = safe.loss_turn {
            if eta.ceil() as i32 > loss + 1 {
                continue;
            }
        }
        if route_crosses_sun(env, src, target, angle, eta, ships) {
            continue;
        }
        let score = safe.importance * 0.25 + safe.deficit * 3.5 + target.production * 18.0
            - ships * 0.8
            - eta * 0.35;
        let candidate = Candidate {
            kind: if emergency {
                CandidateKind::ImmediateDefense
            } else {
                CandidateKind::Defense
            },
            source_idx: src_idx,
            target_idx,
            ships,
            angle,
            eta,
            score,
            uses_elastic: true,
            locked_fraction: 0.0,
        };
        if best
            .as_ref()
            .map(|b: &Candidate| candidate.score > b.score)
            .unwrap_or(true)
        {
            best = Some(candidate);
        }
    }
    best
}

fn neutral_candidates(
    env: &OrbitEnv,
    player_id: i32,
    mine: &[usize],
    caches: &StepCaches,
    safety: &HashMap<usize, Safety>,
    surplus: &HashMap<usize, Surplus>,
    board_mode: BoardMode,
) -> Vec<Candidate> {
    let mut out = Vec::new();
    let is_opening = env.step_count < OPENING_WINDOW;
    let per_source_cap = if is_opening { 10 } else { 6 };
    for &src_idx in mine {
        let src = &env.planets[src_idx];
        let free_budget = surplus_budget(src, surplus, false, 0.0);
        let elastic_budget = surplus_budget(src, surplus, true, 0.0);
        if elastic_budget < MIN_ATTACK_LAUNCH {
            continue;
        }
        let mut targets: Vec<usize> = caches.enemy[player_id as usize]
            .iter()
            .copied()
            .filter(|&idx| env.planets[idx].owner < 0)
            .collect();
        targets.sort_by(|a, b| {
            let pa = &env.planets[*a];
            let pb = &env.planets[*b];
            neutral_target_prior(env, src, pa, is_opening)
                .partial_cmp(&neutral_target_prior(env, src, pb, is_opening))
                .unwrap_or(Ordering::Equal)
                .reverse()
        });
        for target_idx in targets.into_iter().take(per_source_cap) {
            let target = &env.planets[target_idx];
            let Some((ships, eta, angle)) = capture_plan(
                env,
                player_id,
                src_idx,
                target_idx,
                MIN_ATTACK_LAUNCH,
                elastic_budget,
            ) else {
                continue;
            };
            if ships > elastic_budget || route_crosses_sun(env, src, target, angle, eta, ships) {
                continue;
            }
            if source_would_flip(env, src, ships, safety, SOURCE_SAFETY_HORIZON) {
                continue;
            }
            let active_turns = active_value_turns(env, eta);
            let mut kind = CandidateKind::Neutral;
            let mut bonus = 0.0;
            if is_opening && target.production >= 4.0 && target.ships <= 12.0 && eta <= 16.0 {
                kind = CandidateKind::OpeningPriorityNeutral;
                bonus += OPENING_PRIORITY_BONUS;
            }
            if env.step_count <= 12
                && target.production >= 5.0
                && target.ships <= 18.0
                && eta <= 16.0
            {
                kind = CandidateKind::FoundationAnchor;
                bonus += FOUNDATION_ANCHOR_BONUS;
            }
            let contest = contest_risk(env, player_id, target_idx, eta, ships);
            let position = position_value(target);
            let fortified_penalty =
                if board_mode == BoardMode::FortifiedContested && target.production <= 1.0 {
                    60.0
                } else {
                    0.0
                };
            let source_exposure = source_exposure(env, src, ships, safety);
            let score = target.production * active_turns * 0.90 + position * 0.65 + bonus
                - ships * 1.20
                - eta * 0.85
                - contest * 1.40
                - source_exposure * 1.75
                - fortified_penalty;
            if score > -10.0 || ships <= free_budget {
                out.push(Candidate {
                    kind,
                    source_idx: src_idx,
                    target_idx,
                    ships,
                    angle,
                    eta,
                    score,
                    uses_elastic: true,
                    locked_fraction: 0.0,
                });
            }
        }
    }
    out
}

fn enemy_candidates(
    env: &OrbitEnv,
    player_id: i32,
    mine: &[usize],
    caches: &StepCaches,
    safety: &HashMap<usize, Safety>,
    surplus: &HashMap<usize, Surplus>,
    board_mode: BoardMode,
) -> Vec<Candidate> {
    let mut out = Vec::new();
    for &src_idx in mine {
        let src = &env.planets[src_idx];
        let max_budget = surplus_budget(src, surplus, true, 1.0);
        if max_budget < MIN_ATTACK_LAUNCH {
            continue;
        }
        let mut targets: Vec<usize> = caches.enemy[player_id as usize]
            .iter()
            .copied()
            .filter(|&idx| {
                let owner = env.planets[idx].owner;
                owner >= 0 && owner != player_id
            })
            .collect();
        targets.sort_by(|a, b| {
            enemy_target_prior(env, &env.planets[*a])
                .partial_cmp(&enemy_target_prior(env, &env.planets[*b]))
                .unwrap_or(Ordering::Equal)
                .reverse()
        });
        for target_idx in targets.into_iter().take(6) {
            let target = &env.planets[target_idx];
            let (attack_class, locked_fraction, bonus) =
                enemy_attack_class(env, player_id, target, board_mode);
            let budget = surplus_budget(src, surplus, true, locked_fraction);
            let Some((ships, eta, angle)) = capture_plan(
                env,
                player_id,
                src_idx,
                target_idx,
                MIN_ATTACK_LAUNCH,
                budget,
            ) else {
                continue;
            };
            if route_crosses_sun(env, src, target, angle, eta, ships) {
                continue;
            }
            if source_would_flip(env, src, ships, safety, SOURCE_SAFETY_HORIZON) {
                continue;
            }
            let active_turns = active_value_turns(env, eta);
            let position = position_value(target);
            let drained_bonus = enemy_outgoing_ships(env, target.id) * 0.35;
            let source_exposure = source_exposure(env, src, ships, safety);
            let hold_penalty = hold_quality_penalty(env, player_id, target, ships, eta);
            let score = target.production * active_turns * 1.85
                + target.ships * 0.35
                + position * 0.65
                + drained_bonus
                + bonus
                - ships * 1.20
                - eta * 0.85
                - source_exposure * 1.75
                - hold_penalty;
            out.push(Candidate {
                kind: attack_class,
                source_idx: src_idx,
                target_idx,
                ships,
                angle,
                eta,
                score,
                uses_elastic: true,
                locked_fraction,
            });
        }
    }
    out
}

fn hammer_candidates(
    env: &OrbitEnv,
    player_id: i32,
    mine: &[usize],
    caches: &StepCaches,
    safety: &HashMap<usize, Safety>,
    surplus: &HashMap<usize, Surplus>,
) -> Vec<Candidate> {
    let hammers: Vec<usize> = caches.enemy[player_id as usize]
        .iter()
        .copied()
        .filter(|&idx| {
            let p = &env.planets[idx];
            p.owner >= 0
                && p.owner != player_id
                && p.ships >= GROWING_HAMMER_STACK_MIN
                && threatens_high_value(env, player_id, p)
        })
        .collect();
    let mut out = Vec::new();
    for target_idx in hammers {
        for &src_idx in mine {
            let src = &env.planets[src_idx];
            let budget = surplus_budget(src, surplus, true, 0.75);
            let Some((ships, eta, angle)) = capture_plan(
                env,
                player_id,
                src_idx,
                target_idx,
                MIN_ATTACK_LAUNCH,
                budget,
            ) else {
                continue;
            };
            if eta > 24.0 || source_would_flip(env, src, ships, safety, SOURCE_SAFETY_HORIZON) {
                continue;
            }
            let target = &env.planets[target_idx];
            let score = COUNTER_HAMMER_BONUS + target.ships * 0.8 + target.production * 20.0
                - ships * 1.15
                - eta * 0.75;
            out.push(Candidate {
                kind: CandidateKind::CounterHammer,
                source_idx: src_idx,
                target_idx,
                ships,
                angle,
                eta,
                score,
                uses_elastic: true,
                locked_fraction: 0.75,
            });
        }
    }
    out
}

fn endgame_candidates(
    env: &OrbitEnv,
    player_id: i32,
    mine: &[usize],
    caches: &StepCaches,
    safety: &HashMap<usize, Safety>,
    surplus: &HashMap<usize, Surplus>,
) -> Vec<Candidate> {
    if EPISODE_STEPS.saturating_sub(env.step_count) > ENDGAME_WINDOW {
        return Vec::new();
    }
    let mut out = Vec::new();
    for &src_idx in mine {
        let src = &env.planets[src_idx];
        let budget = surplus_budget(src, surplus, true, 0.25);
        if budget < MIN_ATTACK_LAUNCH {
            continue;
        }
        for &target_idx in caches.enemy[player_id as usize].iter().take(MAX_PLANETS) {
            let target = &env.planets[target_idx];
            let Some((ships, eta, angle)) = capture_plan(
                env,
                player_id,
                src_idx,
                target_idx,
                MIN_ATTACK_LAUNCH,
                budget,
            ) else {
                continue;
            };
            if eta > EPISODE_STEPS.saturating_sub(env.step_count) as f64 - 1.0 {
                continue;
            }
            if source_would_flip(env, src, ships, safety, SOURCE_SAFETY_HORIZON) {
                continue;
            }
            let score = target.production * 12.0 + target.ships * 0.2 - ships - eta * 0.4;
            out.push(Candidate {
                kind: CandidateKind::Endgame,
                source_idx: src_idx,
                target_idx,
                ships,
                angle,
                eta,
                score,
                uses_elastic: true,
                locked_fraction: 0.25,
            });
        }
    }
    out
}

fn select_candidates(
    env: &OrbitEnv,
    _player_id: i32,
    emergency: &mut [Candidate],
    mut candidates: Vec<Candidate>,
    safety: &HashMap<usize, Safety>,
    surplus: &HashMap<usize, Surplus>,
) -> Vec<(usize, f64, f64)> {
    let mut actions = Vec::new();
    let mut spent: HashMap<usize, f64> = HashMap::new();
    let mut selected_targets: HashSet<usize> = HashSet::new();

    emergency.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
    for c in emergency.iter() {
        push_candidate(env, c, &mut actions, &mut spent);
        selected_targets.insert(env.planets[c.target_idx].id);
    }

    candidates.sort_by(|a, b| {
        candidate_priority(b)
            .partial_cmp(&candidate_priority(a))
            .unwrap_or(Ordering::Equal)
    });
    for c in candidates {
        if c.score <= 0.0 && c.kind != CandidateKind::CounterHammer {
            continue;
        }
        let target_id = env.planets[c.target_idx].id;
        if selected_targets.contains(&target_id)
            && matches!(
                c.kind,
                CandidateKind::Neutral
                    | CandidateKind::OpeningPriorityNeutral
                    | CandidateKind::FoundationAnchor
                    | CandidateKind::Enemy
                    | CandidateKind::HardRecapture
                    | CandidateKind::FreshEnemyGain
                    | CandidateKind::CounterHammer
                    | CandidateKind::Endgame
            )
        {
            continue;
        }
        let src = &env.planets[c.source_idx];
        let already = *spent.get(&src.id).unwrap_or(&0.0);
        let budget = surplus
            .get(&src.id)
            .map(|s| {
                s.free + if c.uses_elastic { s.elastic } else { 0.0 } + s.locked * c.locked_fraction
            })
            .unwrap_or(0.0);
        if already + c.ships > src.ships.min(budget + 1e-6) {
            continue;
        }
        if !matches!(
            c.kind,
            CandidateKind::Defense | CandidateKind::ImmediateDefense
        ) && source_would_flip(env, src, already + c.ships, safety, SOURCE_SAFETY_HORIZON)
        {
            continue;
        }
        push_candidate(env, &c, &mut actions, &mut spent);
        selected_targets.insert(target_id);
    }
    actions
}

fn push_candidate(
    env: &OrbitEnv,
    c: &Candidate,
    actions: &mut Vec<(usize, f64, f64)>,
    spent: &mut HashMap<usize, f64>,
) {
    let src = &env.planets[c.source_idx];
    let already = *spent.get(&src.id).unwrap_or(&0.0);
    let ships = c.ships.floor().max(1.0).min((src.ships - already).max(0.0));
    if ships >= 1.0 {
        *spent.entry(src.id).or_insert(0.0) += ships;
        actions.push((src.id, c.angle, ships));
    }
}

fn candidate_priority(c: &Candidate) -> f64 {
    let lane = match c.kind {
        CandidateKind::ImmediateDefense => 10_000.0,
        CandidateKind::Defense => 8_000.0,
        CandidateKind::CounterHammer => 6_000.0,
        CandidateKind::HardRecapture => 5_000.0,
        CandidateKind::FreshEnemyGain => 4_000.0,
        CandidateKind::FoundationAnchor => 3_000.0,
        CandidateKind::OpeningPriorityNeutral => 2_500.0,
        CandidateKind::Endgame => 2_000.0,
        CandidateKind::Enemy => 1_000.0,
        CandidateKind::Neutral => 0.0,
    };
    lane + c.score / (1.0 + c.ships + c.eta * 0.5)
}

fn capture_plan(
    env: &OrbitEnv,
    player_id: i32,
    src_idx: usize,
    target_idx: usize,
    min_launch: f64,
    available: f64,
) -> Option<(f64, f64, f64)> {
    let src = &env.planets[src_idx];
    let target = &env.planets[target_idx];
    if available < min_launch || src.id == target.id {
        return None;
    }
    let mut ships = capture_need(target, player_id, 0.0).max(min_launch);
    let mut best = None;
    for _ in 0..4 {
        if ships > available {
            return None;
        }
        let (angle, eta) = lead_target_angle(env, src_idx, target_idx, ships);
        let need = capture_need(target, player_id, eta).max(min_launch);
        best = Some((need, eta, angle));
        if (need - ships).abs() < 1.0 {
            break;
        }
        ships = need;
    }
    let (need, eta, angle) = best?;
    let ships = (need * 1.05).ceil().min(available);
    if ships < need || ships < min_launch {
        None
    } else {
        Some((ships, eta, angle))
    }
}

fn capture_need(target: &Planet, player_id: i32, eta: f64) -> f64 {
    if target.owner == player_id {
        0.0
    } else if target.owner < 0 {
        target.ships + 1.0
    } else {
        target.ships + target.production * eta.ceil().max(0.0) + 1.0
    }
}

fn surplus_budget(
    src: &Planet,
    surplus: &HashMap<usize, Surplus>,
    uses_elastic: bool,
    locked_fraction: f64,
) -> f64 {
    surplus
        .get(&src.id)
        .map(|s| {
            s.free
                + if uses_elastic { s.elastic } else { 0.0 }
                + s.locked * locked_fraction.clamp(0.0, 1.0)
        })
        .unwrap_or(0.0)
}

fn active_value_turns(env: &OrbitEnv, eta: f64) -> f64 {
    let remaining = EPISODE_STEPS.saturating_sub(env.step_count) as f64;
    let horizon = if env.step_count < OPENING_WINDOW {
        100.0
    } else if remaining <= ENDGAME_WINDOW as f64 {
        70.0
    } else {
        90.0
    };
    (remaining.min(horizon) - eta).max(0.0)
}

fn neutral_target_prior(_env: &OrbitEnv, src: &Planet, target: &Planet, opening: bool) -> f64 {
    let d = dist(src.x, src.y, target.x, target.y);
    target.production * if opening { 25.0 } else { 16.0 } - target.ships * 1.4 - d * 0.4
        + position_value(target)
}

fn enemy_target_prior(_env: &OrbitEnv, target: &Planet) -> f64 {
    target.production * 35.0 + target.ships * 0.4 + position_value(target)
}

fn position_value(target: &Planet) -> f64 {
    let center = (18.0 - dist(target.x, target.y, CENTER, CENTER) * 0.25).max(0.0);
    center + target.production * 4.0
}

fn contest_risk(
    env: &OrbitEnv,
    player_id: i32,
    target_idx: usize,
    my_eta: f64,
    ships_sent: f64,
) -> f64 {
    let target = &env.planets[target_idx];
    let mut risk = 0.0;
    for enemy in env
        .planets
        .iter()
        .filter(|p| p.owner >= 0 && p.owner != player_id)
    {
        let eta = dist(enemy.x, enemy.y, target.x, target.y) / SHIP_SPEED;
        if eta <= my_eta + 4.0 {
            risk += (enemy.ships * 0.25 + target.production * 4.0) / ships_sent.max(1.0);
        }
    }
    risk * 10.0
}

fn source_exposure(
    _env: &OrbitEnv,
    source: &Planet,
    ships_sent: f64,
    safety: &HashMap<usize, Safety>,
) -> f64 {
    let after = (source.ships - ships_sent).max(0.0);
    let reserve_pressure = safety
        .get(&source.id)
        .map(|s| {
            if s.loss_turn.is_some() {
                s.defense_need + 8.0
            } else {
                0.0
            }
        })
        .unwrap_or(0.0);
    (reserve_pressure - after).max(0.0) + ships_sent / source.ships.max(1.0) * 8.0
}

fn source_would_flip(
    env: &OrbitEnv,
    source: &Planet,
    total_spent: f64,
    safety: &HashMap<usize, Safety>,
    horizon: i32,
) -> bool {
    if let Some(s) = safety.get(&source.id) {
        if let Some(loss) = s.loss_turn {
            return loss <= horizon && source.ships - total_spent < s.defense_need + 1.0;
        }
    }
    let after = source.ships - total_spent;
    if after <= 0.0 {
        return true;
    }
    env.planets
        .iter()
        .filter(|p| p.owner >= 0 && p.owner != source.owner)
        .any(|e| {
            let eta = dist(e.x, e.y, source.x, source.y) / SHIP_SPEED;
            eta <= 12.0 && e.ships * 0.35 > after + source.production * eta
        })
}

fn route_crosses_sun(
    env: &OrbitEnv,
    src: &Planet,
    target: &Planet,
    angle: f64,
    eta: f64,
    ships: f64,
) -> bool {
    let speed = fleet_speed(ships);
    let spawn_x = src.x + angle.cos() * (src.radius + 0.1);
    let spawn_y = src.y + angle.sin() * (src.radius + 0.1);
    let (tx, ty) = env.predict_target_pos(target, eta);
    let end_x = spawn_x + angle.cos() * speed * eta.max(1.0);
    let end_y = spawn_y + angle.sin() * speed * eta.max(1.0);
    point_segment_dist_sq(CENTER, CENTER, spawn_x, spawn_y, tx, ty) < SUN_RADIUS * SUN_RADIUS
        || point_segment_dist_sq(CENTER, CENTER, spawn_x, spawn_y, end_x, end_y)
            < SUN_RADIUS * SUN_RADIUS
}

fn enemy_outgoing_ships(env: &OrbitEnv, planet_id: usize) -> f64 {
    env.fleets
        .iter()
        .filter(|f| f.from_planet_id == planet_id)
        .map(|f| f.ships)
        .sum()
}

fn enemy_attack_class(
    env: &OrbitEnv,
    _player_id: i32,
    target: &Planet,
    board_mode: BoardMode,
) -> (CandidateKind, f64, f64) {
    let outgoing = enemy_outgoing_ships(env, target.id);
    let hard_recapture = target.production >= 3.0 && target.ships <= 70.0;
    let fresh_gain = target.production >= 3.0 && target.ships <= 55.0;
    if hard_recapture {
        let locked = if board_mode == BoardMode::FortifiedContested {
            0.75
        } else {
            1.0
        };
        (CandidateKind::HardRecapture, locked, ENEMY_RECAPTURE_BONUS)
    } else if fresh_gain || outgoing > target.ships * 0.4 {
        let locked = if board_mode == BoardMode::FortifiedContested {
            0.30
        } else {
            0.55
        };
        (
            CandidateKind::FreshEnemyGain,
            locked,
            ENEMY_FRESH_GAIN_BONUS,
        )
    } else {
        let locked = if board_mode == BoardMode::TempoRich {
            0.10
        } else {
            0.0
        };
        (CandidateKind::Enemy, locked, 0.0)
    }
}

fn hold_quality_penalty(
    env: &OrbitEnv,
    player_id: i32,
    target: &Planet,
    ships: f64,
    eta: f64,
) -> f64 {
    let mut enemy_power = 0.0;
    for e in env
        .planets
        .iter()
        .filter(|p| p.owner >= 0 && p.owner != player_id)
    {
        let e_eta = dist(e.x, e.y, target.x, target.y) / SHIP_SPEED;
        if e_eta <= eta + 10.0 {
            enemy_power += e.ships * 0.25;
        }
    }
    let post = ships - capture_need(target, player_id, eta);
    (enemy_power - post).max(0.0) * if target.production <= 2.0 { 5.5 } else { 2.5 }
}

fn threatens_high_value(env: &OrbitEnv, player_id: i32, enemy: &Planet) -> bool {
    if enemy.ships >= HAMMER_STACK_MIN {
        return true;
    }
    env.planets.iter().any(|mine| {
        mine.owner == player_id
            && mine.production >= 3.0
            && dist(enemy.x, enemy.y, mine.x, mine.y) / SHIP_SPEED <= HAMMER_ETA_TO_HIGH_VALUE
            && enemy.ships >= mine.ships * 1.05
    })
}
