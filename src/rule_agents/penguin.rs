use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use crate::env::{
    OrbitEnv, Planet, StepCaches, CENTER, EPISODE_STEPS, ROTATION_RADIUS_LIMIT, SUN_RADIUS,
};
use crate::rule_agents::{
    cmp_desc_eps, cmp_planet_canonical, dist, fleet_speed, point_segment_dist_sq, RuleAgent,
};

const MIN_DISPATCH: f64 = 8.0;
const DEFENSE_OVERSEND_2P: f64 = 1.0;
const DEFENSE_OVERSEND_4P: f64 = 0.0;
const OPENING_2P: usize = 14;
const OPENING_4P: usize = 10;
const MAX_TRAVEL_OPENING_2P: f64 = 35.0;
const MAX_TRAVEL_OPENING_4P: f64 = 20.0;
const MAX_TRAVEL_MID_2P: f64 = 52.0;
const MAX_TRAVEL_MID_4P: f64 = 14.0;
const HAMMER_STOCKPILE_2P: f64 = 25.0;
const HAMMER_STOCKPILE_4P: f64 = 50.0;
const HAMMER_MIN_CONTRIBUTION: f64 = 9.0;
const HAMMER_MAX_TRAVEL: f64 = 24.0;
const HAMMER_OVERKILL_2P: f64 = 1.177645;
const HAMMER_OVERKILL_4P: f64 = 1.30;
const LATE_FLUSH_TURNS: usize = 25;
const COMET_EVAC_TURNS: i64 = 3;
const NEUTRAL_HARD_CAP_2P: f64 = 55.0;
const SEARCH_MAX_PER_SOURCE: usize = 3;
const SEARCH_MAX_ACTIONS_TO_EVAL: usize = 30;
const SEARCH_MAX_ACTIONS_TO_PICK_2P: usize = 7;
const SEARCH_MAX_ACTIONS_TO_PICK_4P: usize = 5;
const MELIS_SANITY_THETA_2P: f64 = 3.0;
const COALITION_MIN_PER_CONTRIBUTOR_2P: f64 = 15.0;
const COALITION_MIN_PER_CONTRIBUTOR_4P: f64 = 8.0;
const COALITION_MIN_TARGET_SHIPS: f64 = 20.0;

#[derive(Clone, Debug)]
struct Commitment {
    target_id: usize,
    ships: f64,
    arrival_step: usize,
    owner_at_commit: i32,
}

#[derive(Clone, Debug)]
struct HammerLaunch {
    source_id: usize,
    fire_step: usize,
    ships: f64,
    fired: bool,
}

#[derive(Clone, Debug)]
struct HammerPlan {
    target_id: usize,
    arrival_step: usize,
    committed: f64,
    launches: Vec<HammerLaunch>,
}

#[derive(Clone, Debug)]
struct Incoming {
    eta: usize,
    owner: i32,
    ships: f64,
}

#[derive(Clone, Debug)]
struct SearchAction {
    source_idx: usize,
    target_idx: usize,
    angle: f64,
    eta: usize,
    ships: f64,
    raw_dist: f64,
    score: f64,
}

#[derive(Default)]
pub struct Penguin {
    last_step: Option<usize>,
    commitments: Vec<Commitment>,
    idle_turns: HashMap<usize, usize>,
    promoted_stockpiles: HashSet<usize>,
    hammer: Option<HammerPlan>,
    previous_neutral_ships: HashMap<usize, f64>,
    previous_enemy_ships: HashMap<usize, f64>,
    recently_launched: HashSet<usize>,
}

impl RuleAgent for Penguin {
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
        let player = player_id as usize;
        if caches.mine[player].is_empty() {
            return Vec::new();
        }

        self.observe(env, player_id);
        self.reconcile(env, player_id);

        let incoming = incoming_by_planet(env);
        let mut available = HashMap::new();
        let mut rescue = Vec::new();
        for &idx in &caches.mine[player] {
            let p = &env.planets[idx];
            let (reserve, deficit, deadline) = reserve_for(
                p,
                incoming.get(&p.id).map(Vec::as_slice).unwrap_or(&[]),
                player_id,
            );
            available.insert(p.id, (p.ships.floor() - reserve).max(0.0));
            if deficit > 0.0 {
                rescue.push((deadline.unwrap_or(110), p.id, deficit, idx));
            }
        }
        rescue.sort_by_key(|x| x.0);

        let mut spent: HashMap<usize, f64> = HashMap::new();
        let mut locked = HashSet::new();
        let mut moves = Vec::new();

        self.comet_evac(
            env,
            player_id,
            &mut available,
            &mut spent,
            &mut locked,
            &mut moves,
        );
        self.defend(
            env,
            player_id,
            &rescue,
            &available,
            &mut spent,
            &mut locked,
            &mut moves,
        );
        self.search_expand(
            env,
            player_id,
            caches,
            &incoming,
            &available,
            &mut spent,
            &mut locked,
            &mut moves,
        );
        self.expand(
            env,
            player_id,
            caches,
            &incoming,
            &available,
            &mut spent,
            &mut locked,
            &mut moves,
        );
        self.run_hammer(
            env,
            player_id,
            caches,
            &available,
            &mut spent,
            &mut locked,
            &mut moves,
        );
        self.update_idle(env, player_id, &spent);
        moves
    }

    fn reset(&mut self) {
        *self = Self::default();
    }
}

impl Penguin {
    fn observe(&mut self, env: &OrbitEnv, player_id: i32) {
        self.recently_launched.clear();
        for p in &env.planets {
            if p.owner == -1 {
                self.previous_neutral_ships.insert(p.id, p.ships);
            } else if p.owner != player_id {
                if let Some(previous) = self.previous_enemy_ships.insert(p.id, p.ships) {
                    if previous - p.ships >= 8.0 {
                        self.recently_launched.insert(p.id);
                    }
                }
            }
        }
    }

    fn reconcile(&mut self, env: &OrbitEnv, player_id: i32) {
        self.commitments.retain(|c| {
            if c.arrival_step <= env.step_count {
                return false;
            }
            env.planets
                .iter()
                .find(|p| p.id == c.target_id)
                .is_some_and(|p| p.owner != player_id && p.owner == c.owner_at_commit)
        });
        if self.hammer.as_ref().is_some_and(|h| {
            h.arrival_step <= env.step_count
                || env
                    .planets
                    .iter()
                    .find(|p| p.id == h.target_id)
                    .is_none_or(|p| p.owner == player_id)
        }) {
            self.hammer = None;
        }
    }

    fn comet_evac(
        &mut self,
        env: &OrbitEnv,
        player_id: i32,
        available: &mut HashMap<usize, f64>,
        spent: &mut HashMap<usize, f64>,
        locked: &mut HashSet<usize>,
        moves: &mut Vec<(usize, f64, f64)>,
    ) {
        for group in &env.comets {
            for (pos, &pid) in group.planet_ids.iter().enumerate() {
                let remaining = group
                    .paths
                    .get(pos)
                    .map(|path| path.len() as i64 - group.path_index)
                    .unwrap_or(i64::MAX);
                if remaining > COMET_EVAC_TURNS {
                    continue;
                }
                let Some(src_idx) = env
                    .planets
                    .iter()
                    .position(|p| p.id == pid && p.owner == player_id)
                else {
                    continue;
                };
                let ships = remaining_available(pid, available, spent);
                if ships < 5.0 {
                    continue;
                }
                let target = env
                    .planets
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| {
                        p.id != pid && !p.is_comet && (p.owner == player_id || p.owner == -1)
                    })
                    .min_by(|(ai, a), (bi, b)| {
                        dist(env.planets[src_idx].x, env.planets[src_idx].y, a.x, a.y)
                            .partial_cmp(&dist(
                                env.planets[src_idx].x,
                                env.planets[src_idx].y,
                                b.x,
                                b.y,
                            ))
                            .unwrap_or(Ordering::Equal)
                            .then_with(|| cmp_planet_canonical(env, player_id as usize, *ai, *bi))
                    });
                if let Some((target_idx, _)) = target {
                    if let Some((angle, eta)) = aim(env, src_idx, target_idx, ships) {
                        commit(
                            env,
                            moves,
                            spent,
                            locked,
                            &mut self.commitments,
                            src_idx,
                            target_idx,
                            angle,
                            eta,
                            ships,
                        );
                    }
                }
            }
        }
    }

    fn defend(
        &mut self,
        env: &OrbitEnv,
        player_id: i32,
        rescue: &[(usize, usize, f64, usize)],
        available: &HashMap<usize, f64>,
        spent: &mut HashMap<usize, f64>,
        locked: &mut HashSet<usize>,
        moves: &mut Vec<(usize, f64, f64)>,
    ) {
        let oversend = if env.num_agents == 2 {
            DEFENSE_OVERSEND_2P
        } else {
            DEFENSE_OVERSEND_4P
        };
        for &(deadline, victim_id, deficit, victim_idx) in rescue {
            if locked.contains(&victim_id) {
                continue;
            }
            let need = deficit + oversend;
            let mut options = Vec::new();
            for (src_idx, src) in env.planets.iter().enumerate() {
                if src.owner != player_id || src.id == victim_id {
                    continue;
                }
                let avail = remaining_available(src.id, available, spent);
                if avail < need.max(MIN_DISPATCH) {
                    continue;
                }
                let send = need.max(MIN_DISPATCH).min(avail).floor();
                if let Some((angle, eta)) = aim(env, src_idx, victim_idx, send) {
                    if eta <= deadline {
                        options.push((eta, src_idx, angle, send));
                    }
                }
            }
            options.sort_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| cmp_planet_canonical(env, player_id as usize, a.1, b.1))
            });
            if let Some(&(eta, src_idx, angle, send)) = options.first() {
                commit(
                    env,
                    moves,
                    spent,
                    locked,
                    &mut self.commitments,
                    src_idx,
                    victim_idx,
                    angle,
                    eta,
                    send,
                );
            }
        }
    }

    fn expand(
        &mut self,
        env: &OrbitEnv,
        player_id: i32,
        caches: &StepCaches,
        incoming: &HashMap<usize, Vec<Incoming>>,
        available: &HashMap<usize, f64>,
        spent: &mut HashMap<usize, f64>,
        locked: &mut HashSet<usize>,
        moves: &mut Vec<(usize, f64, f64)>,
    ) {
        let player = player_id as usize;
        let opening = env.step_count
            < if env.num_agents == 2 {
                OPENING_2P
            } else {
                OPENING_4P
            };
        let max_travel = if opening {
            if env.num_agents == 2 {
                MAX_TRAVEL_OPENING_2P
            } else {
                MAX_TRAVEL_OPENING_4P
            }
        } else if env.num_agents == 2 {
            MAX_TRAVEL_MID_2P
        } else {
            MAX_TRAVEL_MID_4P
        };
        let my_prod: f64 = caches.mine[player]
            .iter()
            .map(|&i| env.planets[i].production)
            .sum();
        let total_prod: f64 = env
            .planets
            .iter()
            .filter(|p| p.owner >= 0)
            .map(|p| p.production)
            .sum();
        let stop_neutrals = env.step_count >= 80
            || (env.num_agents == 2
                && env.step_count >= 30
                && total_prod > 0.0
                && my_prod / total_prod >= 0.65);

        let mut sources = caches.mine[player].clone();
        sources.sort_by(|&a, &b| {
            let frontier = |idx: usize| {
                env.planets
                    .iter()
                    .filter(|p| p.owner != player_id && targetable(env, p, player_id, incoming))
                    .map(|p| dist(env.planets[idx].x, env.planets[idx].y, p.x, p.y))
                    .fold(f64::INFINITY, f64::min)
            };
            frontier(a)
                .total_cmp(&frontier(b))
                .then_with(|| cmp_planet_canonical(env, player, a, b))
        });
        let k = if opening {
            5
        } else if env.num_agents == 2 {
            2
        } else {
            1
        };
        for src_idx in sources {
            let src = &env.planets[src_idx];
            if spent.get(&src.id).copied().unwrap_or(0.0) > 0.0 {
                continue;
            }
            let avail = remaining_available(src.id, available, spent);
            if avail < MIN_DISPATCH {
                continue;
            }
            let has_better_neutral = env.planets.iter().any(|p| {
                p.owner == -1
                    && p.production >= 2.0
                    && !locked.contains(&p.id)
                    && targetable(env, p, player_id, incoming)
            });
            let mut candidates = Vec::new();
            for (target_idx, target) in env.planets.iter().enumerate() {
                if target.owner == player_id || locked.contains(&target.id) {
                    continue;
                }
                if !targetable(env, target, player_id, incoming)
                    || (target.owner == -1 && stop_neutrals)
                    || (target.owner == -1 && has_better_neutral && target.production < 2.0)
                {
                    continue;
                }
                if self
                    .commitments
                    .iter()
                    .any(|c| c.target_id == target.id && c.ships > 0.0)
                {
                    continue;
                }
                let raw = dist(src.x, src.y, target.x, target.y);
                if raw / 6.0 > max_travel + 4.0 {
                    continue;
                }
                let (tx, ty) =
                    env.predict_target_pos(target, (raw / fleet_speed(50.0)).ceil().max(1.0));
                let effective = dist(src.x, src.y, tx, ty);
                let static_bonus = if is_static(target) {
                    if env.num_agents == 2 {
                        2.179862
                    } else {
                        2.95474
                    }
                } else {
                    0.0
                };
                let enemy_bonus = if target.owner >= 0 {
                    18.0 + if self.recently_launched.contains(&target.id) {
                        3.0
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let weighted = effective - target.production * 4.86118 - static_bonus - enemy_bonus;
                candidates.push((weighted, raw, target_idx));
            }
            candidates.sort_by(|a, b| {
                a.0.total_cmp(&b.0)
                    .then_with(|| cmp_planet_canonical(env, player, a.2, b.2))
            });
            let candidate_targets: Vec<_> =
                candidates.into_iter().take(k).map(|item| item.2).collect();
            let mut fired_solo = false;
            for &target_idx in &candidate_targets {
                if locked.contains(&env.planets[target_idx].id) {
                    continue;
                }
                let Some((angle, eta, ships)) =
                    plan_solo_capture(env, src_idx, target_idx, avail, max_travel, incoming)
                else {
                    continue;
                };
                commit(
                    env,
                    moves,
                    spent,
                    locked,
                    &mut self.commitments,
                    src_idx,
                    target_idx,
                    angle,
                    eta,
                    ships,
                );
                fired_solo = true;
                break;
            }
            if fired_solo {
                continue;
            }
            for target_idx in candidate_targets {
                if try_coalition_expand(
                    self,
                    env,
                    player_id,
                    src_idx,
                    target_idx,
                    max_travel + 2.0,
                    incoming,
                    available,
                    spent,
                    locked,
                    moves,
                ) {
                    break;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn search_expand(
        &mut self,
        env: &OrbitEnv,
        player_id: i32,
        caches: &StepCaches,
        incoming: &HashMap<usize, Vec<Incoming>>,
        available: &HashMap<usize, f64>,
        spent: &mut HashMap<usize, f64>,
        locked: &mut HashSet<usize>,
        moves: &mut Vec<(usize, f64, f64)>,
    ) {
        let opening = env.step_count
            < if env.num_agents == 2 {
                OPENING_2P
            } else {
                OPENING_4P
            };
        let max_travel = if opening {
            if env.num_agents == 2 {
                MAX_TRAVEL_OPENING_2P
            } else {
                MAX_TRAVEL_OPENING_4P
            }
        } else if env.num_agents == 2 {
            MAX_TRAVEL_MID_2P
        } else {
            MAX_TRAVEL_MID_4P
        };
        let mut actions = Vec::new();
        for &src_idx in &caches.mine[player_id as usize] {
            let src = &env.planets[src_idx];
            let avail = remaining_available(src.id, available, spent);
            if avail < MIN_DISPATCH {
                continue;
            }
            let mut targets: Vec<(f64, usize)> = env
                .planets
                .iter()
                .enumerate()
                .filter(|(_, p)| p.owner != player_id && targetable(env, p, player_id, incoming))
                .map(|(idx, p)| (dist(src.x, src.y, p.x, p.y), idx))
                .filter(|(raw, _)| raw / 6.0 <= max_travel + 4.0)
                .collect();
            targets.sort_by(|a, b| {
                a.0.total_cmp(&b.0)
                    .then_with(|| cmp_planet_canonical(env, player_id as usize, a.1, b.1))
            });
            let mut picks: Vec<_> = targets.iter().take(2).copied().collect();
            if let Some(extra) = targets
                .iter()
                .filter(|(_, idx)| !picks.iter().any(|(_, picked)| picked == idx))
                .max_by(|a, b| {
                    env.planets[a.1]
                        .production
                        .total_cmp(&env.planets[b.1].production)
                        .then_with(|| b.0.total_cmp(&a.0))
                })
                .copied()
            {
                picks.push(extra);
            }
            for (raw_dist, target_idx) in picks.into_iter().take(SEARCH_MAX_PER_SOURCE) {
                if let Some((angle, eta, ships)) =
                    plan_solo_capture(env, src_idx, target_idx, avail, max_travel, incoming)
                {
                    actions.push(SearchAction {
                        source_idx: src_idx,
                        target_idx,
                        angle,
                        eta,
                        ships,
                        raw_dist,
                        score: 0.0,
                    });
                }
            }
        }
        actions.sort_by(|a, b| {
            env.planets[b.target_idx]
                .production
                .total_cmp(&env.planets[a.target_idx].production)
                .then_with(|| a.raw_dist.total_cmp(&b.raw_dist))
        });
        let baseline = melis_evaluate(env, player_id, incoming, None);
        for action in actions.iter_mut().take(SEARCH_MAX_ACTIONS_TO_EVAL) {
            let gain = melis_evaluate(env, player_id, incoming, Some(action)) - baseline;
            action.score = if env.num_agents == 2 && gain > 0.0 {
                gain * 0.97_f64.powi(action.eta as i32)
            } else {
                gain
            };
            action.score += depth2_penalty(env, player_id, action);
        }
        actions.truncate(SEARCH_MAX_ACTIONS_TO_EVAL);
        actions.sort_by(|a, b| {
            cmp_desc_eps(a.score, b.score, 1e-9)
                .then_with(|| a.raw_dist.total_cmp(&b.raw_dist))
                .then_with(|| {
                    cmp_planet_canonical(env, player_id as usize, a.target_idx, b.target_idx)
                })
        });
        if env.num_agents == 2
            && actions
                .first()
                .is_none_or(|a| a.score < MELIS_SANITY_THETA_2P)
        {
            return;
        }
        let limit = if env.num_agents == 2 {
            SEARCH_MAX_ACTIONS_TO_PICK_2P
        } else {
            SEARCH_MAX_ACTIONS_TO_PICK_4P
        };
        let mut used_sources = HashSet::new();
        for action in actions {
            if action.score <= 0.0
                || used_sources.contains(&action.source_idx)
                || locked.contains(&env.planets[action.target_idx].id)
                || remaining_available(env.planets[action.source_idx].id, available, spent)
                    < action.ships
            {
                continue;
            }
            commit(
                env,
                moves,
                spent,
                locked,
                &mut self.commitments,
                action.source_idx,
                action.target_idx,
                action.angle,
                action.eta,
                action.ships,
            );
            used_sources.insert(action.source_idx);
            if used_sources.len() >= limit {
                break;
            }
        }
    }

    fn run_hammer(
        &mut self,
        env: &OrbitEnv,
        player_id: i32,
        caches: &StepCaches,
        available: &HashMap<usize, f64>,
        spent: &mut HashMap<usize, f64>,
        locked: &mut HashSet<usize>,
        moves: &mut Vec<(usize, f64, f64)>,
    ) {
        if self.hammer.is_none() {
            self.hammer = build_hammer(
                env,
                player_id,
                caches,
                available,
                spent,
                &self.promoted_stockpiles,
            );
        }
        let Some(plan) = self.hammer.as_mut() else {
            return;
        };
        let Some(target_idx) = env.planets.iter().position(|p| p.id == plan.target_id) else {
            self.hammer = None;
            return;
        };
        for launch in &mut plan.launches {
            if launch.fired || launch.fire_step > env.step_count {
                continue;
            }
            let Some(src_idx) = env
                .planets
                .iter()
                .position(|p| p.id == launch.source_id && p.owner == player_id)
            else {
                launch.fired = true;
                continue;
            };
            if remaining_available(launch.source_id, available, spent) < launch.ships {
                launch.fired = true;
                continue;
            }
            if let Some((angle, eta)) = aim(env, src_idx, target_idx, launch.ships) {
                commit(
                    env,
                    moves,
                    spent,
                    locked,
                    &mut self.commitments,
                    src_idx,
                    target_idx,
                    angle,
                    eta,
                    launch.ships,
                );
            }
            launch.fired = true;
        }
        if plan.launches.iter().all(|l| l.fired) {
            self.hammer = None;
        }
    }

    fn update_idle(&mut self, env: &OrbitEnv, player_id: i32, spent: &HashMap<usize, f64>) {
        for p in env.planets.iter().filter(|p| p.owner == player_id) {
            if spent.get(&p.id).copied().unwrap_or(0.0) > 0.0 {
                self.idle_turns.insert(p.id, 0);
            } else {
                let count = self.idle_turns.entry(p.id).or_default();
                *count += 1;
                if *count >= 10 {
                    self.promoted_stockpiles.insert(p.id);
                }
            }
        }
        self.idle_turns.retain(|id, _| {
            env.planets
                .iter()
                .any(|p| p.id == *id && p.owner == player_id)
        });
        self.promoted_stockpiles.retain(|id| {
            env.planets
                .iter()
                .any(|p| p.id == *id && p.owner == player_id)
        });
    }
}

fn incoming_by_planet(env: &OrbitEnv) -> HashMap<usize, Vec<Incoming>> {
    let mut out: HashMap<usize, Vec<Incoming>> = HashMap::new();
    for fleet in &env.fleets {
        let speed = fleet_speed(fleet.ships);
        let dx = fleet.angle.cos();
        let dy = fleet.angle.sin();
        let mut best: Option<(usize, f64, f64)> = None;
        for (idx, p) in env.planets.iter().enumerate() {
            if p.id == fleet.from_planet_id {
                continue;
            }
            let orbital = !p.is_comet
                && dist(p.init_x, p.init_y, CENTER, CENTER) + p.radius < ROTATION_RADIUS_LIMIT;
            if orbital {
                continue;
            }
            let px = p.x - fleet.x;
            let py = p.y - fleet.y;
            let projection = px * dx + py * dy;
            if projection < 0.0 {
                continue;
            }
            let perpendicular_sq = px * px + py * py - projection * projection;
            let radius_sq = p.radius * p.radius;
            if perpendicular_sq >= radius_sq {
                continue;
            }
            let hit_distance =
                (projection - (radius_sq - perpendicular_sq).max(0.0).sqrt()).max(0.0);
            let turns = hit_distance / speed;
            if turns <= 110.0
                && best.is_none_or(|(_, old_turns, old_dsq)| {
                    turns < old_turns || (turns == old_turns && perpendicular_sq < old_dsq)
                })
            {
                best = Some((idx, turns, perpendicular_sq));
            }
        }

        let max_turn = best
            .map(|(_, turns, _)| turns.ceil().min(110.0) as usize)
            .unwrap_or(110);
        for turn in 1..=max_turn {
            let fx = fleet.x + dx * speed * turn as f64;
            let fy = fleet.y + dy * speed * turn as f64;
            for (idx, p) in env.planets.iter().enumerate() {
                if p.id == fleet.from_planet_id || p.is_comet {
                    continue;
                }
                let orbital =
                    dist(p.init_x, p.init_y, CENTER, CENTER) + p.radius < ROTATION_RADIUS_LIMIT;
                if !orbital {
                    continue;
                }
                let (px, py) = env.predict_target_pos(p, turn as f64);
                let dsq = (fx - px) * (fx - px) + (fy - py) * (fy - py);
                if dsq < p.radius * p.radius
                    && best.is_none_or(|(_, old_turns, old_dsq)| {
                        (turn as f64) < old_turns || ((turn as f64) == old_turns && dsq < old_dsq)
                    })
                {
                    best = Some((idx, turn as f64, dsq));
                }
            }
        }
        if let Some((idx, turns, _)) = best {
            out.entry(env.planets[idx].id).or_default().push(Incoming {
                eta: turns.ceil().max(1.0) as usize,
                owner: fleet.owner,
                ships: fleet.ships,
            });
        }
    }
    out
}

fn reserve_for(
    planet: &Planet,
    arrivals: &[Incoming],
    player_id: i32,
) -> (f64, f64, Option<usize>) {
    let mut events: Vec<_> = arrivals.iter().filter(|a| a.ships > 0.0).collect();
    events.sort_by_key(|a| a.eta);
    let mut balance = planet.ships.floor();
    let mut last = 0;
    let mut minimum = balance;
    let mut deadline = None;
    for event in events {
        balance += planet.production.floor() * (event.eta - last) as f64;
        if event.owner == player_id {
            balance += event.ships.floor();
        } else if event.owner >= 0 {
            balance -= event.ships.floor();
        }
        if balance < minimum {
            minimum = balance;
        }
        if balance < 0.0 && deadline.is_none() {
            deadline = Some(event.eta);
        }
        last = event.eta;
    }
    if minimum >= 0.0 {
        ((planet.ships.floor() - minimum).max(0.0), 0.0, None)
    } else {
        (planet.ships.floor(), -minimum, deadline)
    }
}

#[allow(clippy::too_many_arguments)]
fn try_coalition_expand(
    agent: &mut Penguin,
    env: &OrbitEnv,
    player_id: i32,
    source_idx: usize,
    target_idx: usize,
    max_travel: f64,
    incoming: &HashMap<usize, Vec<Incoming>>,
    available: &HashMap<usize, f64>,
    spent: &mut HashMap<usize, f64>,
    locked: &mut HashSet<usize>,
    moves: &mut Vec<(usize, f64, f64)>,
) -> bool {
    let source = &env.planets[source_idx];
    let target = &env.planets[target_idx];
    let minimum = if env.num_agents == 2 {
        COALITION_MIN_PER_CONTRIBUTOR_2P
    } else {
        COALITION_MIN_PER_CONTRIBUTOR_4P
    };
    let source_available = remaining_available(source.id, available, spent).floor();
    if source_available < minimum
        || target.ships < COALITION_MIN_TARGET_SHIPS
        || locked.contains(&target.id)
    {
        return false;
    }
    let Some((_, source_estimate)) = aim(env, source_idx, target_idx, source_available) else {
        return false;
    };
    if source_estimate as f64 > max_travel {
        return false;
    }
    let mut partners = Vec::new();
    for (partner_idx, partner) in env.planets.iter().enumerate() {
        if partner.owner != player_id || partner.id == source.id {
            continue;
        }
        let partner_available = remaining_available(partner.id, available, spent).floor();
        if partner_available < minimum {
            continue;
        }
        let Some((_, partner_eta)) = aim(env, partner_idx, target_idx, partner_available) else {
            continue;
        };
        if partner_eta as f64 <= max_travel {
            partners.push((partner_eta, partner_idx, partner_available));
        }
    }
    partners.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| cmp_planet_canonical(env, player_id as usize, a.1, b.1))
    });
    for (partner_estimate, partner_idx, partner_available) in partners {
        let total_available = source_available + partner_available;
        let worst_eta = source_estimate.max(partner_estimate);
        let required = effective_needed(target, worst_eta, player_id, incoming);
        if total_available < required {
            continue;
        }
        let ratio = source_available / total_available;
        let mut source_ships = (required * ratio).round().clamp(minimum, source_available);
        let mut partner_ships = (required - source_ships).clamp(minimum, partner_available);
        while source_ships + partner_ships < required {
            if source_ships < source_available {
                source_ships += 1.0;
            } else if partner_ships < partner_available {
                partner_ships += 1.0;
            } else {
                break;
            }
        }
        if source_ships + partner_ships < required {
            continue;
        }
        let Some((source_angle, source_eta)) = aim(env, source_idx, target_idx, source_ships)
        else {
            continue;
        };
        let Some((partner_angle, partner_eta)) = aim(env, partner_idx, target_idx, partner_ships)
        else {
            continue;
        };
        if source_eta as f64 > max_travel
            || partner_eta as f64 > max_travel
            || (env.num_agents == 2 && source_eta.abs_diff(partner_eta) > 1)
        {
            continue;
        }
        let final_required =
            effective_needed(target, source_eta.max(partner_eta), player_id, incoming);
        if source_ships + partner_ships < final_required {
            continue;
        }
        commit(
            env,
            moves,
            spent,
            locked,
            &mut agent.commitments,
            source_idx,
            target_idx,
            source_angle,
            source_eta,
            source_ships,
        );
        commit(
            env,
            moves,
            spent,
            locked,
            &mut agent.commitments,
            partner_idx,
            target_idx,
            partner_angle,
            partner_eta,
            partner_ships,
        );
        return true;
    }
    false
}

fn targetable(
    env: &OrbitEnv,
    target: &Planet,
    player_id: i32,
    incoming: &HashMap<usize, Vec<Incoming>>,
) -> bool {
    if target.is_comet {
        return false;
    }
    if target.owner != -1 {
        return true;
    }
    let friendly: Vec<_> = incoming
        .get(&target.id)
        .into_iter()
        .flatten()
        .filter(|a| a.owner == player_id)
        .collect();
    if !friendly.is_empty() {
        let total: f64 = friendly.iter().map(|a| a.ships.floor()).sum();
        if total > target.ships.floor() {
            return false;
        }
    }
    if env.num_agents == 2 && target.ships >= NEUTRAL_HARD_CAP_2P {
        return false;
    }
    !(target.production <= 1.0 && target.ships >= 14.0)
}

fn effective_needed(
    target: &Planet,
    eta: usize,
    player_id: i32,
    incoming: &HashMap<usize, Vec<Incoming>>,
) -> f64 {
    let mut owner = target.owner;
    let mut ships = target.ships.floor();
    let production = target.production.max(0.0).floor();
    let mut last = 0usize;
    let mut events: Vec<_> = incoming
        .get(&target.id)
        .into_iter()
        .flatten()
        .filter(|a| a.eta >= 1 && a.eta <= eta && a.owner >= 0 && a.ships > 0.0)
        .cloned()
        .collect();
    events.sort_by_key(|a| a.eta);
    for event in events {
        if owner >= 0 {
            ships += production * event.eta.saturating_sub(last) as f64;
        }
        let force = event.ships.floor();
        if event.owner == owner {
            ships += force;
        } else if force > ships {
            owner = event.owner;
            ships = force - ships;
        } else if force < ships {
            ships -= force;
        } else {
            ships = 0.0;
        }
        last = event.eta;
    }
    if owner >= 0 {
        ships += production * eta.saturating_sub(last) as f64;
    }
    if owner == player_id {
        1.0
    } else {
        ships + 1.0
    }
}

fn plan_solo_capture(
    env: &OrbitEnv,
    source_idx: usize,
    target_idx: usize,
    max_available: f64,
    max_travel: f64,
    incoming: &HashMap<usize, Vec<Incoming>>,
) -> Option<(f64, usize, f64)> {
    let source = &env.planets[source_idx];
    let target = &env.planets[target_idx];
    let raw = dist(source.x, source.y, target.x, target.y);
    let min_floor = if target.owner == -1 && raw < 12.0 {
        5.0
    } else if target.owner >= 0 && target.ships >= 14.0 {
        14.0
    } else {
        MIN_DISPATCH
    };
    if max_available < min_floor {
        return None;
    }
    let (_, initial_eta) = aim(env, source_idx, target_idx, max_available)?;
    if initial_eta as f64 > max_travel {
        return None;
    }
    let player_id = source.owner;
    let need = effective_needed(target, initial_eta, player_id, incoming);
    let margin = if env.num_agents == 2 { 0.0 } else { 3.0 };
    let extra = if env.num_agents == 2 { 3.0 } else { 0.0 };
    let preferred = (need + margin + extra).max(min_floor);
    let mut ships = if preferred <= max_available {
        preferred
    } else {
        let fallback = (need + margin).max(min_floor);
        if fallback <= max_available {
            fallback
        } else {
            need.max(min_floor)
        }
    };
    if raw >= 27.637375 {
        ships = ships.max(22.0_f64.min(max_available));
    }
    if ships > max_available {
        return None;
    }
    for _ in 0..2 {
        let (angle, eta) = aim(env, source_idx, target_idx, ships)?;
        if eta as f64 > max_travel {
            return None;
        }
        let required = effective_needed(target, eta, player_id, incoming) + margin;
        if ships >= required {
            return Some((angle, eta, ships.floor()));
        }
        ships = required.max(min_floor);
        if ships > max_available {
            return None;
        }
    }
    None
}

fn melis_evaluate(
    env: &OrbitEnv,
    player_id: i32,
    incoming: &HashMap<usize, Vec<Incoming>>,
    action: Option<&SearchAction>,
) -> f64 {
    let horizons = [4usize, 8, 14, 20];
    let mut state: HashMap<usize, (i32, f64)> = env
        .planets
        .iter()
        .map(|p| (p.id, (p.owner, p.ships.floor())))
        .collect();
    let mut arrivals: HashMap<usize, Vec<Incoming>> = incoming.clone();
    if let Some(a) = action {
        arrivals
            .entry(env.planets[a.target_idx].id)
            .or_default()
            .push(Incoming {
                eta: a.eta,
                owner: player_id,
                ships: a.ships,
            });
    }
    let mut total = 0.0;
    let mut samples = 0usize;
    for turn in 1..=20 {
        for p in &env.planets {
            if let Some((owner, ships)) = state.get_mut(&p.id) {
                if *owner >= 0 {
                    *ships += p.production.floor();
                }
            }
        }
        if turn % 4 == 0 {
            let snapshot = state.clone();
            for src in &env.planets {
                let Some(&(owner, ships)) = snapshot.get(&src.id) else {
                    continue;
                };
                if owner < 0 || ships < 10.0 {
                    continue;
                }
                let target = env
                    .planets
                    .iter()
                    .filter(|p| p.id != src.id && snapshot.get(&p.id).is_some_and(|s| s.0 != owner))
                    .min_by(|a, b| {
                        dist(src.x, src.y, a.x, a.y).total_cmp(&dist(src.x, src.y, b.x, b.y))
                    });
                let Some(target) = target else { continue };
                let fraction = if owner == player_id { 0.10 } else { 0.20 };
                let emit = (ships * fraction).floor();
                if emit < 5.0 {
                    continue;
                }
                let eta = (dist(src.x, src.y, target.x, target.y) / fleet_speed(emit))
                    .ceil()
                    .max(1.0) as usize;
                if turn + eta > 20 {
                    continue;
                }
                arrivals.entry(target.id).or_default().push(Incoming {
                    eta: turn + eta,
                    owner,
                    ships: emit,
                });
                if let Some(entry) = state.get_mut(&src.id) {
                    entry.1 -= emit;
                }
            }
        }
        for p in &env.planets {
            let events: Vec<_> = arrivals
                .get(&p.id)
                .into_iter()
                .flatten()
                .filter(|a| a.eta == turn)
                .collect();
            if events.is_empty() {
                continue;
            }
            let mut by_owner: HashMap<i32, f64> = HashMap::new();
            for event in events {
                *by_owner.entry(event.owner).or_default() += event.ships.floor();
            }
            let mut forces: Vec<_> = by_owner.into_iter().collect();
            forces.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let (attacker, top) = forces[0];
            let second = forces.get(1).map(|x| x.1).unwrap_or(0.0);
            let survivor = top - second;
            if survivor > 0.0 {
                if let Some((owner, garrison)) = state.get_mut(&p.id) {
                    if *owner == attacker {
                        *garrison += survivor;
                    } else {
                        *garrison -= survivor;
                        if *garrison < 0.0 {
                            *owner = attacker;
                            *garrison = -*garrison;
                        }
                    }
                }
            }
        }
        if horizons.contains(&turn) {
            total += forward_score(env, &state, player_id);
            samples += 1;
        }
    }
    total / samples.max(1) as f64
}

fn forward_score(env: &OrbitEnv, state: &HashMap<usize, (i32, f64)>, player_id: i32) -> f64 {
    let mut ships = vec![0.0; env.num_agents];
    let mut planets = vec![0.0; env.num_agents];
    let mut production = vec![0.0; env.num_agents];
    for p in &env.planets {
        let Some(&(owner, count)) = state.get(&p.id) else {
            continue;
        };
        if owner >= 0 && (owner as usize) < env.num_agents {
            let idx = owner as usize;
            ships[idx] += count;
            planets[idx] += 1.0;
            production[idx] += p.production.floor();
        }
    }
    let me = player_id as usize;
    let leader_ships = ships
        .iter()
        .enumerate()
        .filter(|(idx, _)| *idx != me)
        .map(|(_, value)| *value)
        .fold(0.0, f64::max);
    let leader_planets = planets
        .iter()
        .enumerate()
        .filter(|(idx, _)| *idx != me)
        .map(|(_, value)| *value)
        .fold(0.0, f64::max);
    let leader_prod = production
        .iter()
        .enumerate()
        .filter(|(idx, _)| *idx != me)
        .map(|(_, value)| *value)
        .fold(0.0, f64::max);
    ships[me] - leader_ships
        + 5.0 * (planets[me] - leader_planets)
        + 8.0 * (production[me] - leader_prod)
}

fn depth2_penalty(env: &OrbitEnv, player_id: i32, action: &SearchAction) -> f64 {
    let target = &env.planets[action.target_idx];
    let mut checked = 0usize;
    let mut penalty: f64 = 0.0;
    for enemy in env
        .planets
        .iter()
        .filter(|p| p.owner >= 0 && p.owner != player_id && p.ships >= 9.0)
    {
        let distance = dist(target.x, target.y, enemy.x, enemy.y);
        if distance > 30.0 {
            continue;
        }
        let counter = (enemy.ships.floor() - 5.0).max(8.0);
        let eta = (distance / fleet_speed(counter)).ceil().max(1.0) as usize;
        if eta <= 11 && counter > action.ships {
            penalty = penalty.min(-counter);
        }
        checked += 1;
        if checked >= 2 {
            break;
        }
    }
    penalty
}

fn build_hammer(
    env: &OrbitEnv,
    player_id: i32,
    caches: &StepCaches,
    available: &HashMap<usize, f64>,
    spent: &HashMap<usize, f64>,
    promoted: &HashSet<usize>,
) -> Option<HammerPlan> {
    let player = player_id as usize;
    let my_prod: f64 = caches.mine[player]
        .iter()
        .map(|&i| env.planets[i].production)
        .sum();
    let total_prod: f64 = env
        .planets
        .iter()
        .filter(|p| p.owner >= 0)
        .map(|p| p.production)
        .sum();
    let late = EPISODE_STEPS.saturating_sub(env.step_count) < LATE_FLUSH_TURNS;
    let prod_share_trigger = if env.num_agents == 2 { 0.25 } else { 0.40 };
    let stockpile = if env.num_agents == 2 {
        HAMMER_STOCKPILE_2P
    } else {
        HAMMER_STOCKPILE_4P
    };
    let overkill = if env.num_agents == 2 {
        HAMMER_OVERKILL_2P
    } else {
        HAMMER_OVERKILL_4P
    };
    if !late && (total_prod <= 0.0 || my_prod / total_prod < prod_share_trigger) {
        return None;
    }
    let sources: Vec<_> = caches.mine[player]
        .iter()
        .copied()
        .filter(|&idx| {
            let p = &env.planets[idx];
            let avail = remaining_available(p.id, available, spent);
            avail >= HAMMER_MIN_CONTRIBUTION && (avail >= stockpile || promoted.contains(&p.id))
        })
        .collect();
    let mut best: Option<(f64, HammerPlan)> = None;
    for (target_idx, target) in env.planets.iter().enumerate() {
        if target.owner < 0 || target.owner == player_id || (!late && target.production < 2.0) {
            continue;
        }
        let mut contributors = Vec::new();
        for &src_idx in &sources {
            let src = &env.planets[src_idx];
            let ships = remaining_available(src.id, available, spent).floor();
            if let Some((_, eta)) = aim(env, src_idx, target_idx, ships) {
                if eta as f64 <= HAMMER_MAX_TRAVEL {
                    contributors.push((eta, src_idx, ships));
                }
            }
        }
        contributors.sort_by_key(|x| x.0);
        if contributors.is_empty() {
            continue;
        }
        let arrival = contributors.iter().map(|x| x.0).max().unwrap_or(1);
        let required =
            ((target.ships + target.production * arrival as f64) * overkill).ceil() + 1.0;
        let mut chosen = Vec::new();
        let mut total = 0.0;
        for item in contributors {
            total += item.2;
            chosen.push(item);
            if total >= required {
                break;
            }
        }
        if total < required {
            continue;
        }
        let launches = chosen
            .into_iter()
            .map(|(eta, src_idx, ships)| HammerLaunch {
                source_id: env.planets[src_idx].id,
                fire_step: env.step_count + arrival.saturating_sub(eta),
                ships,
                fired: false,
            })
            .collect();
        let score = target.production * 10.0 - required * 0.05 - arrival as f64 * 0.5;
        let plan = HammerPlan {
            target_id: target.id,
            arrival_step: env.step_count + arrival,
            committed: total,
            launches,
        };
        if best.as_ref().is_none_or(|(old, _)| score > *old) {
            best = Some((score, plan));
        }
    }
    best.map(|(_, plan)| plan)
}

fn aim(env: &OrbitEnv, source_idx: usize, target_idx: usize, ships: f64) -> Option<(f64, usize)> {
    let src = env.planets.get(source_idx)?;
    let target = env.planets.get(target_idx)?;
    // At step 0 the engine freezes the planet during the launch tick (see
    // `lead_target_angle`); a fleet arriving in `turns` ticks meets the target
    // after `turns - 1` rotation steps. 0 at every later step.
    let predict_offset = if env.step_count == 0 { -1.0 } else { 0.0 };
    let mut estimate = estimate_arrival(src, target.x, target.y, target.radius, ships);
    if estimate.is_none() {
        for future in (2..10).step_by(2) {
            let (tx, ty) =
                env.predict_target_pos(target, (future as f64 + predict_offset).max(0.0));
            estimate = estimate_arrival(src, tx, ty, target.radius, ships);
            if estimate.is_some() {
                break;
            }
        }
    }
    let (mut angle, mut turns) = estimate?;
    let init_radius = dist(target.init_x, target.init_y, CENTER, CENTER);
    if !target.is_comet && init_radius + target.radius >= ROTATION_RADIUS_LIMIT {
        return Some((angle, turns));
    }
    let (mut old_x, mut old_y) = (target.x, target.y);
    for _ in 0..6 {
        let (tx, ty) = env.predict_target_pos(target, (turns as f64 + predict_offset).max(0.0));
        let (next_angle, next_turns) = estimate_arrival(src, tx, ty, target.radius, ships)?;
        if (tx - old_x).abs() < 0.6 && (ty - old_y).abs() < 0.6 && next_turns.abs_diff(turns) <= 2 {
            return Some((next_angle, next_turns));
        }
        angle = next_angle;
        turns = next_turns;
        old_x = tx;
        old_y = ty;
    }
    let _ = angle;
    None
}

fn estimate_arrival(
    src: &Planet,
    target_x: f64,
    target_y: f64,
    target_radius: f64,
    ships: f64,
) -> Option<(f64, usize)> {
    let angle = (target_y - src.y).atan2(target_x - src.x);
    let launch_x = src.x + angle.cos() * (src.radius + 0.1);
    let launch_y = src.y + angle.sin() * (src.radius + 0.1);
    let center_distance = dist(launch_x, launch_y, target_x, target_y);
    let hit_distance = (center_distance - target_radius).max(0.0);
    let end_x = launch_x + angle.cos() * hit_distance;
    let end_y = launch_y + angle.sin() * hit_distance;
    if point_segment_dist_sq(CENTER, CENTER, launch_x, launch_y, end_x, end_y)
        < SUN_RADIUS * SUN_RADIUS
    {
        return None;
    }
    let turns = (hit_distance / fleet_speed(ships)).ceil().max(1.0) as usize;
    Some((angle, turns))
}

fn is_static(p: &Planet) -> bool {
    dist(p.init_x, p.init_y, 50.0, 50.0) + p.radius >= 50.0
}

fn remaining_available(
    planet_id: usize,
    available: &HashMap<usize, f64>,
    spent: &HashMap<usize, f64>,
) -> f64 {
    (available.get(&planet_id).copied().unwrap_or(0.0)
        - spent.get(&planet_id).copied().unwrap_or(0.0))
    .max(0.0)
}

#[allow(clippy::too_many_arguments)]
fn commit(
    env: &OrbitEnv,
    moves: &mut Vec<(usize, f64, f64)>,
    spent: &mut HashMap<usize, f64>,
    locked: &mut HashSet<usize>,
    commitments: &mut Vec<Commitment>,
    source_idx: usize,
    target_idx: usize,
    angle: f64,
    eta: usize,
    ships: f64,
) {
    let ships = ships.floor();
    if ships < 1.0 {
        return;
    }
    let source = &env.planets[source_idx];
    let target = &env.planets[target_idx];
    moves.push((source.id, angle, ships));
    *spent.entry(source.id).or_default() += ships;
    locked.insert(target.id);
    commitments.push(Commitment {
        target_id: target.id,
        ships,
        arrival_step: env.step_count + eta,
        owner_at_commit: target.owner,
    });
}
